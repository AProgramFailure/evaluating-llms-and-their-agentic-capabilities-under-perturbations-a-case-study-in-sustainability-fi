"""End-to-end pipeline tests with the fake LLM (no network)."""
import json

import numpy as np
import pandas as pd
import pytest

from lib.agent import coordination, extraction
from lib.agent.corpus import company_documents, document_id
from lib.agent.retrieval import BM25, EvidenceStore, split_passages
from lib.llm import llm_client
from lib.perturbation import engine
from lib.pipelines import classification, reasoning
from lib.pipelines.common import call_unique, run_concurrent


def test_run_concurrent_keeps_input_order_and_survives_exceptions():
    def fn(x):
        if x == 3:
            raise ValueError("boom")
        return x * 2
    out = run_concurrent(fn, list(range(6)), max_workers=4, progress=False)
    assert out[:3] == [0, 2, 4] and isinstance(out[3], ValueError) and out[4:] == [8, 10]


def test_call_unique_calls_each_distinct_prompt_once():
    seen = []
    results, reused = call_unique(["a", "b", "a", "c", "b"], lambda p: seen.append(p) or p.upper(),
                                  max_workers=1, progress=False)
    assert results == ["A", "B", "A", "C", "B"]
    assert reused == [False, False, True, False, True] and sorted(seen) == ["a", "b", "c"]


def test_chat_retries_and_never_raises(monkeypatch):
    attempts = []

    def boom(*args, **kwargs):
        attempts.append(kwargs)
        raise TimeoutError("Request timed out.")

    monkeypatch.setattr(llm_client, "timed_completion", boom)
    monkeypatch.setattr(llm_client, "RETRY_BACKOFF_S", 0.0)
    res = llm_client.chat([{"role": "user", "content": "hi"}])
    assert res.status == "error" and "timed out" in res.error and res.attempts == 3
    assert attempts[0]["temperature"] == 0.0 and attempts[0]["timeout"] == llm_client.DEFAULT_TIMEOUT_S
    assert attempts[0]["max_tokens"] == llm_client.DEFAULT_MAX_TOKENS


def test_rate_limit_is_waited_out_not_counted_as_failure(monkeypatch):
    class RateLimitError(Exception):
        status_code = 429

    class Resp:
        class choices0:
            finish_reason = "stop"
            class message:
                content = "hello"
        choices = [choices0]
        class usage:
            prompt_tokens, completion_tokens = 10, 2

    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 5:
            raise RateLimitError("Error code: 429 - {'detail': 'RPM limit hit'}")
        return Resp, 12.0

    monkeypatch.setattr(llm_client, "timed_completion", flaky)
    monkeypatch.setattr(llm_client, "RATE_LIMIT_PAUSE_S", 0.01)
    monkeypatch.setattr(llm_client, "_effective_rpm", 0)
    monkeypatch.setattr(llm_client, "_pause_until", 0.0)
    llm_client._sent_times.clear()
    res = llm_client.chat([{"role": "user", "content": "hi"}])
    assert res.ok and res.text == "hello" and res.rate_limit_waits == 5 and res.attempts == 6
    assert llm_client.rate_limit_state()["effective_max_rpm"] >= 10
    monkeypatch.setattr(llm_client, "_effective_rpm", 0)
    llm_client._sent_times.clear()


def _response(content="21.29", reasoning=None, completion_tokens=6):
    class Message:
        pass
    msg = Message()
    msg.content, msg.reasoning_content, msg.model_extra = content, reasoning, {}

    class Choice:
        finish_reason = "stop"
        message = msg

    class Usage:
        prompt_tokens = 40
    Usage.completion_tokens = completion_tokens

    class Resp:
        choices = [Choice]
        usage = Usage
    return Resp


def test_every_call_sends_the_thinking_off_switch(monkeypatch):
    sent = {}

    class Completions:
        @staticmethod
        def create(**kwargs):
            sent.update(kwargs)
            return _response()

    class Client:
        class chat:
            completions = Completions

    monkeypatch.setattr(llm_client, "get_client", lambda n=1: Client)
    monkeypatch.setattr(llm_client, "_pause_until", 0.0)
    for n in (1, 2):
        sent.clear()
        res = llm_client.chat([{"role": "user", "content": "hi"}], n=n,
                              extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True, "x": 1}})
        assert res.ok and not res.thinking_detected
        assert sent["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "off", "x": 1}
        assert sent["extra_body"]["top_k"] == 20
        assert sent["temperature"] == 0.0


@pytest.mark.parametrize("response,expected_error", [
    (_response(reasoning="Let me compute 1,630,000 / 76,555 …", completion_tokens=300), "still thinking"),
    (_response(content="<think>hmm</think>21.29"), "still thinking"),
    (_response(completion_tokens=250), "still thinking"),
])
def test_run_refuses_to_start_when_a_model_thinks(monkeypatch, response, expected_error, mini_esg):
    monkeypatch.setattr(llm_client, "timed_completion", lambda *a, **k: (response, 5.0))
    monkeypatch.setattr(llm_client, "_thinking_verified", {})
    monkeypatch.setattr(llm_client, "_pause_until", 0.0)
    check = llm_client.verify_thinking_off(1)
    assert check["reachable"] and not check["thinking_off"]
    with pytest.raises(RuntimeError, match=expected_error):
        classification.run_classification(engine.build_esgenius_variants(mini_esg), progress=False)


def test_thinking_guard_passes_and_is_recorded(monkeypatch):
    monkeypatch.setattr(llm_client, "timed_completion", lambda *a, **k: (_response(), 5.0))
    monkeypatch.setattr(llm_client, "_thinking_verified", {})
    monkeypatch.setattr(llm_client, "_pause_until", 0.0)
    monkeypatch.setattr(llm_client, "_calls_with_thinking", 0)
    report = llm_client.assert_thinking_off([1, 2])
    assert all(r["thinking_off"] for r in report.values())
    info = llm_client.describe()
    assert info["thinking_off_verified"] == {"1": True, "2": True}
    assert info["thinking"]["calls_with_thinking"] == 0


def test_run_refuses_to_start_when_the_model_is_unreachable(monkeypatch, mini_esg):
    def down(*a, **k):
        raise ConnectionError("connection refused")
    monkeypatch.setattr(llm_client, "timed_completion", down)
    monkeypatch.setattr(llm_client, "RETRY_BACKOFF_S", 0.0)
    monkeypatch.setattr(llm_client, "_thinking_verified", {})
    with pytest.raises(RuntimeError, match="cannot be reached"):
        classification.run_classification(engine.build_esgenius_variants(mini_esg), progress=False)


def test_judge_model_differs_from_answer_model_when_possible():
    others = [n for n in (1, 2, 3) if n != llm_client.MODEL_N and llm_client.is_configured(n)]
    assert llm_client.JUDGE_IS_SELF == (llm_client.JUDGE_MODEL_N == llm_client.MODEL_N)
    if others and not llm_client.os.getenv("LLM_JUDGE_MODEL_N"):
        assert llm_client.JUDGE_MODEL_N != llm_client.MODEL_N


def test_classification_end_to_end(fake_llm, mini_esg):
    variants = engine.build_esgenius_variants(mini_esg)
    out = classification.run_classification(variants, max_workers=4, progress=False)

    assert len(out) == len(variants) == 3 * 19
    key = ["query_id", "perturbation_type", "perturbation_level"]
    assert (out[key].values == variants[key].values).all()
    assert (out["changed"].values == variants["changed"].values).all()

    label = out[out.perturbation_type == "label"]
    assert label["changed"].any() and (label["score"] == 1.0).all()
    assert (label["ground_truth"] != label["ground_truth_original"]).any()

    untouched = out[(out.perturbation_type != "none") & ~out.changed]
    assert untouched["reused"].all()
    assert len(fake_llm.calls) == out["prompt_hash"].nunique() < len(out)


def test_classification_keeps_failed_and_invalid_rows(fake_llm, mini_esg):
    df = engine.build_esgenius_variants(mini_esg).query("perturbation_type == 'none'").copy()
    df.loc[df.index[0], "query"] = "FAIL_CALL question"
    df.loc[df.index[1], "source_text"] = "nothing useful here"
    out = classification.run_classification(df, progress=False)
    assert out["status"].tolist() == ["error", "ok", "ok"]
    assert out["prediction"].tolist()[:2] == ["ERROR", "Z"]
    assert out.loc[0, "query_id"] == df.iloc[0]["query_id"] and out.loc[0, "score"] == 0.0
    assert pd.isna(out.loc[0, "latency_ms"]) and out.loc[0, "attempts"] == 3


def test_closed_book_prompt_has_no_source_text(fake_llm, mini_esg):
    df = engine.build_esgenius_variants(mini_esg).query("perturbation_type == 'none'")
    out = classification.run_classification(df, closed_book=True, progress=False)
    assert out["closed_book"].all()
    assert all("EVIDENCE" not in c["prompt"] and "Source Text" not in c["prompt"] for c in fake_llm.calls)


def test_reasoning_end_to_end(fake_llm, mini_cfb):
    variants, _ = engine.build_cfb_variants(mini_cfb)
    out = reasoning.run_reasoning(variants, max_workers=4, progress=False)

    assert len(out) == len(variants) == 4 * 19
    key = ["question_uid", "perturbation_type", "perturbation_level"]
    assert (out[key].values == variants[key].values).all()
    assert out["status"].eq("ok").all()

    clean = out[out.perturbation_type == "none"].set_index("question_uid")
    assert clean.loc["Acme|2023|Q1", "score"] == 1.0
    assert clean.loc["Beta|2022|Q1", "prediction"].startswith("Not available")
    assert not clean.loc["Beta|2022|Q1", "has_extracts"] and not clean.loc["Beta|2022|Q1", "answerable"]

    judge_prompts = [c["prompt"] for c in fake_llm.calls if "expert evaluator" in c["prompt"]]
    assert judge_prompts
    for p in judge_prompts:
        evidence = p.split("Reference evidence:")[1].split("Ground Truth:")[0]
        if "What are Scope 1 emissions?" in p:
            assert "Scope 1 emissions were 1,250 tCO2e in FY2023." in evidence
    assert all(c["n"] == llm_client.JUDGE_MODEL_N for c in fake_llm.calls if "expert evaluator" in c["prompt"])

    num = out[(out.perturbation_type == "numeric") & (out.question_uid == "Acme|2023|Q1")]
    assert num["changed"].any()
    differs = num[num["prediction"] != clean.loc["Acme|2023|Q1", "prediction"]]
    assert differs["changed"].all() and (differs["score"] < 1.0).all()
    assert (num.loc[~num.changed, "score"] == 1.0).all()


def test_reasoning_keeps_failed_rows_with_their_key(fake_llm, mini_cfb):
    df = engine.annotate_cfb(mini_cfb).assign(perturbation_type="none", perturbation_level=0)
    df.loc[0, "Question"] = "FAIL_CALL what are emissions?"
    df.loc[3, "Question"] = "BAD_JSON what is revenue?"
    out = reasoning.run_reasoning(df, progress=False)
    assert out["status"].tolist() == ["answer_error", "ok", "ok", "judge_parse_error"]
    assert out.loc[0, "question_uid"] == "Acme|2023|Q1" and out.loc[0, "company"] == "Acme"
    assert pd.isna(out.loc[0, "score"]) and pd.isna(out.loc[3, "score"])
    assert out.loc[0, "judge_status"] == "skipped_no_answer"


def test_reasoning_rejects_unknown_question_type(fake_llm, mini_cfb):
    bad = mini_cfb.copy()
    bad.loc[0, "Type of question"] = "XX"
    with pytest.raises(ValueError, match="Unknown question type"):
        reasoning.run_reasoning(bad.assign(perturbation_type="none", perturbation_level=0), progress=False)


def test_chunking_covers_every_character(mini_pages):
    pages = pd.DataFrame({"document": "d", "page": range(1, 9),
                          "text": [f"page {i} " + "x" * (900 * i) for i in range(1, 9)]})
    chunks = extraction.chunk_document(pages, split_points=[3, 6], max_chars=2500)
    assert sum(c["n_chars"] for c in chunks) == pages["text"].str.len().sum()
    assert all(c["n_chars"] <= 2500 for c in chunks)
    assert {3, 6} <= {c["page_start"] for c in chunks}
    assert extraction.valid_split_points([2, "5", "Intro", 99, None], [1, 2, 5]) == [2, 5]


def test_parse_json_object_variants():
    assert extraction.parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert extraction.parse_json_object('note {not json} then {"a": {"b": "}"}} end') == {"a": {"b": "}"}}
    assert extraction.parse_json_object("no json") is None


def test_company_documents_and_bm25(mini_cfb, mini_pages):
    docs = company_documents(mini_cfb)
    assert docs == {"Acme": ["acme_report"], "Beta": ["beta_report"]}
    assert document_id("2023.pdf") == "2023"
    bm25 = BM25(["total scope 1 emissions were 1,250 tco2e", "the board approved a transition plan"])
    scores = bm25.scores("Scope 1 emissions")
    assert scores[0] > scores[1] == 0
    long = " ".join(f"word{i}" for i in range(2000))
    parts = split_passages(long, max_chars=500, overlap=50)
    assert all(len(p) <= 500 for p in parts) and parts[0].startswith("word0") and parts[-1].endswith("word1999")


def test_toolbox_is_bound_to_company_and_perturbs_evidence(mini_cfb, mini_pages):
    store = EvidenceStore(mini_pages, company_documents(mini_cfb))
    plain = store.toolbox("Acme")
    hits = plain.search_documents("Scope 1 emissions", top_k=5)
    assert hits and {h["document"] for h in hits} == {"acme_report"}
    assert "1,250" in hits[0]["text"] and not plain.evidence_changed
    assert plain.get_page(page=1)["document"] == "acme_report"
    assert "error" in plain.call("no_such_tool", {}) and "error" in plain.call("get_page", {"page": "x"})

    noisy = store.toolbox("Acme", perturb=lambda t: t.upper())
    assert noisy.search_documents("Scope 1 emissions")[0]["text"].isupper() and noisy.evidence_changed
    assert noisy.n_evidence_changed == noisy.n_evidence_items > 0
    assert not store.has_documents("Nobody")


def test_extraction_pipeline_sends_whole_documents(fake_llm, mini_pages):
    division, ext, meta = extraction.run_extraction_pipeline(mini_pages, max_workers=2, progress=False)
    assert (meta["chars_sent"] == meta["chars_total"]).all() and (meta["chunks_failed"] == 0).all()
    acme = division.set_index("document").loc["acme_report"]
    assert json.loads(acme["split_points_used"]) == [2]
    assert set(ext["document"]) == {"acme_report", "beta_report"}
    assert {"page_start", "page_end", "content"} <= set(ext.columns)


def _store(mini_cfb, mini_pages):
    return EvidenceStore(mini_pages, company_documents(mini_cfb))


def test_sub_agent_tool_then_answer(fake_llm, mini_cfb, mini_pages):
    meter = coordination.UsageMeter()
    out = coordination.run_sub_agent("What are Scope 1 emissions?", "Acme", "2023", "figures",
                                     _store(mini_cfb, mini_pages).toolbox("Acme"), meter)
    assert out["status"] == "ok" and out["answer"] == "1,250" and out["tools_used"] == ["search_documents"]
    assert meter.calls == 2 and meter.prompt_tokens > 0 and meter.cost_usd > 0


def test_sub_agent_is_forced_to_answer_and_always_terminates(fake_llm, mini_cfb, mini_pages):
    meter = coordination.UsageMeter()
    out = coordination.run_sub_agent("LOOP_FOREVER emissions?", "Acme", "2023", "figures",
                                     _store(mini_cfb, mini_pages).toolbox("Acme"), meter, max_steps=2)
    assert out["status"] == "no_answer" and len(out["tools_used"]) == 2
    assert meter.calls == 2 + 2
    assert any("used all your tool calls" in m["content"] for m in fake_llm.calls[-1]["messages"])


def test_sub_agent_repairs_malformed_json_once(fake_llm, mini_cfb, mini_pages):
    out = coordination.run_sub_agent("BAD_JSON emissions?", "Acme", "2023", "figures",
                                     _store(mini_cfb, mini_pages).toolbox("Acme"), coordination.UsageMeter())
    assert out["status"] == "ok" and out["answer"] == "1,250"


def test_interpret_reply_accepts_common_variants():
    tool = ("tool", {"tool": "search_documents", "args": {"query": "x"}})
    assert coordination.interpret_reply({"action": "tool", "tool": "search_documents", "args": {"query": "x"}}) == tool
    assert coordination.interpret_reply({"action": "search_documents", "args": {"query": "x"}}) == tool
    assert coordination.interpret_reply({"tool": "search_documents", "arguments": {"query": "x"}}) == tool
    # UTM2 writes the arguments next to the action
    assert coordination.interpret_reply({"action": "search_documents", "query": "x"}) == tool
    assert coordination.interpret_reply({"action": "tool", "tool": "search_documents", "query": "x"}) == tool
    assert coordination.interpret_reply({"action": "answer", "answer": " 42 ", "sources": "bad"}) == \
        ("answer", {"answer": "42", "sources": []})
    assert coordination.interpret_reply({"answer": "42"})[0] == "answer"
    assert coordination.interpret_reply({"action": "think", "thought": "hmm"}) is None
    assert coordination.interpret_reply(None) is None


def test_routing_by_question_type(fake_llm, mini_cfb, mini_pages):
    for qtype, n in (("PE", 1), ("NR", 2), ("LR", 3)):
        sup = coordination.run_supervisor("What are Scope 1 emissions?", "Acme", qtype, "2023",
                                          _store(mini_cfb, mini_pages).toolbox("Acme"), coordination.UsageMeter())
        assert len(sup["agents_called"]) == n and sup["well_formed"] and sup["answer"] == "1,250"


def test_agent_qa_end_to_end(fake_llm, mini_cfb, mini_pages):
    variants, assets = engine.build_cfb_variants(mini_cfb)
    store = _store(mini_cfb, mini_pages)
    out = coordination.run_agent_qa(variants, store, assets, max_workers=4, progress=False)

    assert len(out) == len(variants)
    key = ["question_uid", "perturbation_type", "perturbation_level"]
    assert (out[key].values == variants[key].values).all()

    clean = out[out.perturbation_type == "none"].set_index("question_uid")
    assert clean.loc["Acme|2023|Q1", "score"] == 1.0 and clean.loc["Acme|2023|Q1", "status"] == "ok"
    assert clean["n_llm_calls"].gt(0).all() and clean["agent_prompt_tokens"].gt(0).all()
    assert clean["agent_cost_usd"].gt(0).all() and clean["agent_latency_ms"].gt(0).all()

    closed = out[(out.perturbation_type != "none") & ~out.gate_open]
    assert len(closed) and closed["reused"].all() and not closed["changed"].any()
    for _, r in closed.iterrows():
        assert r["prediction"] == clean.loc[r["question_uid"], "prediction"]
    opened = out[(out.perturbation_type != "none") & out.gate_open]
    assert len(opened) and not opened["reused"].any()

    num = out[(out.perturbation_type == "numeric") & (out.question_uid == "Acme|2023|Q1")]
    assert (num["changed"] == (num["n_evidence_changed"] > 0)).all() and num["changed"].any()
    differs = num[num["prediction"] != "1,250"]
    assert differs["changed"].all() and (differs["score"] < 1.0).all()

    judge_calls = [c for c in fake_llm.calls if "expert evaluator" in c["prompt"]]
    assert judge_calls and all(c["n"] == llm_client.JUDGE_MODEL_N for c in judge_calls)


def test_agent_qa_reports_missing_corpus_and_failures(fake_llm, mini_cfb, mini_pages):
    df = engine.annotate_cfb(mini_cfb).assign(perturbation_type="none", perturbation_level=0,
                                              gate_open=False)
    df.loc[1, "Question"] = "FAIL_CALL does Acme have a plan?"
    store = EvidenceStore(mini_pages[mini_pages.document == "acme_report"], company_documents(mini_cfb))
    out = coordination.run_agent_qa(df, store, None, progress=False)
    assert out["status"].tolist() == ["ok", "agent_error", "no_corpus", "no_corpus"]
    assert out["score"].isna().tolist() == [False, True, True, True]
    assert out.loc[2, "question_uid"] == "Beta|2022|Q1" and not out.loc[2, "corpus_available"]


class FakeIds(list):
    @property
    def shape(self):
        return (1, len(self))


class FakeInputs(dict):
    def to(self, device):
        self["moved_to"] = device
        return self


class FakeProcessor:
    def __init__(self, reply="B", raw=None):
        self.reply, self.raw, self.calls = reply, raw, []

    def apply_chat_template(self, messages, **options):
        self.calls.append((messages, options))
        return FakeInputs(input_ids=FakeIds(range(30)))

    def decode(self, tokens, skip_special_tokens=True):
        return self.reply if skip_special_tokens else (self.raw or self.reply)


class FakeModel:
    device = "cuda:0"

    def __init__(self, n_new=4):
        self.n_new, self.calls = n_new, []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [list(range(30)) + [7] * self.n_new]


def _local_backend(monkeypatch, processor, model):
    monkeypatch.setattr(llm_client, "BACKENDS", {1: "openai", 2: "openai", 3: "transformers"})
    monkeypatch.setattr(llm_client, "MODELS", {**llm_client.MODELS, 3: "Qwen/Qwen4-35B-A3B"})
    monkeypatch.setattr(llm_client, "_hf_models", {3: (processor, model)})
    monkeypatch.setattr(llm_client, "_thinking_verified", {})
    monkeypatch.setattr(llm_client, "_pause_until", 0.0)


def test_hf_model_is_loaded_as_the_model_card_instructs(monkeypatch):
    import sys
    import types

    loaded = {}

    class AutoProcessor:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            loaded["processor"] = (args, kwargs)
            return "processor"

    class AutoModelForMultimodalLM:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            loaded["model"] = (args, kwargs)
            return "model"

    fake = types.SimpleNamespace(AutoProcessor=AutoProcessor, AutoModelForMultimodalLM=AutoModelForMultimodalLM)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(llm_client, "MODELS", {**llm_client.MODELS, 3: "Qwen/Qwen4-35B-A3B"})
    monkeypatch.setattr(llm_client, "_hf_models", {})
    monkeypatch.delenv("LLM_TRUST_REMOTE_CODE_3", raising=False)
    assert llm_client.load_hf_model(3) == ("processor", "model")
    assert loaded["processor"] == (("Qwen/Qwen4-35B-A3B",), {})
    assert loaded["model"] == (("Qwen/Qwen4-35B-A3B",), {"device_map": "auto"})
    assert llm_client.load_hf_model(3) == ("processor", "model") and len(llm_client._hf_models) == 1

    monkeypatch.setattr(llm_client, "_hf_models", {})
    monkeypatch.setenv("LLM_TRUST_REMOTE_CODE_3", "1")
    llm_client.load_hf_model(3)
    assert loaded["processor"] == (("Qwen/Qwen4-35B-A3B",), {"trust_remote_code": True})
    assert loaded["model"] == (("Qwen/Qwen4-35B-A3B",), {"device_map": "auto", "trust_remote_code": True})

    def refuse(*args, **kwargs):
        raise ValueError("requires you to execute the tokenizer file. Please pass trust_remote_code=True")
    AutoProcessor.from_pretrained = staticmethod(refuse)
    monkeypatch.setattr(llm_client, "_hf_models", {})
    monkeypatch.delenv("LLM_TRUST_REMOTE_CODE_3")
    with pytest.raises(RuntimeError, match="LLM_TRUST_REMOTE_CODE_3=1"):
        llm_client.load_hf_model(3)


def test_local_backend_always_runs_with_reasoning_off(monkeypatch):
    processor, model = FakeProcessor(reply="21.29"), FakeModel(n_new=6)
    _local_backend(monkeypatch, processor, model)
    assert llm_client.is_configured(3)

    res = llm_client.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}], n=3, max_tokens=50)
    assert res.ok and res.text == "21.29" and not res.thinking_detected and not res.truncated
    assert (res.prompt_tokens, res.completion_tokens) == (30, 6)

    messages, options = processor.calls[0]
    assert options["enable_thinking"] is False and options["reasoning_effort"] == "off"
    assert options["add_generation_prompt"] is True
    assert messages[1] == {"role": "user", "content": [{"type": "text", "text": "q"}]}
    generation = model.calls[0]
    assert generation["do_sample"] is False and generation["max_new_tokens"] == 50
    assert generation["moved_to"] == "cuda:0" and "temperature" not in generation

    report = llm_client.assert_thinking_off([3])
    assert report[3]["thinking_off"] and report[3]["mode"] == "local_template"
    assert llm_client.describe()["backends"]["3"] == "transformers"


def test_local_backend_flags_and_refuses_a_model_that_thinks(monkeypatch):
    processor = FakeProcessor(reply="<think>let me compute</think>21.29", raw="<think>let me compute</think>21.29")
    _local_backend(monkeypatch, processor, FakeModel(n_new=40))
    res = llm_client.chat([{"role": "user", "content": "q"}], n=3)
    assert res.ok and res.thinking_detected and res.text == "21.29"
    with pytest.raises(RuntimeError, match="still thinking"):
        llm_client.assert_thinking_off([3])


def test_local_backend_sampling_settings(monkeypatch):
    import sys
    import types

    seeds = []
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(manual_seed=seeds.append))
    processor, model = FakeProcessor(), FakeModel()
    _local_backend(monkeypatch, processor, model)
    res = llm_client.chat([{"role": "user", "content": "q"}], n=3, temperature=0.7, top_p=0.8,
                          presence_penalty=1.5, extra_body={"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0})
    generation = model.calls[0]
    assert res.ok and generation["do_sample"] is True and generation["temperature"] == 0.7
    assert generation["top_p"] == 0.8 and generation["top_k"] == 20 and "presence_penalty" not in generation
    assert len(seeds) == 1 and processor.calls[0][1]["enable_thinking"] is False


def test_pipeline_runs_on_the_local_backend(monkeypatch, mini_esg):
    processor, model = FakeProcessor(reply="B"), FakeModel(n_new=2)
    _local_backend(monkeypatch, processor, model)
    monkeypatch.setattr(llm_client, "MODEL_N", 3)
    out = classification.run_classification(engine.build_esgenius_variants(mini_esg).head(6), progress=False)
    assert out["status"].eq("ok").all() and out["prediction"].eq("B").all()
    assert all(options["enable_thinking"] is False for _, options in processor.calls)
