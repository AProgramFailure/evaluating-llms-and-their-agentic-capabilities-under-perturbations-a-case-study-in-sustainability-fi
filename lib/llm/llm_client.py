"""
LLM client shared by every pipeline.

Configuration comes from the environment (``.env``):

    LLM_MODEL_<n>, LLM_API_KEY_<n>, LLM_BASE_URL_<n>   for n = 1, 2, 3
    LLM_BACKEND_<n>      how model n is reached:
                         "openai" (default) — an OpenAI-compatible HTTP endpoint;
                         "transformers" — the model is loaded in this process exactly as its
                         Hugging Face model card instructs (AutoProcessor +
                         AutoModelForMultimodalLM, device_map="auto"); LLM_MODEL_<n> is then
                         the Hugging Face id, e.g. Qwen/Qwen4-35B-A3B, and no key or URL is
                         needed. Needs a GPU machine with transformers, torch and accelerate.
    LLM_TRUST_REMOTE_CODE_<n>  set to 1 to load model n with trust_remote_code=True. Qwen4's
                         tokenizer and processor are Python files in the model repository
                         (they also need `pip install tiktoken`), so Qwen/Qwen4-35B-A3B only
                         loads with this set. It runs code downloaded from the model
                         repository, which is why it is off unless you switch it on.
    LLM_ACTIVE_MODEL_N   which model answers            (default 1)
    LLM_JUDGE_MODEL_N    which model judges             (default: the first configured
                         model that is NOT the answering model, so a model never grades
                         its own answers when a second one is available)
    LLM_THINKING_OFF_<n> how thinking is disabled for model n. Thinking is ALWAYS off in
                         this project: every call sends the switch, every response is
                         checked for reasoning output, and assert_thinking_off() refuses
                         to start a run if a model still thinks.
                         "chat_template" (default) sends chat_template_kwargs with
                         enable_thinking=False and reasoning_effort="off" — the two switches
                         the Qwen4 model card documents; verified to switch thinking off on
                         UTM, UTM2 and UTM3;
                         "reasoning_effort" sends a top-level reasoning_effort="off" (the
                         gateway rejects it for UTM/UTM2 and ignores it for UTM3 — do not
                         use it there);
                         "none" sends nothing (only for servers that cannot think).
                         With the "transformers" backend the chat template is always
                         rendered with enable_thinking=False and reasoning_effort="off".
    LLM_SAMPLING_PROFILE "deterministic" (default, temperature 0) or "qwen_nonthinking"
                         (the sampling settings the Qwen model card recommends without
                         thinking). Sampled requests carry a seed derived from the prompt
                         and LLM_SEED, so a run can be reproduced and replicate runs differ.
    LLM_SEED             base seed for sampled requests (default 0; use 1, 2, 3 for replicates)
    LLM_MAX_RPM          requests per minute the client may send, over all threads
                         (default 0 = no client-side limit). Whatever the setting, an HTTP 429
                         pauses every thread and lowers the rate automatically, and the
                         request is retried — a rate limit never turns into a failed row.

Use :func:`chat` for all calls. It never raises: it retries with backoff, enforces a
request timeout and a completion-token cap, and reports failures in the result so the
caller can keep the row and record what happened.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass

from dotenv import load_dotenv

load_dotenv()

MODEL_1 = os.getenv("LLM_MODEL_1") or None
MODEL_2 = os.getenv("LLM_MODEL_2") or None
MODEL_3 = os.getenv("LLM_MODEL_3") or None
MODELS = {1: MODEL_1, 2: MODEL_2, 3: MODEL_3}


BACKENDS = {n: (os.getenv(f"LLM_BACKEND_{n}") or "openai").strip().lower() for n in MODELS}
for _n, _backend in BACKENDS.items():
    if _backend not in ("openai", "transformers"):
        raise ValueError(f"LLM_BACKEND_{_n}={_backend!r}; choose 'openai' or 'transformers'")


def is_configured(n: int) -> bool:
    """True if model n can be called: a name plus, for HTTP endpoints, a key and a base URL."""
    if BACKENDS.get(n) == "transformers":
        return bool(MODELS.get(n))
    return bool(MODELS.get(n) and os.getenv(f"LLM_API_KEY_{n}") and os.getenv(f"LLM_BASE_URL_{n}"))


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, "") or default)
    except ValueError:
        value = default
    return value if value in MODELS else default


MODEL_N = _env_int("LLM_ACTIVE_MODEL_N", 1)
MODEL = MODELS[MODEL_N]


def _default_judge_n() -> int:
    for n in (2, 3, 1):
        if n != MODEL_N and is_configured(n):
            return n
    return MODEL_N


JUDGE_MODEL_N = _env_int("LLM_JUDGE_MODEL_N", _default_judge_n())
JUDGE_MODEL = MODELS[JUDGE_MODEL_N]
JUDGE_IS_SELF = JUDGE_MODEL_N == MODEL_N

COSTS = {
    1: {"input": 0.15, "output": 0.95},
    2: {"input": 0.15, "output": 1.15},
    3: {"input": None, "output": None},
}

SAMPLING_PROFILES = {
    "deterministic":    {"temperature": 0.0},
    "qwen_nonthinking": {"temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5,
                         "extra_body": {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}},
}
SAMPLING_PROFILE = os.getenv("LLM_SAMPLING_PROFILE", "deterministic")
if SAMPLING_PROFILE not in SAMPLING_PROFILES:
    raise ValueError(f"LLM_SAMPLING_PROFILE={SAMPLING_PROFILE!r}; choose from {list(SAMPLING_PROFILES)}")
SEED_BASE = int(os.getenv("LLM_SEED", "0") or 0)

DEFAULT_TEMPERATURE = SAMPLING_PROFILES[SAMPLING_PROFILE]["temperature"]
DEFAULT_TIMEOUT_S = 180.0
DEFAULT_MAX_TOKENS = 2048
DEFAULT_MAX_ATTEMPTS = 3
RETRY_BACKOFF_S = 2.0

MAX_RPM = int(os.getenv("LLM_MAX_RPM", "0") or 0)
RATE_LIMIT_PAUSE_S = 15.0
RATE_LIMIT_WAIT_BUDGET_S = 900.0
_rate_lock = threading.Lock()
_sent_times: deque = deque()
_pause_until = 0.0
_effective_rpm = MAX_RPM


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks that some models include in their output."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


_THINKING_OFF_BODIES = {
    "chat_template":    {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
    "reasoning_effort": {"reasoning_effort": "off"},
    "none":             None,
    "local_template":   None,
}


def _thinking_mode(n: int) -> str:
    if BACKENDS.get(n) == "transformers":
        return "local_template"
    mode = os.getenv(f"LLM_THINKING_OFF_{n}")
    if mode in _THINKING_OFF_BODIES:
        return mode
    return "none" if "openai.com" in (os.getenv(f"LLM_BASE_URL_{n}") or "") else "chat_template"


THINKING_OFF_MODE = {n: _thinking_mode(n) for n in MODELS}
_THINKING_OFF_EXTRA_BODY = {n: _THINKING_OFF_BODIES[mode] for n, mode in THINKING_OFF_MODE.items()}

_clients = {}


def get_client(n: int = 1):
    """Return the OpenAI client for model n (1, 2, or 3)."""
    if n not in _clients:
        from openai import OpenAI
        _clients[n] = OpenAI(
            api_key=os.getenv(f"LLM_API_KEY_{n}"),
            base_url=os.getenv(f"LLM_BASE_URL_{n}"),
            timeout=DEFAULT_TIMEOUT_S,
            max_retries=0,
        )
    return _clients[n]


def cost_usd(prompt_tokens, completion_tokens, n: int) -> float | None:
    """Cost in USD from token counts. None if pricing or usage is unknown."""
    pricing = COSTS.get(n, {})
    if pricing.get("input") is None or pricing.get("output") is None:
        return None
    if prompt_tokens is None or completion_tokens is None:
        return None
    return (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000


def compute_cost(response, n: int) -> float | None:
    """Cost in USD for a single API response based on token usage."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return cost_usd(usage.prompt_tokens, usage.completion_tokens, n)


HF_THINKING_OFF = {"enable_thinking": False, "reasoning_effort": "off"}
_hf_models: dict = {}
_hf_load_lock = threading.Lock()
_hf_generate_lock = threading.Lock()


def load_hf_model(n: int):
    """
    Load (processor, model) for model n the way the Hugging Face model card instructs.
    Loaded once per process and shared by all threads.
    """
    with _hf_load_lock:
        if n not in _hf_models:
            from transformers import AutoModelForMultimodalLM, AutoProcessor

            model_id = MODELS[n]
            trust = (os.getenv(f"LLM_TRUST_REMOTE_CODE_{n}") or "").strip().lower() in ("1", "true", "yes")
            extra = {"trust_remote_code": True} if trust else {}
            try:
                processor = AutoProcessor.from_pretrained(model_id, **extra)
                model = AutoModelForMultimodalLM.from_pretrained(model_id, device_map="auto", **extra)
            except Exception as exc:
                if "trust_remote_code" in str(exc) and not trust:
                    raise RuntimeError(
                        f"{model_id} ships its own tokenizer/processor code. Set "
                        f"LLM_TRUST_REMOTE_CODE_{n}=1 (and `pip install tiktoken`) to load it."
                    ) from exc
                raise
            _hf_models[n] = (processor, model)
        return _hf_models[n]


def _hf_inputs(processor, messages: list[dict]):
    """Render the chat template with thinking switched off and tokenize it."""
    options = dict(add_generation_prompt=True, tokenize=True, return_dict=True,
                   return_tensors="pt", **HF_THINKING_OFF)
    typed = [{"role": m["role"], "content": [{"type": "text", "text": str(m["content"])}]}
             for m in messages]
    try:
        return processor.apply_chat_template(typed, **options)
    except Exception:
        return processor.apply_chat_template(messages, **options)


def _hf_completion(messages: list[dict], n: int, temperature: float = 0.0,
                   max_tokens: int = 2048, **kwargs) -> tuple:
    """
    One generation with the locally loaded model. Returns (response, latency_ms) where
    response has the shape of an OpenAI chat completion, so the rest of the client does
    not care which backend answered. Reasoning is always off; if the model emits a
    <think> block anyway it is reported as reasoning and flagged by chat().
    """
    from types import SimpleNamespace

    processor, model = load_hf_model(n)
    inputs = _hf_inputs(processor, messages)
    device = getattr(model, "device", None)
    if device is not None and hasattr(inputs, "to"):
        inputs = inputs.to(device)

    extra = kwargs.get("extra_body") or {}
    generation = {"max_new_tokens": int(max_tokens), "do_sample": temperature > 0}
    if temperature > 0:
        generation["temperature"] = temperature
        if kwargs.get("top_p") is not None:
            generation["top_p"] = kwargs["top_p"]
        for key in ("top_k", "min_p", "repetition_penalty"):
            if extra.get(key) is not None:
                generation[key] = extra[key]

    t0 = time.perf_counter()
    with _hf_generate_lock:
        if temperature > 0 and kwargs.get("seed") is not None:
            import torch

            torch.manual_seed(int(kwargs["seed"]))
        output = model.generate(**inputs, **generation)
    latency_ms = (time.perf_counter() - t0) * 1000

    prompt_tokens = int(inputs["input_ids"].shape[-1])
    new_tokens = output[0][prompt_tokens:]
    raw = processor.decode(new_tokens, skip_special_tokens=False)
    text = processor.decode(new_tokens, skip_special_tokens=True)
    completion_tokens = len(new_tokens)
    thought = None
    if "<think>" in raw or "<think>" in text:
        thought = raw
        text = strip_thinking(text)
    message = SimpleNamespace(content=text, reasoning_content=thought, model_extra={})
    choice = SimpleNamespace(message=message,
                             finish_reason="length" if completion_tokens >= int(max_tokens) else "stop")
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[choice], usage=usage, model=MODELS.get(n)), latency_ms


def timed_completion(messages: list[dict], model: str = None, n: int = 1, **kwargs) -> tuple:
    """
    Low-level call: chat.completions.create → (response, latency_ms). Raises on failure.
    Thinking is disabled automatically per model. Pass extra_body explicitly to override.
    Prefer :func:`chat`, which adds retries, limits and failure reporting.
    """
    if BACKENDS.get(n) == "transformers":
        return _hf_completion(messages, n, **kwargs)

    client = get_client(n)
    model = model or MODELS.get(n) or MODEL

    thinking_off = _THINKING_OFF_EXTRA_BODY.get(n)
    if thinking_off is not None:
        body = dict(kwargs.get("extra_body") or {})
        for key, value in thinking_off.items():
            body[key] = {**(body.get(key) or {}), **value} if isinstance(value, dict) else value
        kwargs["extra_body"] = body

    t0 = time.perf_counter()
    response = client.chat.completions.create(model=model, messages=messages, **kwargs)
    latency_ms = (time.perf_counter() - t0) * 1000
    return response, latency_ms


@dataclass
class ChatResult:
    text: str = ""
    status: str = "ok"
    error: str | None = None
    attempts: int = 0
    rate_limit_waits: int = 0
    latency_ms: float | None = None
    total_latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    truncated: bool = False
    thinking_detected: bool = False
    model: str | None = None
    model_n: int | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def as_dict(self, prefix: str = "") -> dict:
        return {f"{prefix}{k}": v for k, v in asdict(self).items()}


_thinking_lock = threading.Lock()
_calls_ok = 0
_calls_with_thinking = 0
_thinking_verified: dict[int, bool] = {}

_THINKING_PROBE = [{"role": "user", "content":
                    "A report states emissions of 1,630,000 tCO2e and revenue of 76,555 million USD. "
                    "What is the carbon intensity in tCO2e per million USD? Reply with the number only."}]
_THINKING_PROBE_MAX_TOKENS = 64


def _has_reasoning(message) -> bool:
    """True if the server returned reasoning in a separate field (hidden thinking)."""
    extra = getattr(message, "model_extra", None) or {}
    for name in ("reasoning_content", "reasoning"):
        if getattr(message, name, None) or extra.get(name):
            return True
    return False


def _count_call(thinking: bool) -> None:
    global _calls_ok, _calls_with_thinking
    with _thinking_lock:
        _calls_ok += 1
        _calls_with_thinking += int(thinking)


def thinking_stats() -> dict:
    """Successful calls made by this process and how many of them contained thinking."""
    with _thinking_lock:
        return {"calls": _calls_ok, "calls_with_thinking": _calls_with_thinking}


def verify_thinking_off(n: int | None = None) -> dict:
    """
    Check on the live model that thinking is really off: no <think> block, no reasoning
    field, and a short completion for a question a thinking model would reason about.
    """
    n = MODEL_N if n is None else n
    res = chat(_THINKING_PROBE, n=n, max_tokens=1024)
    off = bool(res.ok and not res.thinking_detected
               and (res.completion_tokens or 0) <= _THINKING_PROBE_MAX_TOKENS)
    return {"model_n": n, "model": MODELS.get(n), "reachable": res.ok, "error": res.error,
            "thinking_off": off, "thinking_detected": res.thinking_detected,
            "completion_tokens": res.completion_tokens,
            "mode": "local_template" if BACKENDS.get(n) == "transformers" else THINKING_OFF_MODE.get(n)}


def assert_thinking_off(models: list[int] | None = None) -> dict:
    """
    Refuse to start a run unless thinking is off on every model the run uses
    (default: the answering model and the judge). Checked once per model per process.
    """
    report = {}
    for n in models or sorted({MODEL_N, JUDGE_MODEL_N}):
        if _thinking_verified.get(n):
            report[n] = {"model_n": n, "model": MODELS.get(n), "thinking_off": True, "cached": True}
            continue
        check = verify_thinking_off(n)
        report[n] = check
        if not check["reachable"]:
            raise RuntimeError(f"Model {n} ({check['model']}) cannot be reached: {check['error']}")
        if not check["thinking_off"]:
            raise RuntimeError(
                f"Model {n} ({check['model']}) is still thinking with LLM_THINKING_OFF_{n}="
                f"{check['mode']!r} (reasoning returned: {check['thinking_detected']}, "
                f"{check['completion_tokens']} completion tokens on the probe). "
                f"Set LLM_THINKING_OFF_{n} to a mode that works for this server."
            )
        _thinking_verified[n] = True
    return report


def _throttle() -> None:
    """Block until a request may be sent (client RPM limit and pauses set after a 429)."""
    while True:
        with _rate_lock:
            now = time.monotonic()
            while _sent_times and now - _sent_times[0] >= 60.0:
                _sent_times.popleft()
            wait = _pause_until - now
            if wait <= 0 and _effective_rpm and len(_sent_times) >= _effective_rpm:
                wait = 60.0 - (now - _sent_times[0]) + 0.05
            if wait <= 0:
                _sent_times.append(now)
                return
        time.sleep(min(wait, 5.0))


def _is_rate_limit(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) == 429 or type(exc).__name__ == "RateLimitError":
        return True
    text = str(exc).lower()
    return "429" in text or "rate limit" in text or "rpm limit" in text


def _note_rate_limit(exc: Exception) -> float:
    """Pause all threads after a 429 and lower the client-side rate. Returns the pause in seconds."""
    global _pause_until, _effective_rpm
    pause = RATE_LIMIT_PAUSE_S
    try:
        retry_after = exc.response.headers.get("retry-after")
        if retry_after:
            pause = max(1.0, min(120.0, float(retry_after)))
    except Exception:
        pass
    with _rate_lock:
        now = time.monotonic()
        observed = len(_sent_times)
        if not _effective_rpm or observed < _effective_rpm:
            _effective_rpm = max(10, int(observed * 0.9))
        _pause_until = max(_pause_until, now + pause)
    return pause


def rate_limit_state() -> dict:
    """Current client-side rate limit (0 = unlimited) — recorded in run manifests."""
    with _rate_lock:
        return {"configured_max_rpm": MAX_RPM, "effective_max_rpm": _effective_rpm}


def chat(
    messages: list[dict],
    *,
    n: int | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: float = DEFAULT_TIMEOUT_S,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    **kwargs,
) -> ChatResult:
    """
    One chat completion with a timeout, a token cap, retries and rate-limit handling.
    Never raises.

    Returns a :class:`ChatResult`. On failure ``status == "error"`` and ``error`` holds
    the last exception, so the caller can keep the row instead of losing it. HTTP 429
    responses are waited out (up to RATE_LIMIT_WAIT_BUDGET_S) and do not use up attempts.
    """
    n = MODEL_N if n is None else n
    result = ChatResult(model=MODELS.get(n), model_n=n)
    for key, value in SAMPLING_PROFILES[SAMPLING_PROFILE].items():
        if key == "extra_body":
            kwargs["extra_body"] = {**value, **(kwargs.get("extra_body") or {})}
        elif key != "temperature":
            kwargs.setdefault(key, value)
    if temperature > 0:
        kwargs.setdefault("seed", request_seed(messages))

    t_start = time.perf_counter()
    failures = 0
    rate_limit_waited = 0.0
    while True:
        _throttle()
        result.attempts += 1
        try:
            response, latency_ms = timed_completion(
                messages, n=n, temperature=temperature, max_tokens=max_tokens,
                timeout=timeout, **kwargs,
            )
            choice = response.choices[0]
            usage = getattr(response, "usage", None)
            raw = choice.message.content or ""
            result.thinking_detected = "<think>" in raw or _has_reasoning(choice.message)
            _count_call(result.thinking_detected)
            result.text = strip_thinking(raw)
            result.latency_ms = latency_ms
            result.prompt_tokens = getattr(usage, "prompt_tokens", None)
            result.completion_tokens = getattr(usage, "completion_tokens", None)
            result.cost_usd = cost_usd(result.prompt_tokens, result.completion_tokens, n)
            result.truncated = getattr(choice, "finish_reason", None) == "length"
            result.status, result.error = "ok", None
            break
        except Exception as exc:
            result.status = "error"
            result.error = f"{type(exc).__name__}: {exc}"[:500]
            if _is_rate_limit(exc) and rate_limit_waited < RATE_LIMIT_WAIT_BUDGET_S:
                rate_limit_waited += _note_rate_limit(exc)
                result.rate_limit_waits += 1
                continue
            failures += 1
            if failures >= max_attempts:
                break
            time.sleep(RETRY_BACKOFF_S * (2 ** (failures - 1)))
    result.total_latency_ms = (time.perf_counter() - t_start) * 1000
    return result


def request_seed(messages: list[dict]) -> int:
    """Seed for a sampled request: fixed for a given prompt and LLM_SEED, so a run can be repeated."""
    key = json.dumps(messages, sort_keys=True, ensure_ascii=False) + f"|{SEED_BASE}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big") % (2 ** 31)


def describe() -> dict:
    """Model configuration recorded in every run manifest."""
    return {
        "model": MODEL, "model_n": MODEL_N,
        "judge_model": JUDGE_MODEL, "judge_model_n": JUDGE_MODEL_N,
        "judge_is_self": JUDGE_IS_SELF,
        "sampling_profile": SAMPLING_PROFILE, "seed_base": SEED_BASE,
        "thinking_off": {str(n): mode for n, mode in THINKING_OFF_MODE.items() if is_configured(n)},
        "backends": {str(n): backend for n, backend in BACKENDS.items() if is_configured(n)},
        "temperature": DEFAULT_TEMPERATURE, "max_tokens": DEFAULT_MAX_TOKENS,
        "timeout_s": DEFAULT_TIMEOUT_S, "max_attempts": DEFAULT_MAX_ATTEMPTS,
        **rate_limit_state(),
        "thinking_off_verified": {str(n): bool(v) for n, v in sorted(_thinking_verified.items())},
        "thinking": thinking_stats(),
    }
