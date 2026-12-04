"""Helpers shared by the pipelines: ordered concurrency and prompt de-duplication."""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm.auto import tqdm


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def run_concurrent(fn, items: list, max_workers: int = 16, desc: str = "", progress: bool = True) -> list:
    """
    Apply ``fn`` to every item concurrently and return the results **in input order**.
    ``fn`` must not raise; if it does anyway, the exception is returned in place of the
    result so one bad item can never drop or misalign the others.
    """
    results = [None] * len(items)
    if not items:
        return results
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items)))) as executor:
        futures = {executor.submit(fn, item): i for i, item in enumerate(items)}
        iterator = as_completed(futures)
        if progress:
            iterator = tqdm(iterator, total=len(futures), desc=desc)
        for future in iterator:
            i = futures[future]
            try:
                results[i] = future.result()
            except Exception as exc:
                results[i] = exc
    return results


def call_unique(prompts: list[str], call_fn, *, max_workers: int = 16, desc: str = "",
                progress: bool = True, dedupe: bool = True) -> tuple[list, list[bool]]:
    """
    Call ``call_fn(prompt)`` once per *distinct* prompt and fan the result out to every
    position that has that prompt.

    Rows the perturbation left untouched have exactly the clean row's prompt, so they get
    exactly the clean row's result: an unperturbed row can never differ from its clean
    row because of sampling noise, and no call is spent on it.

    Returns (results aligned with ``prompts``, reused flags). ``reused[i]`` is True when
    position i shares a call made for an earlier position.
    """
    if not dedupe:
        return run_concurrent(call_fn, prompts, max_workers, desc, progress), [False] * len(prompts)
    first_index: dict[str, int] = {}
    unique_prompts: list[str] = []
    slot: list[int] = []
    reused: list[bool] = []
    for prompt in prompts:
        h = prompt_hash(prompt)
        if h in first_index:
            reused.append(True)
        else:
            first_index[h] = len(unique_prompts)
            unique_prompts.append(prompt)
            reused.append(False)
        slot.append(first_index[h])
    unique_results = run_concurrent(call_fn, unique_prompts, max_workers, desc, progress)
    return [unique_results[s] for s in slot], reused
