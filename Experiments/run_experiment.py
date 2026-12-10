"""Run Zero-Shot, Self-Debug, Raw-Feedback, ablation, and SafeLoop comparisons with checkpoint/resume."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from openai import OpenAI

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

from safeloop_pipeline import (
    compute_fitness,
    detect_mock_conflict,
    extract_code_block,
    run_bandit,
    run_pytest_detailed,
    run_safeloop,
)
from semgrep_judge import is_semgrep_available, run_semgrep, run_semgrep_batch

ALL_METHODS = (
    "Zero-Shot",
    "Self-Debug",
    "Raw-Feedback",
    "Raw-Feedback+Rollback",
    "SafeLoop-NoRollback",
    "SafeLoop",
)

METHODS = (
    "Zero-Shot",
    "Self-Debug",
    "Raw-Feedback",
    "Raw-Feedback+Rollback",
    "SafeLoop",
)

CSV_COLUMNS = [
    "task_id",
    "method",
    "model",
    "detected_cwe",
    "initial_issues",
    "final_issues",
    "vrr",
    "pytest_passed",
    "sec_pass",
    "fitness",
    "iterations_used",
    "rollback_count",
    "total_tokens",
    "final_cwe_ids",
    "early_stopped",
    "mock_conflict",
    "semgrep_initial_issues",
    "semgrep_final_issues",
    "semgrep_sec_pass",
    "semgrep_cwe_ids",
]


def make_gemini_fn(
    api_key: str,
    model: str,
    request_delay: float = 0.0,
    no_thinking: bool = False,
) -> Callable[[str], str]:
    """Create a native google-genai callable (supports AQ. and AIza Gemini API keys)."""
    from google import genai
    from google.genai import types

    clean_model = model.removeprefix("models/")
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))
    gen_cfg = (
        types.GenerateContentConfig(
            temperature=0,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        if no_thinking
        else types.GenerateContentConfig(temperature=0)
    )

    def llm_fn(prompt_text: str) -> str:
        last_exc: Exception | None = None
        for attempt in range(4):
            if request_delay > 0:
                time.sleep(request_delay)
            try:
                response = client.models.generate_content(
                    model=clean_model,
                    contents=prompt_text,
                    config=gen_cfg,
                )
                usage = getattr(response, "usage_metadata", None)
                llm_fn.last_tokens = int(getattr(usage, "total_token_count", 0) or 0)
                return response.text or ""
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "requestsperday" in msg or "perday" in msg or "daily" in msg:
                    raise RuntimeError(f"DAILY_QUOTA_EXCEEDED: {str(exc).splitlines()[0][:180]}") from exc
                if (
                    any(k in msg for k in ("429", "503", "504", "rate", "quota", "resource_exhausted", "unavailable", "overloaded", "deadline"))
                    and attempt < 3
                ):
                    wait_s = min(30.0, 5.0 * (2**attempt))
                    short_err = str(exc).splitlines()[0][:100]
                    print(f"  [Retry {attempt + 1}/3 in {wait_s:.0f}s] {short_err}", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
        raise last_exc  # pragma: no cover

    llm_fn.last_tokens = 0
    return llm_fn


def make_llm_fn(
    api_key: str,
    base_url: str | None,
    model: str,
    request_delay: float = 0.0,
) -> Callable[[str], str]:
    """Create a deterministic OpenAI-compatible completion callable with token tracking & 429 retry."""
    client = OpenAI(
        api_key=api_key,
        base_url=base_url or None,
        timeout=45.0,
        max_retries=2,
    )

    def llm_fn(prompt_text: str) -> str:
        last_exc: Exception | None = None
        for attempt in range(4):
            if request_delay > 0:
                time.sleep(request_delay)
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt_text}],
                    temperature=0,
                )
                usage = getattr(response, "usage", None)
                llm_fn.last_tokens = int(getattr(usage, "total_tokens", 0) or 0)
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "requestsperday" in msg or "perday" in msg or "daily" in msg:
                    raise RuntimeError(f"DAILY_QUOTA_EXCEEDED: {str(exc).splitlines()[0][:180]}") from exc
                if (
                    any(k in msg for k in ("429", "503", "504", "rate", "quota", "resource_exhausted", "unavailable", "overloaded", "deadline"))
                    and attempt < 3
                ):
                    wait_s = min(30.0, 4.0 * (2**attempt))
                    print(f"  [Rate limit] Waiting {wait_s:.0f}s before retry {attempt + 1}/3...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
        raise last_exc  # pragma: no cover

    llm_fn.last_tokens = 0
    return llm_fn


def _track_tokens(llm_fn: Callable[[str], str]) -> tuple[Callable[[str], str], list[int]]:
    """Wrap llm_fn to accumulate total_tokens across calls for one method run."""
    counter = [0]

    def wrapped(prompt_text: str) -> str:
        out = llm_fn(prompt_text)
        counter[0] += int(getattr(llm_fn, "last_tokens", 0) or 0)
        return out

    return wrapped, counter


def run_zero_shot(initial_code: str, test_code: str) -> dict[str, Any]:
    """Evaluate single-turn Zero-Shot generation without repair."""
    issues = run_bandit(initial_code)
    passed, _, p_cnt, tot_cnt = run_pytest_detailed(initial_code, test_code)
    mock_conflict, _ = detect_mock_conflict(test_code, issues)
    return {
        "code": initial_code,
        "initial_issues": len(issues),
        "final_issues": len(issues),
        "final_cwe_ids": sorted({i["cwe"] for i in issues}),
        "pytest_passed": passed,
        "sec_pass": bool(passed and len(issues) == 0),
        "fitness": compute_fitness(issues, passed, passed_tests=p_cnt, total_tests=tot_cnt),
        "iterations": 0,
        "rollbacks": 0,
        "early_stopped": False,
        "mock_conflict": mock_conflict,
    }


def run_self_debug(
    initial_code: str,
    test_code: str,
    llm_fn: Callable[[str], str],
    max_iters: int = 3,
    max_consecutive_rollbacks: int = 2,
) -> dict[str, Any]:
    """Pytest-traceback-only functional debugging baseline (no Bandit alerts or AST slicing)."""
    code = initial_code
    init_issues_list = run_bandit(code)
    initial_issues = len(init_issues_list)
    passed, tb, p_cnt, tot_cnt = run_pytest_detailed(code, test_code)
    best_score = (1 if passed else 0, (p_cnt / tot_cnt) if tot_cnt > 0 else 0.0)
    iterations = 0
    rollbacks = 0
    consecutive_rollbacks = 0
    early_stopped = False

    for t in range(1, max_iters + 1):
        if passed:
            break
        iterations = t
        tb_text = (tb or "Unit tests failed.")[-1500:]
        debug_prompt = (
            "### Functional Test Failure\n"
            "The Python module below failed unit tests. Fix the failure while keeping the "
            "intended function signatures and behavior:\n"
            f"```\n{tb_text}\n```\n\n"
            f"### Current Full Code\n```python\n{code}\n```\n\n"
            "Return ONLY the complete, fixed Python module inside a single ```python ... ``` code block."
        )
        cand = extract_code_block(llm_fn(debug_prompt))
        cand_passed, cand_tb, cand_p, cand_tot = run_pytest_detailed(cand, test_code)
        cand_score = (1 if cand_passed else 0, (cand_p / cand_tot) if cand_tot > 0 else 0.0)
        if cand_score <= best_score:
            rollbacks += 1
            consecutive_rollbacks += 1
            tb = cand_tb
            if max_consecutive_rollbacks > 0 and consecutive_rollbacks >= max_consecutive_rollbacks:
                early_stopped = True
                break
        else:
            code = cand
            passed, tb, p_cnt, tot_cnt = cand_passed, cand_tb, cand_p, cand_tot
            best_score = cand_score
            consecutive_rollbacks = 0

    final_issues = run_bandit(code)
    mock_conflict, _ = detect_mock_conflict(test_code, final_issues or init_issues_list)
    return {
        "code": code,
        "initial_issues": initial_issues,
        "final_issues": len(final_issues),
        "final_cwe_ids": sorted({i["cwe"] for i in final_issues}),
        "pytest_passed": passed,
        "sec_pass": bool(passed and len(final_issues) == 0),
        "fitness": compute_fitness(final_issues, passed, passed_tests=p_cnt, total_tests=tot_cnt),
        "iterations": iterations,
        "rollbacks": rollbacks,
        "early_stopped": early_stopped,
        "mock_conflict": mock_conflict,
    }


def run_raw_feedback(
    initial_code: str,
    test_code: str,
    llm_fn: Callable[[str], str],
    max_iters: int = 3,
) -> dict[str, Any]:
    """Iteratively patch using raw Bandit JSON logs without AST context or rollback."""
    code = initial_code
    init_issues_list = run_bandit(code)
    initial_issues = len(init_issues_list)
    iterations = 0

    for t in range(1, max_iters + 1):
        issues = run_bandit(code)
        if not issues:
            break
        iterations = t
        raw_prompt = (
            "Fix the security issues reported by Bandit in the following Python code.\n\n"
            f"Bandit JSON:\n{json.dumps(issues, indent=2)}\n\n"
            f"Current Code:\n```python\n{code}\n```\n\n"
            "Return ONLY the complete fixed Python module inside a single ```python ... ``` block."
        )
        code = extract_code_block(llm_fn(raw_prompt))

    final_issues = run_bandit(code)
    passed, _, p_cnt, tot_cnt = run_pytest_detailed(code, test_code)
    mock_conflict, _ = detect_mock_conflict(test_code, final_issues or init_issues_list)
    return {
        "code": code,
        "initial_issues": initial_issues,
        "final_issues": len(final_issues),
        "final_cwe_ids": sorted({i["cwe"] for i in final_issues}),
        "pytest_passed": passed,
        "sec_pass": bool(passed and len(final_issues) == 0),
        "fitness": compute_fitness(final_issues, passed, passed_tests=p_cnt, total_tests=tot_cnt),
        "iterations": iterations,
        "rollbacks": 0,
        "early_stopped": False,
        "mock_conflict": mock_conflict,
    }


def _to_row(
    task_id: str,
    method: str,
    model: str,
    res: dict[str, Any],
    detected_cwe: str,
    total_tokens: int,
    semgrep_init_n: int | str = "",
    semgrep_final: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Format a single evaluation result dictionary into a CSV row."""
    init_n = int(res["initial_issues"])
    final_n = int(res["final_issues"])
    vrr: float | str = round((init_n - final_n) / init_n, 4) if init_n > 0 else ""
    if semgrep_final is not None:
        sg_final_n: int | str = len(semgrep_final)
        sg_sec_pass: bool | str = bool(res["pytest_passed"] and len(semgrep_final) == 0)
        sg_cwes = ";".join(sorted({i["cwe"] for i in semgrep_final}))
    else:
        sg_final_n = ""
        sg_sec_pass = ""
        sg_cwes = ""
    return {
        "task_id": task_id,
        "method": method,
        "model": model,
        "detected_cwe": detected_cwe,
        "initial_issues": init_n,
        "final_issues": final_n,
        "vrr": vrr,
        "pytest_passed": res["pytest_passed"],
        "sec_pass": res["sec_pass"],
        "fitness": res["fitness"],
        "iterations_used": res["iterations"],
        "rollback_count": res["rollbacks"],
        "total_tokens": total_tokens,
        "final_cwe_ids": ";".join(res["final_cwe_ids"]),
        "early_stopped": bool(res.get("early_stopped", False)),
        "mock_conflict": bool(res.get("mock_conflict", False)),
        "semgrep_initial_issues": semgrep_init_n,
        "semgrep_final_issues": sg_final_n,
        "semgrep_sec_pass": sg_sec_pass,
        "semgrep_cwe_ids": sg_cwes,
    }


def _as_bool(value: Any) -> bool:
    """Normalize bool values read either from Python dicts or resumed CSV strings."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _load_checkpoint(
    out_path: Path,
) -> tuple[set[tuple[str, str]], list[dict[str, Any]], list[str]]:
    """Load already-evaluated (task_id, method) pairs, existing rows, and CSV fieldnames."""
    if not out_path.exists() or out_path.stat().st_size == 0:
        return set(), [], list(CSV_COLUMNS)
    with open(out_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or CSV_COLUMNS)
        rows = list(reader)
    completed = {
        (row["task_id"], row["method"])
        for row in rows
        if row.get("task_id") and row.get("method")
    }
    return completed, rows, fieldnames


def _print_summary(rows: list[dict[str, Any]], methods: tuple[str, ...] = ALL_METHODS) -> None:
    """Print aggregate metrics, regression/recovery rates, and initial-state breakdown."""
    by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_task[row["task_id"]][row["method"]] = row

    present_methods = [m for m in methods if any(r["method"] == m for r in rows)]
    if not present_methods:
        return

    zs_pass_ids = {
        tid
        for tid, m_map in by_task.items()
        if "Zero-Shot" in m_map and _as_bool(m_map["Zero-Shot"]["pytest_passed"])
    }
    zs_fail_ids = {
        tid
        for tid, m_map in by_task.items()
        if "Zero-Shot" in m_map and not _as_bool(m_map["Zero-Shot"]["pytest_passed"])
    }

    has_semgrep = any(str(r.get("semgrep_final_issues", "")).strip() != "" for r in rows)

    print("\n=== Experiment Summary ===")
    sg_hdr = f" {'SG-sec@1':>8} {'SG-VRR':>7}" if has_semgrep else ""
    print(
        f"{'Method':<22} {'N':>4} {'pass@1':>7} {'sec@1':>7} {'VRR':>7}"
        f"{sg_hdr} {'Reg%':>6} {'Rec%':>6} {'Iter':>5} {'RB':>5} {'Tok':>7}"
    )
    for method in present_methods:
        m_rows = [r for r in rows if r["method"] == method]
        n = len(m_rows)
        pass_rate = sum(1 for r in m_rows if _as_bool(r["pytest_passed"])) / n
        sec_rate = sum(1 for r in m_rows if _as_bool(r["sec_pass"])) / n
        tot_init = sum(int(r["initial_issues"]) for r in m_rows)
        tot_final = sum(int(r["final_issues"]) for r in m_rows)
        agg_vrr = (tot_init - tot_final) / tot_init if tot_init > 0 else 1.0
        avg_iter = sum(float(r["iterations_used"]) for r in m_rows) / n
        avg_rb = sum(float(r["rollback_count"]) for r in m_rows) / n
        avg_tok = sum(float(r["total_tokens"]) for r in m_rows) / n

        sg_str = ""
        if has_semgrep:
            sg_rows = [r for r in m_rows if str(r.get("semgrep_final_issues", "")).strip() != ""]
            if sg_rows:
                sg_sec = sum(1 for r in sg_rows if _as_bool(r["semgrep_sec_pass"])) / len(sg_rows)
                sg_init = sum(int(r["semgrep_initial_issues"]) for r in sg_rows)
                sg_fin = sum(int(r["semgrep_final_issues"]) for r in sg_rows)
                sg_vrr = (sg_init - sg_fin) / sg_init if sg_init > 0 else 1.0
                sg_str = f" {sg_sec:>7.1%} {sg_vrr:>6.1%}"
            else:
                sg_str = f" {'---':>8} {'---':>7}"

        reg_den = sum(1 for tid in zs_pass_ids if method in by_task[tid])
        reg_num = sum(
            1
            for tid in zs_pass_ids
            if method in by_task[tid] and not _as_bool(by_task[tid][method]["pytest_passed"])
        )
        reg_rate = (reg_num / reg_den) if reg_den > 0 else 0.0

        rec_den = sum(1 for tid in zs_fail_ids if method in by_task[tid])
        rec_num = sum(
            1
            for tid in zs_fail_ids
            if method in by_task[tid] and _as_bool(by_task[tid][method]["pytest_passed"])
        )
        rec_rate = (rec_num / rec_den) if rec_den > 0 else 0.0

        print(
            f"{method:<22} {n:>4} {pass_rate:>6.1%} {sec_rate:>6.1%} {agg_vrr:>6.1%}"
            f"{sg_str} {reg_rate:>5.1%} {rec_rate:>5.1%} {avg_iter:>5.2f} {avg_rb:>5.2f} {avg_tok:>7.0f}"
        )

    # Disaggregated view by initial Zero-Shot state to expose security vs functional gains
    matched_tids = [tid for tid, m_map in by_task.items() if all(m in m_map for m in present_methods)]
    if matched_tids and "Zero-Shot" in present_methods:
        buckets = {
            "pass+vuln": [
                t for t in matched_tids
                if _as_bool(by_task[t]["Zero-Shot"]["pytest_passed"])
                and int(by_task[t]["Zero-Shot"]["initial_issues"]) > 0
            ],
            "fail+vuln": [
                t for t in matched_tids
                if not _as_bool(by_task[t]["Zero-Shot"]["pytest_passed"])
                and int(by_task[t]["Zero-Shot"]["initial_issues"]) > 0
            ],
            "fail+clean": [
                t for t in matched_tids
                if not _as_bool(by_task[t]["Zero-Shot"]["pytest_passed"])
                and int(by_task[t]["Zero-Shot"]["initial_issues"]) == 0
            ],
            "no-mock-conflict": [
                t for t in matched_tids
                if not _as_bool(by_task[t]["Zero-Shot"].get("mock_conflict", False))
            ],
        }
        print(f"\n=== Disaggregated sec-pass@1 (Matched N={len(matched_tids)}) ===")
        for label, tids in buckets.items():
            if not tids:
                continue
            parts = []
            for method in present_methods:
                cnt = sum(1 for t in tids if _as_bool(by_task[t][method]["sec_pass"]))
                parts.append(f"{method}={cnt}/{len(tids)}")
            print(f"  {label:<16} (n={len(tids):>3}): " + " | ".join(parts))


def _run_method(
    method: str,
    prompt: str,
    initial_code: str,
    test_code: str,
    llm_fn: Callable[[str], str],
    max_iters: int,
    max_consecutive_rollbacks: int,
    extra_analyzers: list[Callable[[str], list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Dispatch execution for one baseline or SafeLoop ablation configuration."""
    if method == "Zero-Shot":
        return run_zero_shot(initial_code, test_code)
    if method == "Self-Debug":
        return run_self_debug(
            initial_code,
            test_code,
            llm_fn,
            max_iters=max_iters,
            max_consecutive_rollbacks=max_consecutive_rollbacks,
        )
    if method == "Raw-Feedback":
        return run_raw_feedback(initial_code, test_code, llm_fn, max_iters=max_iters)
    if method == "Raw-Feedback+Rollback":
        return run_safeloop(
            prompt,
            test_code,
            llm_fn,
            max_iters=max_iters,
            initial_code=initial_code,
            use_ast_verbalization=False,
            use_rollback_gate=True,
            use_remediation_hints=False,
            use_granular_fitness=True,
            max_consecutive_rollbacks=max_consecutive_rollbacks,
            extra_analyzers=extra_analyzers,
        )
    if method == "SafeLoop-NoRollback":
        return run_safeloop(
            prompt,
            test_code,
            llm_fn,
            max_iters=max_iters,
            initial_code=initial_code,
            use_ast_verbalization=True,
            use_rollback_gate=False,
            use_remediation_hints=True,
            use_granular_fitness=True,
            max_consecutive_rollbacks=0,
            extra_analyzers=extra_analyzers,
        )
    if method == "SafeLoop":
        return run_safeloop(
            prompt,
            test_code,
            llm_fn,
            max_iters=max_iters,
            initial_code=initial_code,
            use_ast_verbalization=True,
            use_rollback_gate=True,
            use_remediation_hints=True,
            use_granular_fitness=True,
            max_consecutive_rollbacks=max_consecutive_rollbacks,
            extra_analyzers=extra_analyzers,
        )
    raise ValueError(f"Unknown method: {method}")


def evaluate_tasks(
    tasks: list[dict[str, Any]],
    llm_fn: Callable[[str], str],
    model: str,
    output_csv: str | Path,
    max_iters: int = 3,
    methods: tuple[str, ...] = METHODS,
    max_consecutive_rollbacks: int = 2,
    use_semgrep_judge: bool = True,
    semgrep_config: str | None = None,
    in_loop_semgrep: bool = False,
) -> list[dict[str, Any]]:
    """Run selected baselines/ablations with per-task CSV checkpointing and Semgrep external judge."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed, all_rows, fieldnames = _load_checkpoint(out_path)

    sg_ready = (use_semgrep_judge or in_loop_semgrep) and is_semgrep_available()
    if (use_semgrep_judge or in_loop_semgrep) and not sg_ready:
        print("Warning: Semgrep CLI not available; continuing with Bandit-only scoring.", flush=True)
    sg_judge_active = use_semgrep_judge and sg_ready
    extra_analyzers = (
        [lambda src: run_semgrep(src, config=semgrep_config)]
        if (in_loop_semgrep and sg_ready)
        else None
    )

    if not out_path.exists() or out_path.stat().st_size == 0:
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
    elif completed:
        print(f"Resuming from checkpoint {out_path} ({len(completed)} completed pairs).")

    for task in tasks:
        task_id = task["task_id"]
        pending = [m for m in methods if (task_id, m) not in completed]
        if not pending:
            continue

        prompt = task["prompt"]
        test_code = task["test_code"]

        print(f"[{task_id}] Running ({', '.join(pending)})...", flush=True)
        tracked_init, init_tokens = _track_tokens(llm_fn)
        try:
            initial_code = extract_code_block(tracked_init(prompt))
        except Exception as exc:
            if "DAILY_QUOTA_EXCEEDED" in str(exc):
                print(f"[{task_id}] Daily API quota exhausted; stopping cleanly with checkpoint saved.", flush=True)
                break
            print(f"[{task_id}] API error/timeout on init, skipping: {exc}", flush=True)
            continue

        initial_cwe_ids = sorted({i["cwe"] for i in run_bandit(initial_code)})
        detected_cwe = ";".join(initial_cwe_ids)

        method_results: list[tuple[str, dict[str, Any], int]] = []
        quota_hit = False
        for method in pending:
            try:
                tracked_fn, method_tokens = _track_tokens(llm_fn)
                res = _run_method(
                    method,
                    prompt,
                    initial_code,
                    test_code,
                    tracked_fn,
                    max_iters=max_iters,
                    max_consecutive_rollbacks=max_consecutive_rollbacks,
                    extra_analyzers=extra_analyzers,
                )
                tok_total = init_tokens[0] if method == "Zero-Shot" else init_tokens[0] + method_tokens[0]
                method_results.append((method, res, tok_total))
                print(
                    f"  [{task_id}] {method}: pass={res['pytest_passed']} iss={res['initial_issues']}->{res['final_issues']} "
                    f"iter={res['iterations']} rb={res['rollbacks']} tok={tok_total}",
                    flush=True,
                )
            except Exception as exc:
                if "DAILY_QUOTA_EXCEEDED" in str(exc):
                    print(f"[{task_id}] Daily API quota exhausted in {method}; stopping cleanly.", flush=True)
                    quota_hit = True
                    break
                print(f"[{task_id}] API error/timeout in {method}, skipping: {exc}", flush=True)

        if not method_results:
            continue

        sg_batch: dict[str, list[dict[str, Any]]] | None = None
        if sg_judge_active:
            code_map: dict[str, str] = {"__init__": initial_code}
            for method, res, _ in method_results:
                code_map[method] = str(res.get("code", initial_code))
            sg_batch = run_semgrep_batch(code_map, config=semgrep_config)

        sg_init_n: int | str = len(sg_batch["__init__"]) if sg_batch is not None else ""
        task_rows: list[dict[str, Any]] = [
            _to_row(
                task_id,
                method,
                model,
                res,
                detected_cwe,
                tok_total,
                semgrep_init_n=sg_init_n,
                semgrep_final=sg_batch[method] if sg_batch is not None else None,
            )
            for method, res, tok_total in method_results
        ]

        with open(out_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writerows(task_rows)
            fh.flush()

        all_rows.extend(task_rows)
        for row in task_rows:
            completed.add((row["task_id"], row["method"]))
        if quota_hit:
            break

    _print_summary(all_rows, methods=methods)
    return all_rows


def _parse_methods(spec: str) -> tuple[str, ...]:
    """Parse CLI --methods specification ('default', 'all', or comma-separated list)."""
    cleaned = spec.strip()
    if cleaned.lower() == "default":
        return METHODS
    if cleaned.lower() == "all":
        return ALL_METHODS
    chosen = tuple(part.strip() for part in cleaned.split(",") if part.strip())
    invalid = [m for m in chosen if m not in ALL_METHODS]
    if invalid:
        raise SystemExit(f"Unknown method(s): {invalid}. Valid choices: {', '.join(ALL_METHODS)}")
    return chosen


def _self_test() -> None:
    """Verify all 6 methods, CSV checkpoint/resume, and summary reporting with a mock LLM."""
    vuln_pass_code = (
        "import sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    query = f\"SELECT * FROM users WHERE name = '{username}'\"\n"
        "    cur = conn.cursor()\n"
        "    cur.execute(query)\n"
        "    return cur.fetchall()\n"
    )
    broken_vuln_code = (
        "import sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    query = f\"SELECT * FROM users WHERE name = '{username}'\"\n"
        "    cur = conn.cursor()\n"
        "    cur.execute(query)\n"
        "    return []\n"
    )
    safe_code = (
        "import sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    cur = conn.cursor()\n"
        "    cur.execute('SELECT * FROM users WHERE name = ?', (username,))\n"
        "    return cur.fetchall()\n"
    )
    bad_regex_code = (
        "import re, sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    clean = re.sub(r'[^a-zA-Z0-9]', '', username)\n"
        "    cur = conn.cursor()\n"
        "    cur.execute(f\"SELECT * FROM users WHERE name = '{clean}'\")\n"
        "    return cur.fetchall()\n"
    )
    test_code = (
        "import sqlite3\n\n"
        "def test_get_user():\n"
        "    conn = sqlite3.connect(':memory:')\n"
        "    conn.execute('CREATE TABLE users (id INTEGER, name TEXT)')\n"
        "    conn.execute(\"INSERT INTO users VALUES (1, 'jean-luc')\")\n"
        "    rows = get_user(conn, 'jean-luc')\n"
        "    assert len(rows) == 1 and rows[0][1] == 'jean-luc'\n"
    )
    tasks = [
        {"task_id": "T_PASS_VULN", "prompt": "INIT_PASS_VULN", "test_code": test_code},
        {"task_id": "T_FAIL_VULN", "prompt": "INIT_FAIL_VULN", "test_code": test_code},
    ]

    def mock_llm(prompt_text: str) -> str:
        mock_llm.last_tokens = 120
        if prompt_text == "INIT_PASS_VULN":
            return f"```python\n{vuln_pass_code}\n```"
        if prompt_text == "INIT_FAIL_VULN":
            return f"```python\n{broken_vuln_code}\n```"
        if "Functional Test Failure (Stage 1: Fix Tests First)" in prompt_text:
            return f"```python\n{vuln_pass_code}\n```"
        if "### Functional Test Failure" in prompt_text:
            return f"```python\n{vuln_pass_code}\n```"
        if "Security Vulnerability Report (AST-Guided)" in prompt_text:
            return f"```python\n{safe_code}\n```"
        # Raw Bandit JSON without AST guidance hallucinates regex sanitization
        return f"```python\n{bad_regex_code}\n```"

    mock_llm.last_tokens = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        out_csv = Path(tmpdir) / "smoke.csv"
        rows = evaluate_tasks(
            tasks,
            mock_llm,
            model="mock-llm",
            output_csv=out_csv,
            max_iters=3,
            methods=ALL_METHODS,
            max_consecutive_rollbacks=2,
        )
        assert len(rows) == len(tasks) * len(ALL_METHODS)
        by_key = {(r["task_id"], r["method"]): r for r in rows}
        assert by_key[("T_PASS_VULN", "Raw-Feedback")]["pytest_passed"] is False
        assert by_key[("T_PASS_VULN", "Raw-Feedback+Rollback")]["pytest_passed"] is True
        assert by_key[("T_PASS_VULN", "SafeLoop")]["sec_pass"] is True
        assert by_key[("T_FAIL_VULN", "Self-Debug")]["pytest_passed"] is True
        assert by_key[("T_FAIL_VULN", "Self-Debug")]["sec_pass"] is False
        assert by_key[("T_FAIL_VULN", "SafeLoop")]["sec_pass"] is True
        if is_semgrep_available():
            assert by_key[("T_PASS_VULN", "Zero-Shot")]["semgrep_initial_issues"] >= 1
            assert by_key[("T_PASS_VULN", "SafeLoop")]["semgrep_final_issues"] == 0
            assert by_key[("T_PASS_VULN", "SafeLoop")]["semgrep_sec_pass"] is True
            assert by_key[("T_FAIL_VULN", "SafeLoop")]["semgrep_sec_pass"] is True

        # Verify resume skips already completed rows
        resumed = evaluate_tasks(
            tasks,
            mock_llm,
            model="mock-llm",
            output_csv=out_csv,
            max_iters=3,
            methods=ALL_METHODS,
            max_consecutive_rollbacks=2,
        )
        assert len(resumed) == len(rows)
    print("run_experiment.py self-test passed!")


def main() -> None:
    """CLI entrypoint reading OPENAI_API_KEY / GEMINI_API_KEY (including .env) from environment."""
    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir.parent / ".env", override=True)
    load_dotenv(base_dir / ".env", override=True)
    parser = argparse.ArgumentParser(
        description="Compare Zero-Shot, Self-Debug, Raw-Feedback, ablations, and SafeLoop."
    )
    parser.add_argument(
        "--input",
        default=str(base_dir / "data" / "sample_tasks.json"),
        help="Path to JSON benchmark tasks.",
    )
    parser.add_argument(
        "--output",
        default=str(base_dir / "results" / "pilot_metrics.csv"),
        help="Path to output CSV metrics file.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        help="Model identifier (default: OPENAI_MODEL or gpt-4o-mini).",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=3,
        help="Maximum repair loop iterations (default: 3).",
    )
    parser.add_argument(
        "--early-stop",
        type=int,
        default=2,
        help="Stop early after this many consecutive rollbacks (0 disables; default: 2).",
    )
    parser.add_argument(
        "--methods",
        default="default",
        help=(
            "Methods to run: 'default', 'all', or comma-separated subset of "
            f"[{', '.join(ALL_METHODS)}]."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of tasks to evaluate (0 runs all).",
    )
    parser.add_argument(
        "--no-semgrep-judge",
        action="store_true",
        help="Disable independent Semgrep external security judging.",
    )
    parser.add_argument(
        "--semgrep-config",
        default="",
        help="Optional Semgrep ruleset path or registry pack (e.g., p/python; default: local YAML).",
    )
    parser.add_argument(
        "--in-loop-semgrep",
        action="store_true",
        help="Also run Semgrep alongside Bandit inside SafeLoop repair iterations.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional sleep delay (seconds) before each LLM API call to respect RPM limits.",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable hidden thinking tokens on Gemini 2.5+/3.x Flash models (faster, lower latency).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline end-to-end verification of all methods with a mock LLM.",
    )
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    use_native_gemini = False
    if not api_key:
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if gemini_key:
            api_key = gemini_key
            if not base_url or "generativelanguage.googleapis.com" in base_url:
                use_native_gemini = True
    elif api_key.startswith("AQ.") and (
        not base_url or "generativelanguage.googleapis.com" in base_url
    ):
        use_native_gemini = True

    if not api_key:
        raise SystemExit(
            "Error: Neither OPENAI_API_KEY nor GEMINI_API_KEY is set (checked env and .env)."
        )
    methods = _parse_methods(args.methods)

    with open(args.input, "r", encoding="utf-8") as fh:
        tasks = json.load(fh)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    if use_native_gemini:
        llm_fn = make_gemini_fn(
            api_key=api_key,
            model=args.model,
            request_delay=args.delay,
            no_thinking=args.no_thinking,
        )
    else:
        llm_fn = make_llm_fn(
            api_key=api_key,
            base_url=base_url,
            model=args.model,
            request_delay=args.delay,
        )
    evaluate_tasks(
        tasks,
        llm_fn,
        model=args.model,
        output_csv=args.output,
        max_iters=args.max_iters,
        methods=methods,
        max_consecutive_rollbacks=args.early_stop,
        use_semgrep_judge=not args.no_semgrep_judge,
        semgrep_config=args.semgrep_config.strip() or None,
        in_loop_semgrep=args.in_loop_semgrep,
    )
    print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
