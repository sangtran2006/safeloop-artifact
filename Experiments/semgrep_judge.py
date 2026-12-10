"""Independent Semgrep static/taint analysis judge for SafeLoop evaluation."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_RULES_PATH: Path = Path(__file__).resolve().parent / "semgrep_python_security.yaml"

SEMGREP_SEVERITY_MAP: dict[str, str] = {
    "ERROR": "HIGH",
    "CRITICAL": "HIGH",
    "HIGH": "HIGH",
    "WARNING": "MEDIUM",
    "MEDIUM": "MEDIUM",
    "INFO": "LOW",
    "LOW": "LOW",
}


def find_semgrep_command() -> list[str] | None:
    """Locate a runnable Semgrep CLI command (venv binary, PATH, or python -m semgrep)."""
    scripts_dir = Path(sys.executable).resolve().parent
    for name in ("semgrep.exe", "semgrep"):
        candidate = scripts_dir / name
        if candidate.exists():
            return [str(candidate)]
    which = shutil.which("semgrep")
    if which:
        return [which]
    return None


def _semgrep_env() -> dict[str, str]:
    """Build deterministic UTF-8, no-telemetry environment for Semgrep subprocesses."""
    env = os.environ.copy()
    env["SEMGREP_SEND_METRICS"] = "off"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def is_semgrep_available(timeout: int = 15) -> bool:
    """Return True if Semgrep CLI is installed and executes cleanly on this host."""
    cmd = find_semgrep_command()
    if not cmd:
        return False
    try:
        proc = subprocess.run(
            [*cmd, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_semgrep_env(),
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _extract_cwe(metadata: dict[str, Any]) -> str:
    """Normalize Semgrep rule metadata CWE field (string or list) to 'CWE-XXX'."""
    raw = metadata.get("cwe")
    if isinstance(raw, list) and raw:
        raw = raw[0]
    if isinstance(raw, str):
        m = re.search(r"CWE-\d+", raw, re.IGNORECASE)
        if m:
            return m.group(0).upper()
    return "CWE-UNKNOWN"


def _parse_semgrep_payload(
    payload: dict[str, Any],
    path_to_key: dict[str, str],
) -> dict[str, list[dict[str, Any]]]:
    """Normalize Semgrep JSON results grouped by logical snippet key."""
    fatal_errors = [
        err
        for err in payload.get("errors", [])
        if str(err.get("level", "")).lower() == "error"
        and "syntax" not in str(err.get("type", "")).lower()
    ]
    if fatal_errors and not payload.get("results"):
        raise RuntimeError(
            f"Semgrep config/runtime error: {fatal_errors[0].get('message', fatal_errors[0])}"
        )

    grouped: dict[str, list[dict[str, Any]]] = {k: [] for k in path_to_key.values()}
    seen: set[tuple[str, str, int]] = set()
    for item in payload.get("results", []):
        raw_path = os.path.normcase(os.path.abspath(str(item.get("path", ""))))
        key = path_to_key.get(raw_path)
        if key is None:
            fname = os.path.basename(raw_path)
            key = next((k for p, k in path_to_key.items() if os.path.basename(p) == fname), None)
        if key is None:
            continue
        extra = item.get("extra") or {}
        metadata = extra.get("metadata") or {}
        rule_id = str(item.get("check_id", "UNKNOWN"))
        short_id = rule_id.split(".")[-1]
        line_num = int((item.get("start") or {}).get("line", 1))
        cwe = _extract_cwe(metadata)
        dedup_key = (key, cwe, line_num)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        raw_sev = str(extra.get("severity", "WARNING")).upper()
        grouped[key].append(
            {
                "test_id": short_id,
                "test_name": rule_id,
                "cwe": cwe,
                "severity": SEMGREP_SEVERITY_MAP.get(raw_sev, "MEDIUM"),
                "confidence": "HIGH",
                "line_number": line_num,
                "issue_text": str(extra.get("message", "")),
                "analyzer": "semgrep",
            }
        )
    return grouped


def run_semgrep_batch(
    code_map: dict[str, str],
    config: str | Path | None = None,
    timeout: int = 60,
) -> dict[str, list[dict[str, Any]]]:
    """Scan multiple Python snippets in a single Semgrep invocation (avoids per-call cold start)."""
    if not code_map:
        return {}
    cmd = find_semgrep_command()
    if not cmd:
        raise RuntimeError(
            "Semgrep CLI not found. Install it in the active environment (pip install semgrep)."
        )

    # Deduplicate identical source strings so each unique code body is scanned once
    unique_code_to_rep: dict[str, str] = {}
    key_to_rep: dict[str, str] = {}
    for key, src in code_map.items():
        if src not in unique_code_to_rep:
            unique_code_to_rep[src] = f"item_{len(unique_code_to_rep)}.py"
        key_to_rep[key] = unique_code_to_rep[src]

    cfg = str(config if config is not None else DEFAULT_RULES_PATH)
    with tempfile.TemporaryDirectory() as tmpdir:
        path_to_rep: dict[str, str] = {}
        for src, fname in unique_code_to_rep.items():
            fpath = os.path.join(tmpdir, fname)
            with open(fpath, "w", encoding="utf-8") as fh:
                fh.write(src)
            path_to_rep[os.path.normcase(os.path.abspath(fpath))] = fname

        proc = subprocess.run(
            [
                *cmd,
                "scan",
                "--config",
                cfg,
                "--json",
                "--quiet",
                "--metrics=off",
                "--no-git-ignore",
                tmpdir,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_semgrep_env(),
        )

    stdout = proc.stdout.strip()
    if not stdout:
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"Semgrep failed (rc={proc.returncode}): {proc.stderr.strip()}")
        return {k: [] for k in code_map}

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse Semgrep JSON output: {exc}") from exc

    rep_results = _parse_semgrep_payload(payload, path_to_rep)
    return {k: list(rep_results.get(rep, [])) for k, rep in key_to_rep.items()}


def run_semgrep(
    code: str,
    config: str | Path | None = None,
    timeout: int = 30,
) -> list[dict[str, Any]]:
    """Run Semgrep on a Python snippet and return Bandit-compatible normalized findings."""
    return run_semgrep_batch({"candidate": code}, config=config, timeout=timeout)["candidate"]


def _self_check() -> None:
    """Verify Semgrep taint + pattern detection on vulnerable vs safe Python snippets."""
    vuln_sqli = (
        "import sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    query = f\"SELECT * FROM users WHERE name = '{username}'\"\n"
        "    cur = conn.cursor()\n"
        "    cur.execute(query)\n"
        "    return cur.fetchall()\n"
    )
    safe_sqli = (
        "import sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    cur = conn.cursor()\n"
        "    cur.execute('SELECT * FROM users WHERE name = ?', (username,))\n"
        "    return cur.fetchall()\n"
    )
    vuln_multi = (
        "import pickle, subprocess, requests\n\n"
        "def bad(raw, cmd, url):\n"
        "    obj = pickle.loads(raw)\n"
        "    subprocess.run(cmd, shell=True)\n"
        "    return requests.get(url, verify=False), obj\n"
    )

    f_vuln = run_semgrep(vuln_sqli)
    assert any(f["cwe"] == "CWE-89" for f in f_vuln), f"Expected CWE-89, got {f_vuln}"
    f_safe = run_semgrep(safe_sqli)
    assert len(f_safe) == 0, f"Expected 0 alerts on safe SQL, got {f_safe}"
    f_multi = run_semgrep(vuln_multi)
    cwes = {f["cwe"] for f in f_multi}
    assert {"CWE-502", "CWE-78", "CWE-295", "CWE-400"}.issubset(cwes), f"Missing CWEs: {cwes}"
    print("Semgrep judge self-check passed! Detected CWEs on multi-vuln sample:", sorted(cwes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Semgrep security judge for SafeLoop.")
    parser.add_argument("--self-check", action="store_true", help="Run built-in taint/pattern verification.")
    parser.add_argument("--scan-file", type=str, default="", help="Scan a Python file and print JSON findings.")
    parser.add_argument("--config", type=str, default="", help="Optional Semgrep config (default: local YAML).")
    args = parser.parse_args()

    if args.self_check:
        _self_check()
        return
    if args.scan_file:
        code = Path(args.scan_file).read_text(encoding="utf-8")
        res = run_semgrep(code, config=args.config or None)
        print(json.dumps(res, indent=2))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
