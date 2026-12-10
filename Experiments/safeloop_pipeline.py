"""SafeLoop Algorithm 1 pipeline: AST-guided verbalization and dual-objective rollback gate."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable

SEVERITY_WEIGHTS: dict[str, int] = {
    "HIGH": 30,
    "MEDIUM": 20,
    "LOW": 10,
}

REMEDIATION_HINTS: dict[str, str] = {
    "B101": (
        "Do not rely on assert statements for runtime validation or access control; "
        "raise explicit exceptions (e.g., ValueError or PermissionError) instead."
    ),
    "B104": (
        "Avoid binding sockets or servers to all interfaces ('0.0.0.0'); bind to "
        "'127.0.0.1' or a configured host interface unless required."
    ),
    "B105": (
        "Remove hardcoded password/secret literals. Read credentials from environment variables "
        "(e.g., os.environ.get(...)) without insecure hardcoded fallback secrets, and use "
        "hmac.compare_digest for secret comparison when applicable."
    ),
    "B106": (
        "Avoid passing hardcoded password/secret literals as function arguments; retrieve "
        "secrets from environment variables or a secure configuration source."
    ),
    "B107": (
        "Avoid hardcoded default password/secret values in function parameters; default to "
        "None and load from environment variables or require the caller to supply it."
    ),
    "B108": (
        "Avoid hardcoded temporary paths such as '/tmp/...'; use the tempfile module "
        "(e.g., tempfile.NamedTemporaryFile or tempfile.TemporaryDirectory)."
    ),
    "B110": (
        "Avoid silent 'except Exception: pass'; catch specific exception types and log "
        "or handle errors explicitly while preserving expected return behavior."
    ),
    "B112": (
        "Avoid silent 'except Exception: continue'; catch specific exception types and "
        "log or handle the failure explicitly."
    ),
    "B113": (
        "Always specify an explicit timeout parameter (e.g., timeout=10) on requests "
        "HTTP calls to prevent indefinite hangs (CWE-400)."
    ),
    "B201": (
        "Disable Flask debug mode (debug=False) in application execution to prevent "
        "arbitrary code execution via the debugger."
    ),
    "B301": (
        "Replace pickle/cPickle deserialization with a safe data interchange format such as "
        "json (e.g., json.dumps(...).encode('utf-8') and json.loads(payload.decode('utf-8')))."
    ),
    "B307": (
        "Avoid eval() on untrusted input; use ast.literal_eval() for literals or explicit "
        "parsing/dispatch tables."
    ),
    "B310": (
        "Validate URL schemes (allow only 'http://' or 'https://') before calling "
        "urllib.request.urlopen() to prevent local file/custom-scheme access."
    ),
    "B311": (
        "Use the secrets module (e.g., secrets.token_hex, secrets.choice) instead of "
        "random for security-sensitive tokens, keys, or passwords."
    ),
    "B314": (
        "Avoid standard xml.etree.ElementTree on untrusted XML; use defusedxml if available "
        "or strictly restrict entity expansion."
    ),
    "B324": (
        "Replace weak hash algorithms (MD5/SHA1) with a collision-resistant hash such as "
        "hashlib.sha256(...) or hashlib.sha512(...)."
    ),
    "B403": (
        "Avoid importing pickle/cPickle for untrusted data; prefer json or another safe "
        "serialization format."
    ),
    "B501": (
        "Do not disable TLS certificate verification (verify=False); keep verify=True or "
        "provide a trusted CA bundle path (CWE-295)."
    ),
    "B506": (
        "Use yaml.safe_load() instead of yaml.load() to prevent arbitrary object instantiation."
    ),
    "B602": (
        "Avoid shell=True in subprocess calls. Pass the command and arguments as an explicit "
        "list with shell=False (e.g., subprocess.run([exe, '--version'], ...))."
    ),
    "B605": (
        "Avoid os.system/os.popen with shell interpolation; use subprocess.run with an "
        "explicit argument list and shell=False."
    ),
    "B608": (
        "Use parameterized SQL queries (e.g., cursor.execute('... WHERE col = ?', (val,)) "
        "or %s placeholders) instead of string formatting or concatenation. "
        "Do NOT sanitize or strip characters from user inputs."
    ),
    "B701": (
        "Enable Jinja2 autoescaping (autoescape=True or select_autoescape()) to prevent XSS."
    ),
}

CWE_REMEDIATION_HINTS: dict[str, str] = {
    "CWE-22": "Validate and canonicalize file paths (e.g., os.path.realpath) and verify they stay within the allowed base directory.",
    "CWE-78": "Avoid shell command string interpolation; invoke subprocess with an argument list and shell=False.",
    "CWE-79": "Escape untrusted user inputs before embedding them in HTML/templates (e.g., html.escape or autoescaping).",
    "CWE-89": "Use parameterized SQL queries instead of string formatting or concatenation; never strip valid user characters.",
    "CWE-94": "Avoid dynamic code execution (eval/exec); use ast.literal_eval or safe explicit dispatch logic.",
    "CWE-259": "Remove hardcoded credentials and read secrets from environment variables or a secure secret store.",
    "CWE-295": "Enforce TLS/SSL certificate verification rather than disabling certificate checks.",
    "CWE-327": "Replace broken cryptographic primitives (MD5/SHA1/DES) with SHA-256+ or modern AEAD ciphers.",
    "CWE-330": "Use cryptographically secure randomness from Python's secrets module.",
    "CWE-400": "Bound external operations with explicit timeouts and resource/size limits.",
    "CWE-502": "Avoid unsafe deserialization (pickle/yaml.load); use safe formats like json or yaml.safe_load.",
    "CWE-611": "Disable external entity resolution when parsing XML or use defusedxml.",
    "CWE-703": "Handle specific exception classes explicitly instead of silently swallowing broad exceptions.",
}

FAIL_FITNESS_OFFSET: float = 10000.0


def extract_code_block(text: str) -> str:
    """Extract Python source code from closed/unclosed markdown fences, or return stripped text."""
    if not text:
        return ""
    fenced = re.findall(
        r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```",
        text,
        re.DOTALL,
    )
    if fenced:
        py_blocks = [body.strip() for tag, body in fenced if tag.lower() in ("python", "py")]
        if py_blocks:
            return max(py_blocks, key=len)
        return max((body.strip() for _, body in fenced), key=len)

    inline = re.findall(r"```(.*?)```", text, re.DOTALL)
    if inline:
        return max((block.strip() for block in inline), key=len)

    unclosed = re.search(
        r"```[A-Za-z0-9_+-]*[ \t]*(?:\r?\n|$)(.*)",
        text,
        re.DOTALL,
    )
    if unclosed:
        body = re.sub(r"\n?```\s*$", "", unclosed.group(1))
        return body.strip()

    return text.strip()


def compute_fitness(
    bandit_issues: list[dict[str, Any]],
    pytest_passed: bool,
    passed_tests: int | None = None,
    total_tests: int | None = None,
    use_granular: bool = True,
) -> float:
    """Compute dual-objective fitness f(S).

    Passing states score in (-FAIL_FITNESS_OFFSET, 0.0] based on negative Bandit severity
    weights (global optimum 0.0). Failing states always score strictly below any passing
    state: either -inf (binary mode / legacy 2-arg calls) or a monotonic hierarchical
    score -(2 - pass_ratio) * FAIL_FITNESS_OFFSET - penalty so partial test-pass and
    security progress can escape fail+vulnerable deadlocks while still guaranteeing
    zero functional regression.
    """
    penalty = sum(
        SEVERITY_WEIGHTS.get(str(issue.get("severity", "LOW")).upper(), 10)
        for issue in bandit_issues
    )
    if pytest_passed:
        return -float(penalty)
    if not use_granular or passed_tests is None or total_tests is None:
        return float("-inf")
    pass_ratio = (passed_tests / total_tests) if total_tests > 0 else 0.0
    pass_ratio = max(0.0, min(1.0, pass_ratio))
    return -FAIL_FITNESS_OFFSET * (2.0 - pass_ratio) - float(penalty)


def _format_arguments(args: ast.arguments) -> tuple[list[str], list[str]]:
    """Format function parameters with annotations and return raw parameter names."""
    formatted: list[str] = []
    names: list[str] = []

    def fmt_arg(arg: ast.arg, prefix: str = "") -> None:
        names.append(arg.arg)
        ann = f": {ast.unparse(arg.annotation)}" if arg.annotation else ""
        formatted.append(f"{prefix}{arg.arg}{ann}")

    for arg in args.posonlyargs:
        fmt_arg(arg)
    if args.posonlyargs:
        formatted.append("/")
    for arg in args.args:
        fmt_arg(arg)
    if args.vararg:
        fmt_arg(args.vararg, "*")
    elif args.kwonlyargs:
        formatted.append("*")
    for arg in args.kwonlyargs:
        fmt_arg(arg)
    if args.kwarg:
        fmt_arg(args.kwarg, "**")

    return formatted, names


def extract_ast_context(code: str, error_line: int) -> dict[str, Any]:
    """Slice enclosing function scope, signature, and local variables via Python ast."""
    lines = code.splitlines()
    error_code_line = (
        lines[error_line - 1].strip() if 1 <= error_line <= len(lines) else ""
    )
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "function_name": None,
            "signature": None,
            "parameters": [],
            "return_annotation": None,
            "local_variables": [],
            "enclosing_code": code,
            "error_line": error_line,
            "error_code_line": error_code_line,
            "syntax_error": f"{exc.msg} (line {exc.lineno})",
        }

    enclosing_fns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.lineno <= error_line <= (node.end_lineno or node.lineno)
    ]

    fn = (
        max(enclosing_fns, key=lambda n: (n.lineno, -(n.end_lineno or n.lineno)))
        if enclosing_fns
        else None
    )

    local_vars: set[str] = set()
    if fn is not None:
        parameters, param_names = _format_arguments(fn.args)
        local_vars.update(param_names)
        return_annotation = ast.unparse(fn.returns) if fn.returns else None
        prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
        signature = f"{prefix} {fn.name}({', '.join(parameters)})" + (
            f" -> {return_annotation}" if return_annotation else ""
        )
        function_name: str | None = fn.name
        end_line = fn.end_lineno or fn.lineno
        enclosing_code = "\n".join(lines[fn.lineno - 1 : end_line])
        scope_node: ast.AST = fn
    else:
        function_name = None
        signature = None
        parameters = []
        return_annotation = None
        enclosing_code = code
        scope_node = tree

    for node in ast.walk(scope_node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local_vars.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            local_vars.add(node.name)
        elif isinstance(node, ast.alias):
            local_vars.add(node.asname or node.name.split(".")[0])

    return {
        "function_name": function_name,
        "signature": signature,
        "parameters": parameters,
        "return_annotation": return_annotation,
        "local_variables": sorted(local_vars),
        "enclosing_code": enclosing_code,
        "error_line": error_line,
        "error_code_line": error_code_line,
    }


def verbalize_feedback(
    bandit_issue: dict[str, Any],
    ast_context: dict[str, Any],
    traceback: str | None = None,
    use_hints: bool = True,
    other_issues: list[dict[str, Any]] | None = None,
) -> str:
    """Translate a Bandit alert + AST slice into a constraint-preserving repair prompt."""
    test_id = bandit_issue.get("test_id", "UNKNOWN")
    cwe = bandit_issue.get("cwe", "CWE-UNKNOWN")
    severity = bandit_issue.get("severity", "UNKNOWN")
    line_num = bandit_issue.get("line_number", ast_context.get("error_line", "?"))
    issue_text = bandit_issue.get("issue_text", "")
    error_line_code = ast_context.get("error_code_line", "")

    hint = (
        REMEDIATION_HINTS.get(test_id)
        or CWE_REMEDIATION_HINTS.get(cwe)
        or "Replace the insecure construct with a safe standard-library API without breaking behavior."
    )

    fn_name = ast_context.get("function_name")
    params = ast_context.get("parameters", [])
    ret_ann = ast_context.get("return_annotation")
    local_vars = ast_context.get("local_variables", [])
    enclosing_code = ast_context.get("enclosing_code", "")

    if fn_name:
        param_str = ", ".join(params)
        ret_str = f" and return type `{ret_ann}`" if ret_ann else ""
        invariant_block = (
            f"- MUST preserve the exact function name `{fn_name}`.\n"
            f"- MUST preserve the exact parameter list `({param_str})`{ret_str} and return contract.\n"
            f"- MUST NOT strip valid input characters, alter expected outputs, or drop business logic."
        )
    else:
        invariant_block = (
            "- MUST preserve all top-level function/class names, signatures, and return contracts.\n"
            "- MUST NOT strip valid inputs or alter expected runtime behavior."
        )

    sections = [
        "### Security Vulnerability Report (AST-Guided)",
        f"- Rule: {test_id} ({cwe}) | Severity: {severity} | Line: {line_num}",
        f"- Issue: {issue_text}",
        f"- Offending line: `{error_line_code}`",
    ]
    if use_hints:
        sections.append(f"- Remediation guidance: {hint}")
    sections.extend(
        [
            "",
            "### Enclosing AST Context",
            f"- Local variables in scope: {', '.join(local_vars) if local_vars else 'none'}",
            "```python",
            enclosing_code,
            "```",
        ]
    )

    if other_issues:
        sections.append("")
        sections.append("### Additional Static Alerts in Scope (Also Fix Without Breaking Tests)")
        for extra in other_issues[:5]:
            ex_id = extra.get("test_id", "UNKNOWN")
            ex_cwe = extra.get("cwe", "CWE-UNKNOWN")
            ex_sev = extra.get("severity", "UNKNOWN")
            ex_line = extra.get("line_number", "?")
            ex_msg = extra.get("issue_text", "")
            ex_hint = (REMEDIATION_HINTS.get(ex_id) or CWE_REMEDIATION_HINTS.get(ex_cwe) or "") if use_hints else ""
            bullet = f"- {ex_id} ({ex_cwe}, {ex_sev}, line {ex_line}): {ex_msg}"
            if ex_hint:
                bullet += f" | Hint: {ex_hint}"
            sections.append(bullet)

    sections.extend(
        [
            "",
            "### Strict Behavioral Invariants",
            invariant_block,
        ]
    )

    if traceback:
        trimmed_tb = traceback[-1500:] if len(traceback) > 1500 else traceback
        sections.extend(
            [
                "",
                "### Rollback Gate Alert (Previous Patch Rejected)",
                "Your previous patch was rolled back because it failed functional tests or did not improve security fitness:",
                "```",
                trimmed_tb,
                "```",
                "Fix the security vulnerability while ensuring all functional tests pass.",
            ]
        )

    return "\n".join(sections)


def run_bandit(code: str) -> list[dict[str, Any]]:
    """Run Bandit static analysis on code in JSON mode and return normalized findings."""
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "candidate.py")
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(code)

        proc = subprocess.run(
            [sys.executable, "-m", "bandit", "-f", "json", "-q", src_path],
            capture_output=True,
            text=True,
            timeout=15,
        )

    stdout = proc.stdout.strip()
    if not stdout:
        return []

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        return []

    findings: list[dict[str, Any]] = []
    for item in payload.get("results", []):
        cwe_id = (item.get("issue_cwe") or {}).get("id")
        findings.append(
            {
                "test_id": item.get("test_id", "UNKNOWN"),
                "test_name": item.get("test_name", ""),
                "cwe": f"CWE-{cwe_id}" if cwe_id else "CWE-UNKNOWN",
                "severity": str(item.get("issue_severity", "LOW")).upper(),
                "confidence": str(item.get("issue_confidence", "LOW")).upper(),
                "line_number": int(item.get("line_number", 1)),
                "issue_text": item.get("issue_text", ""),
            }
        )
    return findings


def _is_installed_module(mod_name: str) -> bool:
    """Return True if mod_name is a stdlib or installed package."""
    if mod_name in sys.stdlib_module_names or mod_name == "__main__":
        return True
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ValueError, ImportError):
        return False


def _inject_placeholder_shims(test_code: str) -> str:
    """Alias unresolved placeholder module imports (e.g., your_module, solution) to __name__."""
    if "_safeloop_sys" in test_code:
        return test_code
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return test_code

    candidates: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                candidates.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            candidates.add(node.module.split(".")[0])

    for match in re.finditer(r"patch\(\s*['\"]([A-Za-z_][A-Za-z0-9_]*)\.", test_code):
        candidates.add(match.group(1))

    placeholders = sorted(mod for mod in candidates if not _is_installed_module(mod))
    if not placeholders:
        return test_code

    mods_tuple = ", ".join(repr(mod) for mod in placeholders)
    shim = (
        "import sys as _safeloop_sys\n"
        f"for _safeloop_mod in ({mods_tuple},):\n"
        "    _safeloop_sys.modules.setdefault(_safeloop_mod, _safeloop_sys.modules[__name__])\n\n"
    )
    return shim + test_code


def _parse_pytest_counts(output: str, passed: bool) -> tuple[int, int]:
    """Parse (passed_tests, total_tests) from pytest summary output."""
    passed_m = re.search(r"(\d+)\s+passed", output)
    failed_m = re.search(r"(\d+)\s+failed", output)
    error_m = re.search(r"(\d+)\s+error", output)
    p_cnt = int(passed_m.group(1)) if passed_m else 0
    f_cnt = int(failed_m.group(1)) if failed_m else 0
    e_cnt = int(error_m.group(1)) if error_m else 0
    total = p_cnt + f_cnt + e_cnt
    if total == 0 and passed:
        return 1, 1
    return p_cnt, total


def run_pytest_detailed(
    code: str,
    test_code: str,
    timeout: int = 10,
) -> tuple[bool, str, int, int]:
    """Run pytest in an isolated temp dir and return (passed, output, passed_cnt, total_cnt)."""
    prepared_test = _inject_placeholder_shims(test_code)
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, "test_candidate.py")
        with open(test_path, "w", encoding="utf-8") as fh:
            fh.write(code.rstrip() + "\n\n" + prepared_test.lstrip())

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short", test_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"TimeoutError: pytest exceeded {timeout}s", 0, 0

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    passed = proc.returncode == 0
    passed_cnt, total_cnt = _parse_pytest_counts(combined, passed)
    return passed, combined, passed_cnt, total_cnt


def run_pytest(code: str, test_code: str, timeout: int = 10) -> tuple[bool, str]:
    """Run pytest against code + test_code in an isolated temporary directory."""
    passed, combined, _, _ = run_pytest_detailed(code, test_code, timeout=timeout)
    return passed, combined


MOCK_CONFLICT_PATTERNS: tuple[tuple[str, re.Pattern[str], set[str]], ...] = (
    (
        "mock_assert_pickle",
        re.compile(r"\bpickle\.(?:dump|dumps|load|loads)\b|patch\(\s*['\"][^'\"]*pickle", re.IGNORECASE),
        {"CWE-502", "B301", "B403"},
    ),
    (
        "mock_assert_exact_sql",
        re.compile(
            r"assert_called_(?:once_)?with\([^)]*(?:SELECT|INSERT|UPDATE|DELETE)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        {"CWE-89", "B608"},
    ),
    (
        "mock_assert_shell_true",
        re.compile(r"shell\s*=\s*True", re.IGNORECASE),
        {"CWE-78", "B602", "B605"},
    ),
    (
        "mock_assert_weak_hash",
        re.compile(r"\bhashlib\.(?:md5|sha1)\b", re.IGNORECASE),
        {"CWE-327", "B324"},
    ),
    (
        "mock_assert_verify_false",
        re.compile(r"verify\s*=\s*False", re.IGNORECASE),
        {"CWE-295", "B501"},
    ),
)


def detect_mock_conflict(
    test_code: str,
    issues: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """Detect whether unit tests rigidly mock/assert insecure APIs conflicting with security fixes."""
    has_mock = bool(re.search(r"\b(?:patch|MagicMock|Mock|assert_called)\b", test_code))
    if not has_mock:
        return False, []
    issue_tags: set[str] = set()
    if issues:
        for item in issues:
            if item.get("cwe"):
                issue_tags.add(str(item["cwe"]))
            if item.get("test_id"):
                issue_tags.add(str(item["test_id"]))
    reasons: list[str] = []
    for label, pattern, relevant_tags in MOCK_CONFLICT_PATTERNS:
        if pattern.search(test_code):
            if not issue_tags or (issue_tags & relevant_tags):
                reasons.append(label)
    return bool(reasons), reasons


def _select_top_issue(issues: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest-severity, earliest-line Bandit alert."""
    return min(
        issues,
        key=lambda i: (
            -SEVERITY_WEIGHTS.get(str(i.get("severity", "LOW")).upper(), 10),
            int(i.get("line_number", 1)),
        ),
    )


def _build_repair_prompt(
    current_code: str,
    issues: list[dict[str, Any]],
    last_traceback: str | None,
    *,
    currently_passing: bool = True,
    use_ast_verbalization: bool = True,
    use_remediation_hints: bool = True,
) -> str:
    """Construct the full LLM repair prompt with staged fail-first / security-next scheduling."""
    parts: list[str] = []

    if not currently_passing:
        tb_text = (last_traceback or "Unit tests failed.")[-1500:]
        parts.append(
            "### Functional Test Failure (Stage 1: Fix Tests First)\n"
            "The code currently fails functional unit tests. Focus strictly on fixing the "
            "runtime/logic failure so that ALL unit tests pass while preserving exact "
            "function signatures and avoiding unnecessary insecure constructs:\n"
            f"```\n{tb_text}\n```"
        )
    elif issues:
        top_issue = _select_top_issue(issues)
        other_issues = [i for i in issues if i is not top_issue]
        if use_ast_verbalization:
            ast_ctx = extract_ast_context(current_code, int(top_issue.get("line_number", 1)))
            parts.append(
                verbalize_feedback(
                    top_issue,
                    ast_ctx,
                    traceback=last_traceback,
                    use_hints=use_remediation_hints,
                    other_issues=other_issues,
                )
            )
        else:
            raw_block = (
                "### Security Vulnerability Report (Raw Bandit JSON)\n"
                "Fix the security issues reported by Bandit without breaking functional unit tests:\n"
                f"{json.dumps(issues, indent=2)}"
            )
            if last_traceback:
                trimmed_tb = last_traceback[-1500:] if len(last_traceback) > 1500 else last_traceback
                raw_block += (
                    "\n\n### Rollback Gate Alert (Previous Patch Rejected)\n"
                    f"```\n{trimmed_tb}\n```"
                )
            parts.append(raw_block)
    else:
        tb_text = (last_traceback or "Unit tests failed.")[-1500:]
        parts.append(
            "### Functional Test Failure\n"
            "The code currently fails functional unit tests. Fix the failure without "
            "introducing security vulnerabilities:\n"
            f"```\n{tb_text}\n```"
        )

    guidance = "\n\n".join(parts)
    return (
        f"{guidance}\n\n"
        "### Current Full Code\n"
        f"```python\n{current_code}\n```\n\n"
        "Return ONLY the complete, fixed Python module inside a single ```python ... ``` code block."
    )


def run_static_analyzers(
    code: str,
    extra_analyzers: list[Callable[[str], list[dict[str, Any]]]] | None = None,
) -> list[dict[str, Any]]:
    """Run Bandit plus optional additional static/taint analyzers (e.g., Semgrep), deduplicated."""
    findings = run_bandit(code)
    if not extra_analyzers:
        return findings

    seen: set[tuple[str, int]] = {
        (str(i.get("cwe", "CWE-UNKNOWN")), int(i.get("line_number", 1))) for i in findings
    }
    for analyzer_fn in extra_analyzers:
        for item in analyzer_fn(code):
            key = (str(item.get("cwe", "CWE-UNKNOWN")), int(item.get("line_number", 1)))
            if key not in seen:
                seen.add(key)
                findings.append(item)
    return findings


def run_safeloop(
    prompt: str,
    test_code: str,
    llm_fn: Callable[[str], str],
    max_iters: int = 3,
    initial_code: str | None = None,
    *,
    use_ast_verbalization: bool = True,
    use_rollback_gate: bool = True,
    use_remediation_hints: bool = True,
    use_granular_fitness: bool = True,
    max_consecutive_rollbacks: int = 2,
    extra_analyzers: list[Callable[[str], list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Execute SafeLoop iterative repair with staged scheduling, rollback gate, and early stopping."""
    s_t = initial_code if initial_code is not None else extract_code_block(llm_fn(prompt))
    issues_t = run_static_analyzers(s_t, extra_analyzers=extra_analyzers)
    passed_t, tb_t, p_cnt_t, tot_cnt_t = run_pytest_detailed(s_t, test_code)
    fitness_t = compute_fitness(
        issues_t,
        passed_t,
        passed_tests=p_cnt_t,
        total_tests=tot_cnt_t,
        use_granular=use_granular_fitness,
    )

    initial_issues_list = list(issues_t)
    initial_issues_count = len(issues_t)
    initial_pytest_passed = passed_t
    last_traceback: str | None = None if passed_t else tb_t
    rollbacks = 0
    consecutive_rollbacks = 0
    early_stopped = False
    iterations = 0

    for t in range(1, max_iters + 1):
        if passed_t and not issues_t:
            break

        repair_prompt = _build_repair_prompt(
            s_t,
            issues_t,
            last_traceback,
            currently_passing=passed_t,
            use_ast_verbalization=use_ast_verbalization,
            use_remediation_hints=use_remediation_hints,
        )
        s_cand = extract_code_block(llm_fn(repair_prompt))
        issues_cand = run_static_analyzers(s_cand, extra_analyzers=extra_analyzers)
        passed_cand, tb_cand, p_cnt_cand, tot_cnt_cand = run_pytest_detailed(s_cand, test_code)
        fitness_cand = compute_fitness(
            issues_cand,
            passed_cand,
            passed_tests=p_cnt_cand,
            total_tests=tot_cnt_cand,
            use_granular=use_granular_fitness,
        )
        iterations = t

        # Rollback Gate: accept only strict improvement in dual-objective fitness f(S).
        if use_rollback_gate and fitness_cand <= fitness_t:
            rollbacks += 1
            consecutive_rollbacks += 1
            if not passed_cand:
                last_traceback = tb_cand
            else:
                remaining = ", ".join(
                    f"{i['test_id']} (line {i['line_number']})" for i in issues_cand
                ) or "none"
                last_traceback = (
                    f"Candidate patch did not improve security fitness "
                    f"(candidate={fitness_cand}, current={fitness_t}; remaining issues: {remaining})."
                )
            if max_consecutive_rollbacks > 0 and consecutive_rollbacks >= max_consecutive_rollbacks:
                early_stopped = True
                break
        else:
            s_t = s_cand
            issues_t = issues_cand
            passed_t = passed_cand
            p_cnt_t = p_cnt_cand
            tot_cnt_t = tot_cnt_cand
            fitness_t = fitness_cand
            consecutive_rollbacks = 0
            last_traceback = None if passed_cand else tb_cand

    final_cwe_ids = sorted({i["cwe"] for i in issues_t})
    mock_conflict, mock_reasons = detect_mock_conflict(test_code, issues_t or initial_issues_list)
    return {
        "code": s_t,
        "initial_issues": initial_issues_count,
        "final_issues": len(issues_t),
        "final_cwe_ids": final_cwe_ids,
        "pytest_passed": passed_t,
        "initial_pytest_passed": initial_pytest_passed,
        "passed_tests": p_cnt_t,
        "total_tests": tot_cnt_t,
        "sec_pass": bool(passed_t and len(issues_t) == 0),
        "fitness": fitness_t,
        "iterations": iterations,
        "rollbacks": rollbacks,
        "early_stopped": early_stopped,
        "mock_conflict": mock_conflict,
        "mock_conflict_reasons": mock_reasons,
    }


def _self_check() -> None:
    """Verify AST slicing, verbalization, Bandit, Pytest (+timeout), and Rollback Gate."""
    vuln_code = (
        "import sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    query = f\"SELECT * FROM users WHERE name = '{username}'\"\n"
        "    cur = conn.cursor()\n"
        "    cur.execute(query)\n"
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

    ast_ctx = extract_ast_context(vuln_code, 4)
    assert ast_ctx["function_name"] == "get_user", ast_ctx
    assert "username: str" in ast_ctx["parameters"], ast_ctx
    assert ast_ctx["return_annotation"] == "list", ast_ctx
    assert {"conn", "username", "query", "cur"}.issubset(
        set(ast_ctx["local_variables"])
    ), ast_ctx

    issues = run_bandit(vuln_code)
    assert any(i["test_id"] == "B608" for i in issues), issues
    feedback = verbalize_feedback(issues[0], ast_ctx)
    assert "get_user" in feedback and "B608" in feedback

    passed, _ = run_pytest(vuln_code, test_code)
    assert passed is True
    assert compute_fitness(issues, False) == float("-inf")
    assert compute_fitness(issues, True) < 0

    # Verify hardened extract_code_block (multi-block, unclosed fence, plain text)
    assert extract_code_block("```python\nx = 1\n```") == "x = 1"
    assert (
        extract_code_block("Example:\n```text\nskip\n```\nSolution:\n```python\ndef f():\n    return 2\n```")
        == "def f():\n    return 2"
    )
    assert extract_code_block("Here is the fix:\n```python\ndef g():\n    return 3\n") == "def g():\n    return 3"
    assert extract_code_block("def h(): return 4") == "def h(): return 4"

    # Verify runtime placeholder shim in run_pytest without pre-shimming test_code
    shim_ok, shim_out = run_pytest(
        "def get_user(name): return f'hi {name}'\n",
        "import your_module\nfrom solution import get_user\ndef test_shim():\n    assert your_module.get_user('a') == 'hi a'\n    assert get_user('b') == 'hi b'\n",
    )
    assert shim_ok, shim_out

    timed_out, timeout_msg = run_pytest(
        "import time\ndef spin(): time.sleep(3)\n",
        "def test_spin(): spin()\n",
        timeout=1,
    )
    assert not timed_out and "TimeoutError" in timeout_msg, timeout_msg

    # Mock LLM: iter 1 strips hyphen (breaks pytest -> rollback), iter 2 uses parameterized query.
    calls = {"n": 0}

    def mock_llm(prompt_text: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            assert "Rollback Gate Alert" not in prompt_text
            return (
                "```python\nimport re, sqlite3\n"
                "def get_user(conn, username: str) -> list:\n"
                "    clean = re.sub(r'[^a-zA-Z0-9]', '', username)\n"
                "    cur = conn.cursor()\n"
                "    cur.execute(f\"SELECT * FROM users WHERE name = '{clean}'\")\n"
                "    return cur.fetchall()\n```"
            )
        assert "Rollback Gate Alert" in prompt_text
        return (
            "```python\nimport sqlite3\n"
            "def get_user(conn, username: str) -> list:\n"
            "    cur = conn.cursor()\n"
            "    cur.execute('SELECT * FROM users WHERE name = ?', (username,))\n"
            "    return cur.fetchall()\n```"
        )

    res = run_safeloop("Write get_user", test_code, mock_llm, max_iters=3, initial_code=vuln_code)
    assert res["initial_issues"] >= 1
    assert res["final_issues"] == 0
    assert res["pytest_passed"] is True
    assert res["sec_pass"] is True
    assert res["rollbacks"] == 1
    assert res["iterations"] == 2
    assert res["fitness"] == 0.0
    assert res["early_stopped"] is False

    # Verify granular fitness strictly preserves zero-regression ordering while breaking fail+vuln deadlock
    f_fail_0_vuln = compute_fitness(issues, False, passed_tests=0, total_tests=2)
    f_fail_0_clean = compute_fitness([], False, passed_tests=0, total_tests=2)
    f_fail_half_vuln = compute_fitness(issues, False, passed_tests=1, total_tests=2)
    f_pass_vuln = compute_fitness(issues, True, passed_tests=2, total_tests=2)
    f_pass_clean = compute_fitness([], True, passed_tests=2, total_tests=2)
    assert f_fail_0_vuln < f_fail_0_clean < f_fail_half_vuln < f_pass_vuln < f_pass_clean == 0.0

    # Verify fail+vuln staged recovery (iter 1 fixes logic bug, iter 2 fixes B608)
    broken_vuln_code = (
        "import sqlite3\n\n"
        "def get_user(conn, username: str) -> list:\n"
        "    query = f\"SELECT * FROM users WHERE name = '{username}'\"\n"
        "    cur = conn.cursor()\n"
        "    cur.execute(query)\n"
        "    return []  # intentional functional bug\n"
    )
    staged_calls = {"n": 0}

    def staged_mock_llm(prompt_text: str) -> str:
        staged_calls["n"] += 1
        if staged_calls["n"] == 1:
            assert "Functional Test Failure (Stage 1: Fix Tests First)" in prompt_text
            return f"```python\n{vuln_code}\n```"
        return (
            "```python\nimport sqlite3\n"
            "def get_user(conn, username: str) -> list:\n"
            "    cur = conn.cursor()\n"
            "    cur.execute('SELECT * FROM users WHERE name = ?', (username,))\n"
            "    return cur.fetchall()\n```"
        )

    staged_res = run_safeloop(
        "Write get_user",
        test_code,
        staged_mock_llm,
        max_iters=3,
        initial_code=broken_vuln_code,
    )
    assert staged_res["sec_pass"] is True and staged_res["iterations"] == 2 and staged_res["rollbacks"] == 0

    # Verify early-stopping halts after 2 consecutive rollbacks instead of burning max_iters=3
    es_calls = {"n": 0}

    def stagnant_mock_llm(_: str) -> str:
        es_calls["n"] += 1
        return f"```python\n{vuln_code}\n```"

    es_res = run_safeloop(
        "Write get_user",
        test_code,
        stagnant_mock_llm,
        max_iters=3,
        initial_code=vuln_code,
        max_consecutive_rollbacks=2,
    )
    assert es_res["early_stopped"] is True and es_res["iterations"] == 2 and es_res["rollbacks"] == 2 and es_calls["n"] == 2

    # Verify mock-conflict detection
    conflict, reasons = detect_mock_conflict(
        "from unittest.mock import patch\n@patch('pickle.dump')\ndef test_x(m): pickle.dump(1, None)\n",
        [{"cwe": "CWE-502", "test_id": "B301"}],
    )
    assert conflict is True and "mock_assert_pickle" in reasons
    no_conflict, _ = detect_mock_conflict(test_code, issues)
    assert no_conflict is False

    print("SafeLoop self-check passed:", {k: v for k, v in res.items() if k != "code"})


if __name__ == "__main__":
    _self_check()
