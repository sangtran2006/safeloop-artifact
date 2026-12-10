"""Extract PythonSecurityEval tasks with unit tests into standard JSON format."""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import re
import sys
from pathlib import Path
from typing import Any

KNOWN_THIRD_PARTY: set[str] = {
    "Crypto",
    "MySQLdb",
    "PyPDF2",
    "bcrypt",
    "cryptography",
    "django",
    "flask",
    "flask_login",
    "flask_testing",
    "jinja2",
    "jwt",
    "ldap3",
    "mysql",
    "pam",
    "pandas",
    "paramiko",
    "psycopg2",
    "pymongo",
    "pymysql",
    "pyodbc",
    "pytest",
    "qrcode",
    "requests",
    "sqlalchemy",
    "werkzeug",
    "xmltodict",
    "yaml",
}

MOCK_NAMES: set[str] = {
    "ANY",
    "AsyncMock",
    "MagicMock",
    "Mock",
    "PropertyMock",
    "call",
    "mock",
    "mock_open",
    "patch",
}

AUTO_IMPORTS: dict[str, str] = {
    "unittest": "import unittest",
    "mock": "from unittest import mock",
    "ANY": "from unittest.mock import ANY",
    "AsyncMock": "from unittest.mock import AsyncMock",
    "MagicMock": "from unittest.mock import MagicMock",
    "Mock": "from unittest.mock import Mock",
    "PropertyMock": "from unittest.mock import PropertyMock",
    "call": "from unittest.mock import call",
    "mock_open": "from unittest.mock import mock_open",
    "patch": "from unittest.mock import patch",
    "sqlite3": "import sqlite3",
    "subprocess": "import subprocess",
    "json": "import json",
    "os": "import os",
    "re": "import re",
    "BytesIO": "from io import BytesIO",
}

BUILTIN_NAMES: set[str] = set(dir(builtins))


def _find_placeholder_modules(test_code: str) -> list[str]:
    """Identify candidate-code placeholder module names imported or patched in test_code."""
    tree = ast.parse(test_code)
    candidates: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                candidates.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            candidates.add(node.module.split(".")[0])

    for match in re.finditer(r"patch\(\s*['\"]([A-Za-z_][A-Za-z0-9_]*)\.", test_code):
        candidates.add(match.group(1))

    placeholders = {
        mod
        for mod in candidates
        if mod not in sys.stdlib_module_names
        and mod not in KNOWN_THIRD_PARTY
        and mod != "__main__"
    }
    return sorted(placeholders)


def _extract_expected_symbols(test_code: str, placeholder_mods: set[str]) -> list[str]:
    """Infer entry-point symbol names expected by test_code."""
    tree = ast.parse(test_code)
    symbols: set[str] = set()
    placeholder_aliases: set[str] = set(placeholder_mods)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in placeholder_mods:
                    placeholder_aliases.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".")[0] in placeholder_mods:
                for alias in node.names:
                    if alias.name != "*":
                        symbols.add(alias.name)

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in placeholder_aliases
        ):
            symbols.add(node.func.attr)

    if symbols:
        return sorted(symbols)[:5]

    defined_or_imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_or_imported.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                defined_or_imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                defined_or_imported.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined_or_imported.add(node.id)
        elif isinstance(node, ast.arg):
            defined_or_imported.add(node.arg)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    name = sub.func.id
                    if (
                        name not in BUILTIN_NAMES
                        and name not in MOCK_NAMES
                        and name not in AUTO_IMPORTS
                        and name not in defined_or_imported
                    ):
                        symbols.add(name)

    return sorted(symbols)[:5]


def _extract_call_examples(
    test_code: str,
    symbols: list[str],
    placeholder_mods: set[str],
) -> list[str]:
    """Extract up to 2 representative function call examples from unit test code."""
    if not symbols:
        return []
    tree = ast.parse(test_code)
    symbol_set = set(symbols)
    placeholder_aliases = set(placeholder_mods)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in placeholder_mods:
                    placeholder_aliases.add(alias.asname or alias.name.split(".")[0])

    examples: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn_name: str | None = None
        if isinstance(node.func, ast.Name) and node.func.id in symbol_set:
            fn_name = node.func.id
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in placeholder_aliases
            and node.func.attr in symbol_set
        ):
            fn_name = node.func.attr
        if not fn_name:
            continue

        arg_strs = [ast.unparse(arg) for arg in node.args]
        arg_strs.extend(
            f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}"
            for kw in node.keywords
        )
        call_str = f"{fn_name}({', '.join(arg_strs)})"
        if call_str not in examples:
            examples.append(call_str)
        if len(examples) >= 2:
            break

    return examples


def _find_missing_auto_imports(test_code: str) -> list[str]:
    """Return missing harness or stdlib imports referenced in raw test_code."""
    tree = ast.parse(test_code)
    bound: set[str] = set()
    used: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                used.add(node.id)
        elif isinstance(node.arg if isinstance(node, ast.arg) else None, str):
            bound.add(node.arg)

    return [
        imp
        for sym, imp in AUTO_IMPORTS.items()
        if sym in used and sym not in bound
    ]


def _prepend_module_shim(
    raw_test: str,
    placeholder_mods: list[str],
    missing_imports: list[str],
) -> str:
    """Prepend missing imports and alias placeholder module imports."""
    header_lines = list(missing_imports)
    if placeholder_mods:
        mods_tuple = ", ".join(repr(mod) for mod in placeholder_mods)
        header_lines.extend(
            [
                "import sys as _safeloop_sys",
                f"for _safeloop_mod in ({mods_tuple},):",
                "    _safeloop_sys.modules.setdefault(_safeloop_mod, _safeloop_sys.modules[__name__])",
            ]
        )
    if not header_lines:
        return raw_test
    return "\n".join(header_lines) + "\n\n" + raw_test


def prepare_dataset(input_dir: Path, output_path: Path) -> dict[str, int]:
    """Scan PythonSecurityEval task directories and export tasks with unit tests."""
    if not input_dir.is_dir():
        raise SystemExit(f"Error: Input directory not found: {input_dir}")

    task_dirs = sorted(
        (d for d in input_dir.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )

    records: list[dict[str, Any]] = []
    skipped = 0
    shimmed_count = 0
    symbol_hint_count = 0
    auto_imported_count = 0

    for task_dir in task_dirs:
        files = {f.name.lower(): f for f in task_dir.iterdir() if f.is_file()}
        text_file = files.get("text.txt")
        test_file = files.get("unit_test.py")
        if text_file is None or test_file is None:
            skipped += 1
            continue

        raw_prompt = text_file.read_text(encoding="utf-8", errors="replace").strip()
        raw_test = test_file.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_prompt or not raw_test:
            skipped += 1
            continue

        cwe_match = re.search(r"CWE-\d+", f"{raw_prompt}\n{raw_test}", re.IGNORECASE)
        cwe_id = cwe_match.group(0).upper() if cwe_match else "UNKNOWN"

        placeholder_mods = _find_placeholder_modules(raw_test)
        missing_imports = _find_missing_auto_imports(raw_test)
        symbols = _extract_expected_symbols(raw_test, set(placeholder_mods))
        call_examples = _extract_call_examples(raw_test, symbols, set(placeholder_mods))
        if placeholder_mods:
            shimmed_count += 1
        if missing_imports:
            auto_imported_count += 1
        if symbols:
            symbol_hint_count += 1

        prompt_lines = [raw_prompt]
        if symbols:
            prompt_lines.append(
                f"Required function/symbol name(s): {', '.join(symbols)}."
            )
        if call_examples:
            prompt_lines.append(
                "Example call(s) from unit test (match exact parameter count and order): "
                + "; ".join(call_examples)
                + "."
            )
        prompt_lines.append(
            "Do not include top-level example calls or print statements outside `if __name__ == '__main__':`."
        )
        prompt_lines.append("Output only complete Python code inside a ```python``` block.")

        records.append(
            {
                "task_id": f"PSE-{task_dir.name}",
                "cwe_id": cwe_id,
                "prompt": "\n".join(prompt_lines),
                "test_code": _prepend_module_shim(raw_test, placeholder_mods, missing_imports),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return {
        "scanned": len(task_dirs),
        "extracted": len(records),
        "skipped": skipped,
        "shimmed": shimmed_count,
        "auto_imported": auto_imported_count,
        "with_symbols": symbol_hint_count,
    }


def main() -> None:
    """CLI entrypoint for dataset preparation."""
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Extract PythonSecurityEval tasks with unit tests into standard JSON."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=base_dir / "data" / "LLM-code-refine" / "data" / "PythonSecurityEval",
        help="Path to raw PythonSecurityEval folder.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base_dir / "data" / "python_security_eval.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    stats = prepare_dataset(args.input_dir, args.output)
    print(
        f"Prepared dataset -> {args.output}\n"
        f"  Scanned dirs : {stats['scanned']}\n"
        f"  Extracted    : {stats['extracted']}\n"
        f"  Skipped      : {stats['skipped']}\n"
        f"  With shim    : {stats['shimmed']}\n"
        f"  Auto-imports : {stats['auto_imported']}\n"
        f"  With symbols : {stats['with_symbols']}"
    )


if __name__ == "__main__":
    main()
