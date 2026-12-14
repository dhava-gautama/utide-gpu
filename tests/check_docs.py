#!/usr/bin/env python3
"""Verify README fenced Python snippets, local Markdown links, and CITATION.cff.

Checks:
  * Every ```python``` fence in README.md parses (ast), is <25 lines, and
    ``from utide…`` / ``import utide…`` names exist on the installed package.
  * Forbidden aliases (``min_snr``, top-level ``plot_diagnostics``) are absent.
  * Fences without ``gpu=True`` are **executed** on CPU (matplotlib Agg stubbed;
    temp cwd; ``PYTHONPATH`` = repo root). Fences that set ``gpu=True`` are
    parse/import-checked only (CUDA isolated from CI).
  * Relative Markdown / image links resolve on disk. Missing README-linked
    assets (including ``examples/*.png``) hard-fail.
  * ``CITATION.cff`` parses as YAML with required title / authors / year|url.
  * External http(s) URLs: optional HEAD; soft-fail / skip on network errors.

Usage::

    PYTHONPATH=. python tests/check_docs.py
    PYTHONPATH=. python tests/check_docs.py --skip-external
"""

from __future__ import annotations

import ast
import importlib
import os
import re
import sys
import tempfile
import traceback
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
CITATION = ROOT / "CITATION.cff"
MAX_SNIPPET_LINES = 25
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}

FENCE_RE = re.compile(r"```python\n(.*?)```", re.DOTALL | re.IGNORECASE)
# Destination of [text](url) / ![alt](url), including nested badge links
# like [![alt](img)](LICENSE.txt).
LINK_DEST_RE = re.compile(r"\]\(([^)]+)\)")

FORBIDDEN_SUBSTRINGS = ("min_snr",)  # public API is min_SNR


def _public_utide_names() -> set[str]:
    utide = importlib.import_module("utide")
    names = set(getattr(utide, "__all__", []))
    names.update(n for n in dir(utide) if not n.startswith("_"))
    return names


def _check_import_from(
    node: ast.ImportFrom,
    public: set[str],
    errors: list[str],
    label: str,
) -> None:
    mod = node.module or ""
    if mod == "utide":
        for alias in node.names:
            name = alias.name
            if name == "*":
                continue
            if name == "plot_diagnostics":
                errors.append(
                    f"{label}: import plot_diagnostics from utide.plot_diagnostics "
                    "(submodule-only; not a top-level export)",
                )
            elif name not in public:
                errors.append(f"{label}: unknown public name from utide: {name!r}")
    elif mod.startswith("utide."):
        try:
            sub = importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001 — report any import failure
            errors.append(f"{label}: cannot import {mod!r}: {exc}")
            return
        for alias in node.names:
            name = alias.name
            if name == "*":
                continue
            if not hasattr(sub, name):
                errors.append(f"{label}: {mod} has no attribute {name!r}")


def _fence_needs_cuda(joined: str) -> bool:
    """True when the snippet requests a GPU path (skip exec on CPU CI)."""
    return bool(re.search(r"\bgpu\s*=\s*True\b", joined))


def check_python_snippets(text: str, public: set[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    for i, match in enumerate(FENCE_RE.finditer(text), start=1):
        body = match.group(1)
        # Drop trailing newline that fence regex keeps for nicer line counts.
        lines = body.splitlines()
        if lines and lines[-1] == "":
            lines = lines[:-1]
        nlines = len(lines)
        label = f"README python fence #{i}"
        if nlines > MAX_SNIPPET_LINES:
            errors.append(f"{label}: {nlines} lines (max {MAX_SNIPPET_LINES})")
        joined = "\n".join(lines)
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in joined:
                errors.append(f"{label}: forbidden token {bad!r}")
        try:
            tree = ast.parse(joined, filename=f"<readme-fence-{i}>")
        except SyntaxError as exc:
            errors.append(f"{label}: syntax error: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                _check_import_from(node, public, errors, label)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "utide" or alias.name.startswith("utide."):
                        try:
                            importlib.import_module(alias.name)
                        except Exception as exc:  # noqa: BLE001
                            errors.append(
                                f"{label}: cannot import {alias.name!r}: {exc}",
                            )
        notes.append(f"{label}: OK ({nlines} lines)")
    if not notes:
        errors.append("README.md: no ```python``` fenced blocks found")
    return errors, notes


def execute_python_snippets(text: str) -> tuple[list[str], list[str]]:
    """Run CPU-safe README fences in a temp cwd with repo on sys.path."""
    errors: list[str] = []
    notes: list[str] = []
    os.environ.setdefault("MPLBACKEND", "Agg")
    # Prefer Agg before any matplotlib import inside fences.
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
    except Exception:  # noqa: BLE001 — optional until a fence imports it
        pass

    root_str = str(ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    for i, match in enumerate(FENCE_RE.finditer(text), start=1):
        body = match.group(1)
        lines = body.splitlines()
        if lines and lines[-1] == "":
            lines = lines[:-1]
        joined = "\n".join(lines)
        label = f"README python fence #{i}"
        if _fence_needs_cuda(joined):
            notes.append(f"{label}: skipped exec (gpu=True / CUDA)")
            continue
        try:
            code = compile(joined, f"<readme-fence-{i}>", "exec")
        except SyntaxError as exc:
            errors.append(f"{label}: compile error: {exc}")
            continue
        with tempfile.TemporaryDirectory(prefix="utide-docs-") as tmp:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                exec(
                    code,
                    {"__name__": "__main__"},
                )  # noqa: S102 — intentional fence run
            except Exception as exc:  # noqa: BLE001
                tb = traceback.format_exc(limit=5)
                errors.append(f"{label}: execution failed: {exc}\n{tb}")
            else:
                notes.append(f"{label}: executed OK")
            finally:
                os.chdir(old_cwd)
    return errors, notes


def _normalize_local_target(raw: str) -> str | None:
    url = raw.strip()
    if not url or url.startswith("#"):
        return None
    if url.startswith(("http://", "https://", "mailto:", "ftp://")):
        return None
    # Strip optional title: path "title"
    if " " in url:
        url = url.split(" ", 1)[0]
    url = url.split("#", 1)[0]
    if not url:
        return None
    return url


def _iter_link_destinations(text: str):
    for match in LINK_DEST_RE.finditer(text):
        yield match.group(1)


def check_local_links(text: str) -> tuple[list[str], list[str], list[str]]:
    """Hard-fail any missing relative target (including images)."""
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    seen: set[str] = set()
    for raw in _iter_link_destinations(text):
        rel = _normalize_local_target(raw)
        if rel is None:
            continue
        if rel in seen:
            continue
        seen.add(rel)
        path = (ROOT / rel).resolve()
        try:
            path.relative_to(ROOT.resolve())
        except ValueError:
            errors.append(f"local link escapes repo root: {rel!r}")
            continue
        if path.exists():
            notes.append(f"link OK: {rel}")
            continue
        suffix = path.suffix.lower()
        kind = "image" if suffix in IMAGE_SUFFIXES else "local file"
        errors.append(f"missing {kind}: {rel}")
    return errors, warnings, notes


def check_citation_cff() -> tuple[list[str], list[str]]:
    """Parse CITATION.cff and require title, authors, and year and/or url."""
    errors: list[str] = []
    notes: list[str] = []
    if not CITATION.is_file():
        return [f"missing {CITATION.name}"], notes
    try:
        import yaml
    except ImportError:
        return ["PyYAML required to validate CITATION.cff (pip install pyyaml)"], notes
    try:
        data = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"CITATION.cff YAML parse error: {exc}"], notes
    if not isinstance(data, dict):
        return ["CITATION.cff: root must be a mapping"], notes

    title = data.get("title")
    if not title:
        errors.append("CITATION.cff: missing title")
    else:
        notes.append(f"CITATION.cff title: {title}")

    authors = data.get("authors")
    if not authors or not isinstance(authors, list):
        errors.append("CITATION.cff: missing authors list")
    else:
        notes.append(f"CITATION.cff authors: {len(authors)}")

    pref = data.get("preferred-citation") or {}
    year = data.get("year") or data.get("date-released") or pref.get("year")
    url = data.get("url") or data.get("repository-code") or pref.get("url")
    if not year:
        errors.append(
            "CITATION.cff: missing year / date-released (top-level or preferred-citation)",
        )
    else:
        notes.append(f"CITATION.cff year/date: {year}")
    if not url:
        errors.append("CITATION.cff: missing url / repository-code")
    else:
        notes.append(f"CITATION.cff url: {url}")

    # Soft consistency with README BibTeX (no inventing DOI).
    readme = README.read_text(encoding="utf-8") if README.is_file() else ""
    if "Gautama, Dhava" in readme and "2026" in str(year):
        notes.append("CITATION.cff year aligns with README BibTeX (2026)")
    return errors, notes


def check_external_urls(text: str, *, timeout: float = 5.0) -> list[str]:
    """HEAD-check external URLs; return soft-fail warnings only."""
    warnings: list[str] = []
    seen: set[str] = set()
    for raw in _iter_link_destinations(text):
        dest = raw.strip()
        if " " in dest:
            dest = dest.split(" ", 1)[0]
        if not dest.startswith(("http://", "https://")):
            continue
        if dest in seen:
            continue
        seen.add(dest)
        req = urllib.request.Request(dest, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                code = getattr(resp, "status", None) or resp.getcode()
                if code >= 400:
                    warnings.append(f"external URL HTTP {code}: {dest}")
        except Exception as exc:  # noqa: BLE001 — soft-fail network/SSL/etc.
            warnings.append(
                f"external URL check skipped/failed ({exc.__class__.__name__}): {dest}",
            )
    return warnings


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    skip_external = "--skip-external" in argv
    skip_exec = "--skip-exec" in argv
    if not README.is_file():
        print(f"ERROR: {README} not found", file=sys.stderr)
        return 2
    text = README.read_text(encoding="utf-8")
    try:
        public = _public_utide_names()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot import utide: {exc}", file=sys.stderr)
        return 2

    errors: list[str] = []
    warnings: list[str] = []

    e, notes = check_python_snippets(text, public)
    errors.extend(e)
    for n in notes:
        print(n)

    if not skip_exec:
        e_run, n_run = execute_python_snippets(text)
        errors.extend(e_run)
        for n in n_run:
            print(n)

    e2, w2, n2 = check_local_links(text)
    errors.extend(e2)
    warnings.extend(w2)
    for n in n2:
        print(n)

    e_cff, n_cff = check_citation_cff()
    errors.extend(e_cff)
    for n in n_cff:
        print(n)

    if not (ROOT / "LICENSE.txt").is_file() and not list(ROOT.glob("LICENSE*")):
        errors.append("missing LICENSE* (badge / citation expect a license file)")

    if not skip_external:
        warnings.extend(check_external_urls(text))

    for w in warnings:
        print(f"WARNING: {w}")
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)

    if errors:
        print(f"docs check FAILED ({len(errors)} error(s), {len(warnings)} warning(s))")
        return 1
    print(f"docs check OK ({len(warnings)} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
