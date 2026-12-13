#!/usr/bin/env python3
"""Verify README fenced Python snippets and local Markdown links (CPU-only).

Checks:
  * Every ```python``` fence in README.md parses (ast), is <25 lines, and
    ``from utide…`` / ``import utide…`` names exist on the installed package.
  * Forbidden aliases (``min_snr``, top-level ``plot_diagnostics``) are absent.
  * Relative Markdown / image links resolve on disk. Missing ``examples/*.png``
    (and other image assets) soft-fail with a warning so WSL-generated figures
    can land later without breaking CI. Non-image local targets hard-fail.
  * External http(s) URLs: optional HEAD; soft-fail / skip on network errors.

Usage::

    PYTHONPATH=. python tests/check_docs.py
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
MAX_SNIPPET_LINES = 25
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
# Soft-fail missing images under examples/ (WSL sign-off may fill them later).
SOFT_IMAGE_PREFIXES = ("examples/",)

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
        soft = suffix in IMAGE_SUFFIXES and any(
            rel == p or rel.startswith(p) for p in SOFT_IMAGE_PREFIXES
        )
        if soft:
            warnings.append(f"missing image (soft): {rel}")
        else:
            errors.append(f"missing local file: {rel}")
    return errors, warnings, notes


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

    e2, w2, n2 = check_local_links(text)
    errors.extend(e2)
    warnings.extend(w2)
    for n in n2:
        print(n)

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
