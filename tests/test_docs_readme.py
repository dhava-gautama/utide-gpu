"""Pytest entry for README / docs link verification (CPU-only)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = Path(__file__).resolve().parent / "check_docs.py"


def test_readme_docs_check():
    """Run tests/check_docs.py; skip flaky external HEAD checks in pytest."""
    proc = subprocess.run(
        [sys.executable, str(CHECK), "--skip-external"],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise AssertionError(f"tests/check_docs.py exited with {proc.returncode}")
