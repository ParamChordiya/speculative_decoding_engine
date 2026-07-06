#!/usr/bin/env python
"""Render diagrams/architecture.dot to results/figures/architecture.{png,svg}.

Usage: .venv/bin/python scripts/render_diagram.py

Requires Graphviz's `dot` on PATH (or set GRAPHVIZ_DOT). Exits nonzero with a
clear message if `dot` isn't installed, if the .dot source is missing, or if
rendering fails.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOT_SOURCE = REPO_ROOT / "diagrams" / "architecture.dot"
OUT_DIR = REPO_ROOT / "results" / "figures"
OUT_PNG = OUT_DIR / "architecture.png"
OUT_SVG = OUT_DIR / "architecture.svg"


def _find_dot() -> str:
    dot = shutil.which("dot")
    if dot:
        return dot
    # Common Homebrew locations, in case PATH doesn't include them in this shell.
    for candidate in ("/opt/homebrew/bin/dot", "/usr/local/bin/dot"):
        if Path(candidate).exists():
            return candidate
    raise SystemExit(
        "ERROR: Graphviz 'dot' not found on PATH (and not at the usual "
        "Homebrew locations). Install it with `brew install graphviz` and "
        "re-run this script."
    )


def main() -> int:
    if not DOT_SOURCE.exists():
        print(f"ERROR: {DOT_SOURCE} does not exist.", file=sys.stderr)
        return 1

    dot = _find_dot()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    renders = [
        (["-Tpng", "-o", str(OUT_PNG)], OUT_PNG),
        (["-Tsvg", "-o", str(OUT_SVG)], OUT_SVG),
    ]
    for args, out_path in renders:
        cmd = [dot, *args, str(DOT_SOURCE)]
        print("+", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"ERROR: dot failed rendering {out_path.name}:", file=sys.stderr)
            print(result.stderr, file=sys.stderr)
            return result.returncode
        if not out_path.exists() or out_path.stat().st_size == 0:
            print(f"ERROR: {out_path} was not created or is empty.", file=sys.stderr)
            return 1
        print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
