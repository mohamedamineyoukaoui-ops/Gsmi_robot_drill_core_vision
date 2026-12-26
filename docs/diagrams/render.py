"""Render the LaTeX/TikZ diagrams of this folder to PNG.

    python docs/diagrams/render.py                      # all of them
    python docs/diagrams/render.py pipeline_overview    # one

Needs Tectonic (https://tectonic-typesetting.github.io) on the PATH, or its
location in the TECTONIC variable, and `pip install pymupdf`.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
DPI = 250


def render(name: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([os.environ.get("TECTONIC", "tectonic"), "--outdir", tmp, f"{name}.tex"], cwd=HERE, check=True)
        with fitz.open(Path(tmp) / f"{name}.pdf") as pdf:
            pdf[0].get_pixmap(dpi=DPI).save(HERE / f"{name}.png")
    print(f"{name}.png")


if __name__ == "__main__":
    for name in sys.argv[1:] or sorted(p.stem for p in HERE.glob("*.tex") if p.stem != "style"):
        render(name)
