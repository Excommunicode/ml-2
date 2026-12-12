"""Build (and optionally execute) the lab notebook from the cell-marked source.

The source in ``src/project_toxicity_shield.py`` carries two comment markers:

    # %% [markdown]   -> starts a markdown cell (lines are prefixed with "# ")
    # %%              -> starts a code cell

Usage:
    python build_notebooks.py             # build only
    python build_notebooks.py --execute   # build, then run the notebook in place
"""

import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
OUT = ROOT / "notebooks"

MARKER = re.compile(r"^#\s*%%(\s*\[markdown\])?\s*$")
KERNEL = "ml2"


def parse_cells(text: str) -> list[tuple[str, str]]:
    cells: list[tuple[str, str]] = []
    kind: str | None = None
    buffer: list[str] = []

    for raw in text.splitlines():
        match = MARKER.match(raw.rstrip())
        if match:
            if kind is not None:
                cells.append((kind, "\n".join(buffer).strip("\n")))
            kind = "markdown" if match.group(1) else "code"
            buffer = []
        else:
            buffer.append(raw)

    if kind is not None:
        cells.append((kind, "\n".join(buffer).strip("\n")))

    return [(k, b) for k, b in cells if b.strip()]


def unmark(markdown: str) -> str:
    lines = []
    for line in markdown.splitlines():
        if line.startswith("# "):
            lines.append(line[2:])
        elif line.strip() == "#":
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def build(source: Path) -> tuple[Path, int]:
    cells = parse_cells(source.read_text())

    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(unmark(body)) if kind == "markdown" else nbf.v4.new_code_cell(body)
        for kind, body in cells
    ]
    nb.metadata.update(
        {
            "kernelspec": {"display_name": "ML2 (venv)", "language": "python", "name": KERNEL},
            "language_info": {"name": "python", "version": "3.13.16"},
        }
    )

    target = OUT / f"{source.stem.removeprefix('project_')}.ipynb"
    nbf.write(nb, target)
    return target, len(nb.cells)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    sources = sorted(SRC.glob("project_*.py"))
    if not sources:
        print("no sources found in", SRC)
        return 1

    built = [build(source) for source in sources]
    for target, n_cells in built:
        print(f"built {target.relative_to(ROOT)}  ({n_cells} cells)")

    if "--execute" not in sys.argv:
        return 0

    from nbclient import NotebookClient

    for target, _ in built:
        nb = nbf.read(target, as_version=4)
        client = NotebookClient(
            nb,
            kernel_name=KERNEL,
            timeout=1800,
            resources={"metadata": {"path": str(OUT)}},
        )
        print(f"executing {target.name} ...", flush=True)
        client.execute()
        nbf.write(nb, target)
        print("ok")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
