"""Build (and optionally execute) the project notebooks from the cell-marked sources.

The sources in ``src/`` are ordinary Python files that carry two comment markers:

    # %% [markdown]   -> starts a markdown cell (lines are prefixed with "# ")
    # %%              -> starts a code cell

That keeps the code readable and reviewable while still producing real ``.ipynb`` files.

Usage:
    python build_notebooks.py             # build only
    python build_notebooks.py --execute   # build, then run every notebook in place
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
    """Split a marked source file into (cell type, body) pairs."""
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
    """Turn '# text' comment lines back into markdown."""
    lines = []
    for line in markdown.splitlines():
        if line.startswith("# "):
            lines.append(line[2:])
        elif line.strip() == "#":
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def notebook_name(source: Path) -> Path:
    stem = source.stem
    stem = stem.removeprefix("project_")
    return OUT / f"{stem}.ipynb"


def build(source: Path) -> tuple[Path, int]:
    cells = parse_cells(source.read_text())

    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(unmark(body)) if kind == "markdown" else nbf.v4.new_code_cell(body)
        for kind, body in cells
    ]
    nb.metadata.update(
        {
            "kernelspec": {
                "display_name": "ML2 (venv)",
                "language": "python",
                "name": KERNEL,
            },
            "language_info": {"name": "python", "version": "3.13.16"},
        }
    )

    target = notebook_name(source)
    nbf.write(nb, target)
    return target, len(nb.cells)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    sources = sorted(SRC.glob("project_*.py"))

    # Optional filter: "python build_notebooks.py --execute 06" rebuilds only matching sources.
    filters = [a for a in sys.argv[1:] if not a.startswith("--")]
    if filters:
        sources = [s for s in sources if any(f in s.name for f in filters)]

    if not sources:
        print("no sources found in", SRC)
        return 1

    built = []
    for source in sources:
        target, n_cells = build(source)
        built.append(target)
        print(f"built {target.relative_to(ROOT)}  ({n_cells} cells)")

    if "--execute" not in sys.argv:
        return 0

    from nbclient import NotebookClient

    failures = []
    for target in built:
        nb = nbf.read(target, as_version=4)
        client = NotebookClient(
            nb,
            kernel_name=KERNEL,
            timeout=900,
            resources={"metadata": {"path": str(OUT)}},
        )
        print(f"executing {target.name} ...", end=" ", flush=True)
        try:
            client.execute()
            nbf.write(nb, target)
            print("ok")
        except Exception as exc:  # noqa: BLE001 - report and continue with the next notebook
            failures.append(target.name)
            print(f"FAILED: {type(exc).__name__}: {exc}")

    if failures:
        print("\nfailed:", ", ".join(failures))
        return 1

    print("\nall notebooks executed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
