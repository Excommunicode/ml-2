"""Build (and optionally execute) the lab9 notebook from its cell-marked source.

Same convention as the repository root script: ``src/project_av_control.py`` carries
``# %% [markdown]`` and ``# %%`` markers, and this turns them into a real ``.ipynb``.

Usage:
    python build_notebook.py             # build only
    python build_notebook.py --execute   # build, then run the notebook in place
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


def build(source: Path) -> Path:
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
    OUT.mkdir(exist_ok=True)
    target = OUT / f"{source.stem.removeprefix('project_')}.ipynb"
    nbf.write(nb, target)
    return target


def main() -> int:
    sources = sorted(SRC.glob("project_*.py"))
    if not sources:
        print("no sources found in", SRC)
        return 1

    built = [build(source) for source in sources]
    for target in built:
        nb = nbf.read(target, as_version=4)
        print(f"built {target.relative_to(ROOT)}  ({len(nb.cells)} cells)")

    if "--execute" not in sys.argv:
        return 0

    from nbclient import NotebookClient

    failures = []
    for target in built:
        nb = nbf.read(target, as_version=4)
        client = NotebookClient(nb, kernel_name=KERNEL, timeout=3600,
                                resources={"metadata": {"path": str(OUT)}})
        print(f"executing {target.name} ...", end=" ", flush=True)
        try:
            client.execute()
            nbf.write(nb, target)
            print("ok")
        except Exception as exc:  # noqa: BLE001
            failures.append(target.name)
            print(f"FAILED: {type(exc).__name__}: {exc}")

    if failures:
        print("\nfailed:", ", ".join(failures))
        return 1
    print("\nall notebooks executed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
