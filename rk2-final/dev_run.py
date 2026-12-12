"""Execute the code cells of a cell-marked source file, without building a notebook.

Used while developing the notebooks in ``src/``: the notebook is only built once the code runs, so the
feedback loop is a shell command instead of a notebook execution.

    python dev_run.py src/project_01_topics.py        # all code cells
    python dev_run.py src/project_01_topics.py 3      # only cell 3
"""

import re
import sys
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.show = lambda *a, **k: None  # no display in a headless run

MARKER = re.compile(r"^#\s*%%(\s*\[markdown\])?\s*$")


def cells(text: str):
    kind, buf, out = None, [], []
    for line in text.splitlines():
        m = MARKER.match(line.rstrip())
        if m:
            if kind is not None:
                out.append((kind, "\n".join(buf)))
            kind, buf = ("markdown" if m.group(1) else "code"), []
        else:
            buf.append(line)
    if kind is not None:
        out.append((kind, "\n".join(buf)))
    return out


def main(path: str, only: int | None = None) -> int:
    source = Path(path)
    namespace = {"__name__": "__main__", "__file__": str(source.resolve())}
    code_cells = [b for k, b in cells(source.read_text()) if k == "code"]
    t_all = time.time()
    for i, body in enumerate(code_cells):
        if only is not None and i != only:
            continue
        t0 = time.time()
        try:
            exec(compile(body, f"<cell {i}>", "exec"), namespace)
        except Exception:
            print(f"\n--- cell {i} FAILED after {time.time() - t0:.1f}s")
            traceback.print_exc()
            return 1
        print(f"\n--- cell {i} ok in {time.time() - t0:.1f}s")
    print(f"\nall cells ok, total {time.time() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None))
