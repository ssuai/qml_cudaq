"""Run the notebooks top to bottom and store them with their outputs.

The stored outputs come from nudaq (the default simulator). Run from the repository root:

    python tools/execute_notebooks.py                 # all notebooks
    python tools/execute_notebooks.py ex3-9_*.ipynb   # some of them

USE_CUDAQ is cleared, so the outputs always come from nudaq. Cell timing metadata is not recorded,
to keep diffs small.
"""
import glob
import os
import sys
import time

import nbclient
import nbformat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(paths):
    os.environ.pop("USE_CUDAQ", None)
    paths = paths or sorted(glob.glob(os.path.join(ROOT, "ex*.ipynb")))
    failed = 0
    for p in paths:
        t = time.time()
        nb = nbformat.read(p, as_version=4)
        client = nbclient.NotebookClient(nb, timeout=900, kernel_name="python3", record_timing=False,
                                         resources={"metadata": {"path": os.path.dirname(os.path.abspath(p))}})
        try:
            client.execute()
        except nbclient.exceptions.CellExecutionError as e:
            failed += 1
            print(f"{os.path.basename(p)}: FAILED, not saved\n{e}")
            continue
        nbformat.write(nb, p)
        print(f"{os.path.basename(p)}: {time.time() - t:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
