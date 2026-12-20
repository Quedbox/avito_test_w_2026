"""Execute notebooks using an explicitly selected workspace interpreter."""

import argparse
import json
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    jupyter_root = ROOT / ".cache" / "jupyter"
    kernel = jupyter_root / "kernels" / "avito"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(
        json.dumps(
            {
                "argv": [
                    sys.executable,
                    "-m",
                    "ipykernel_launcher",
                    "-f",
                    "{connection_file}",
                ],
                "display_name": "Avito workspace",
                "language": "python",
            }
        )
    )
    os.environ["JUPYTER_PATH"] = str(jupyter_root)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / ".cache" / "jupyter-runtime")
    os.environ["IPYTHONDIR"] = str(ROOT / ".cache" / "ipython")
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    names = args.names or [p.name for p in sorted((ROOT / "notebooks").glob("*.ipynb"))]
    for name in names:
        path = ROOT / "notebooks" / name
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        print("Executing", name, flush=True)
        client = NotebookClient(
            nb,
            timeout=1200,
            kernel_name="avito",
            resources={"metadata": {"path": str(ROOT)}},
        )
        client.execute()
        temporary = path.with_suffix(".executed.ipynb")
        nbformat.write(nb, temporary)
        temporary.replace(path)
        errors = [
            o
            for c in nb.cells
            if c.cell_type == "code"
            for o in c.outputs
            if o.output_type == "error"
        ]
        if errors:
            raise RuntimeError(errors)
        print("Completed", name, flush=True)


if __name__ == "__main__":
    main()
