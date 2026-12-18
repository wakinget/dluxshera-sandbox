"""Execute the source notebook with this Python environment and save an ignored review copy."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


def main():
    source = Path(__file__).resolve().parents[1]
    root = source.parents[2]
    directory = Path(os.environ.get("SHERA_REVIEW_OUTPUT", "Results/proposal_response/consolidated_review")).expanduser()
    output = (root / directory).resolve()
    if output.is_relative_to(root):
        relative = output.relative_to(root)
        ignored = subprocess.run(["git", "check-ignore", "-q", "--", str(relative) + "/"], cwd=root)
        if ignored.returncode:
            raise ValueError(f"Choose a Git-ignored output directory: {output}")

    notebook = nbformat.read(source / "proposal_response_review.ipynb", as_version=4)
    nbformat.validate(notebook)
    if any(cell.get("outputs") for cell in notebook.cells):
        raise ValueError("Clear cell outputs from the source notebook before running the review.")
    # A temporary kernelspec pins the child to the same interpreter and works without a kernel install.
    os.environ["SHERA_REVIEW_REPO"] = str(root)
    with TemporaryDirectory(prefix="shera-review-kernel-") as tmp:
        path = Path(tmp) / "shera-review"
        path.mkdir()
        (path / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "SHERA repository venv", "language": "python",
        }), encoding="utf-8")
        manager = KernelSpecManager(kernel_dirs=[tmp])
        kernel = KernelManager(kernel_name="shera-review", kernel_spec_manager=manager, ip="127.0.0.1")
        client = NotebookClient(notebook, km=kernel, timeout=120,
                                resources={"metadata": {"path": str(Path.cwd())}})
        started = perf_counter()
        client.execute(cleanup_kc=True)
        elapsed = round(perf_counter() - started, 3)

    executed = output / "proposal_response_review_executed.ipynb"
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbformat.write(notebook, executed)
    report_path = output / "execution_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update(nbclient_wall_seconds=elapsed, code_cells=sum(c.cell_type == "code" for c in notebook.cells),
                  executed_notebook=executed.name, python_executable=sys.executable)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Executed {report['code_cells']} code cells in {elapsed:.3f} s. Review copy: {executed}")


if __name__ == "__main__":
    main()
