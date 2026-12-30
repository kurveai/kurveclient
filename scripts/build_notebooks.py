"""Build Jupyter notebooks from the examples' Python percent cells."""

import argparse
from pathlib import Path

import nbformat as nb

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SETUP = """## Run this example

Sign in to [demo.kurve.ai](https://demo.kurve.ai) when prompted. Kurve plans the graph
on demo. Your Python kernel builds the datasets, trains the model and scores predictions.

**Jupyter** · Select the kernel where you installed the client and its examples extra.

**Colab** · Connect to a [local Jupyter runtime](https://research.google.com/colaboratory/local-runtimes.html)
on the same computer as your browser so sign-in can complete. Install the
examples extra there before running the notebook."""
COLAB = """import importlib.util
import subprocess
import sys
from pathlib import Path

if "google.colab" in sys.modules:
    packages = []
    if importlib.util.find_spec("kurveclient") is None:
        from google.colab import files

        wheels = list(Path.cwd().glob("kurveclient-*.whl"))
        if not wheels:
            print("Select the kurveclient .whl file.")
            wheels = [Path(name) for name in files.upload() if name.endswith(".whl")]
        if len(wheels) != 1 or not wheels[0].name.startswith("kurveclient-"):
            raise ValueError("Provide exactly one kurveclient wheel.")
        packages.append(str(wheels[0].resolve()))
    if packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])"""


def render(script):
    cells = []
    for block in script.read_text().split("# %%")[1:]:
        marker, source = block.split("\n", 1)
        if marker.strip() == "[markdown]":
            text = "\n".join(
                line.removeprefix("#").removeprefix(" ") for line in source.splitlines()
            )
            cells.append(nb.v4.new_markdown_cell(text.strip()))
        else:
            cells.append(nb.v4.new_code_cell(source.strip()))
    setup = COLAB
    if script.stem.startswith("relbench_"):
        setup = setup.replace(
            "packages = []", 'packages = ["relbench>=3.0.1,<4", "catboost>=1.2.8,<2"]'
        )
    elif script.stem == "olist_seller_churn":
        setup = setup.replace(
            "packages = []", 'packages = ["kagglehub>=0.3.5,<2", "catboost>=1.2.8,<2"]'
        )
    if script.stem == "relbench_stack_learners":
        requirements = (EXAMPLES.parent / "requirements-learners.txt").read_text().splitlines()
        setup += f"""

# These packages are optional for the other examples.
from packaging.requirements import Requirement

learners = {requirements!r}
missing = [s for s in learners if importlib.util.find_spec(Requirement(s).name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])"""
    cells[1:1] = [nb.v4.new_markdown_cell(SETUP), nb.v4.new_code_cell(setup)]
    for i, cell in enumerate(cells):
        cell.id = f"step-{i:02d}"
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})
    nb.validate(notebook)
    return nb.writes(notebook) + "\n"


def sources(notebook):
    # Jupyter updates kernel metadata, counters and outputs on normal use.
    # Compare lesson content without overwriting a running notebook.
    return [(cell.cell_type, cell.source) for cell in notebook.cells if cell.source.strip()]


def keep_outputs(previous, current):
    """Copy the unchanged prefix of executable cells, ignoring prose edits."""

    def code_cells(notebook):
        return (c for c in notebook.cells if c.cell_type == "code" and c.source.strip())

    for old, new in zip(code_cells(previous), code_cells(current)):
        if old.source != new.source:
            break
        new.outputs = old.outputs
        new.execution_count = old.execution_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any notebook is stale.")
    args = parser.parse_args()
    for script in sorted(EXAMPLES.glob("*.py")):
        if not script.read_text().startswith("# %% [markdown]"):
            continue
        path = script.with_suffix(".ipynb")
        content = render(script)
        if args.check:
            if not path.exists() or sources(nb.read(path, as_version=4)) != sources(
                nb.reads(content, as_version=4)
            ):
                raise SystemExit(f"Run python scripts/build_notebooks.py to update {path.name}")
        else:
            if path.exists():
                previous = nb.read(path, as_version=4)
                current = nb.reads(content, as_version=4)
                if sources(previous) == sources(current):
                    continue
                keep_outputs(previous, current)
                content = nb.writes(current) + "\n"
            path.write_text(content)


if __name__ == "__main__":
    main()
