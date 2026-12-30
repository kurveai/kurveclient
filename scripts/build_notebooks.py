"""Build Jupyter notebooks from the examples' Python percent cells."""

import argparse
from pathlib import Path

import nbformat as nb

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SETUP = """## Run this example

**Google Colab** · Use a fresh runtime and choose **Runtime → Run all**. The first cell
installs the packages. Open the Kurve sign-in link, enter the code shown in this
notebook and select **Connect Python**. Return here to see the results.

**Jupyter** · Select a kernel with `kurveclient[examples]` installed and run all cells.

Kurve plans the graph on [demo.kurve.ai](https://demo.kurve.ai). """
LOCAL = """Your Python runtime
builds the datasets, trains the model and scores predictions. In hosted Colab that
work runs on Google's infrastructure. Only approve codes from a runtime you trust."""
HOSTED = """DuckDB builds features
in your runtime. The CSVs stay there. For hosted inference, Kurve forwards
encoded feature rows and historical labels to Modal. This example uses only
synthetic data. Only approve codes from a runtime you trust."""
COLAB = """import importlib.util
import subprocess
import sys

if "google.colab" in sys.modules:
    packages = {packages!r}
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
    packages = ["kurveclient>=0.3.0,<0.4"]
    if script.stem.startswith("relbench_"):
        packages.extend(["relbench>=3.0.1,<4", "catboost>=1.2.8,<2"])
    elif script.stem == "olist_seller_churn":
        packages.extend(["kagglehub>=0.3.5,<2", "catboost>=1.2.8,<2"])
    elif script.stem == "modal_tfm":
        packages.append("catboost>=1.2.8,<2")
    instructions = SETUP + (HOSTED if script.stem == "modal_tfm" else LOCAL)
    setup = COLAB.format(packages=packages)
    if script.stem == "relbench_stack_learners":
        requirements = (EXAMPLES.parent / "requirements-learners.txt").read_text().splitlines()
        setup += f"""

# These packages are optional for the other examples.
from packaging.requirements import Requirement

learners = {requirements!r}
missing = [s for s in learners if importlib.util.find_spec(Requirement(s).name) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])"""
    cells[1:1] = [nb.v4.new_markdown_cell(instructions), nb.v4.new_code_cell(setup)]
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
