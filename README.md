# Quantum Gradient Descent for Combinatorial Optimization

This repository contains the paper, source code, experiment scripts, tests, figures, and machine-readable results for the project **Quantum Gradient Descent for Combinatorial Optimization**.

## Repository layout

- `paper/main.tex` and `paper/main.pdf`: English manuscript and compiled PDF.
- `src/qgd_mis/`: tested MIS encoding, exact enumeration, legacy QGD update, fixed graph fixtures, and R001 entry point.
- `experiments/`: standalone scripts used for the paper experiments.
- `tests/`: unit and regression tests.
- `results/raw/`: JSON records and generated figures from the experiment scripts.

## Environment

Python 3.11 is recommended. Install the listed packages with:

```powershell
python -m pip install -r requirements-reproduction.txt
```

The quantum algorithms in this project are evaluated with simulated quantum states and the existing MindQuantum/PyTorch stack. No cloud quantum service is required.

## Run the complete verification flow

From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m qgd_mis.run_r001
python -m pytest -q
python experiments/reproduce_tex_experiments.py
python experiments/run_sparse_valid_comparison.py
python experiments/run_notebook_exact_convergence.py
python experiments/run_noise_experiments.py
python experiments/run_mis_statistics.py
python experiments/run_baseline_statistics.py
python experiments/run_extensions.py
python experiments/run_qgd_extensions.py
```


## Paper-aligned experiment order

1. `qgd_mis.run_r001`: exact MIS encoding sanity checks.
2. `reproduce_tex_experiments.py`: dense validation and sparse QGD/baseline records.
3. `run_sparse_valid_comparison.py`: Top-12 valid MIS counts for depths `p=1,...,11`.
4. `run_notebook_exact_convergence.py`: convergence curves with the notebook settings.
5. `run_noise_experiments.py`: clean, Gaussian, uniform, and operator perturbation records.
6. `run_mis_statistics.py`: multi-size and multi-seed MIS statistics.
7. `run_baseline_statistics.py`: the 108 QAOA/PFS baseline records reported in the paper.
8. `run_extensions.py`: exact network maximum-flow and 0-1 knapsack checks.
9. `run_qgd_extensions.py`: QGD network-cut and 0-1 knapsack runs from the original notebook settings.

## Compile the paper

A local MiKTeX installation is required. From `paper/`, run:

```powershell
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The compiled PDF is `paper/main.pdf`.


Only the modular scripts under `src/` and `experiments/` are included in the release. They are the standalone entry points for the manuscript.
