# Fluid limits, folds and hysteresis in a phase-type multi-server retrial queue

Code and raw results for the numerical study in the paper

> S. Dhibar, *Nonlinear dynamics of phase-type multi-server queues* (revised version, Journal of Computational and Applied Mathematics, manuscript ELSCAM-D-26-03092).

The study tests the theory of the paper against the exact Markov chain. It covers the closed-form fold structure, the fluid limit and its convergence rate, the service-law (in)sensitivity of equilibria and fluctuations, critical slowing down, slow sweeps, and the overload regime with backlog memory.

## Model

* `c` identical servers; service time `PH(alpha, T)` with all phases transient.
* External arrivals form a Poisson stream of total rate `c * lambda * phi(rho, q)`, where `rho` is the busy fraction and `q = Q/c` the orbit size per server.
* A customer is admitted if and only if at least one server is idle; otherwise it joins the retrial orbit. Each orbit customer retries at rate `xi`, and a retry succeeds if and only if a server is idle.
* Herding feedback: `phi(rho) = 1 + gamma * rho^2 / (1 + rho^2)`.
* Conventions in all experiments: `E[S] = 1` (so the baseline load is `a = lambda`) and `xi = 1`.

## Repository layout

```
code/
  qsim.py                  model library (PH laws, fold closed forms, fluid ODE, Lyapunov variance, Gillespie simulator)
  exp0_fold_structure.py   closed-form fold structure
  exp1_fluid_limit.py      CTMC vs fluid limit, saturated regime, equilibria, variance
  exp2_slowing.py          critical slowing down
  exp3_sweeps.py           slow sweeps (interior and overload regimes), fluid ODE and CTMC
  gen_section7.py          fills the LaTeX template from results/*.json
  section7_template.tex    text of the numerical section with placeholders
  run_all.sh               runs everything in order
  requirements.txt
results/                   raw results (JSON); every number in the paper comes from here
figs/                      figures (PDF for LaTeX, PNG for preview)
sec_numerics_revised.tex   generated LaTeX of the numerical section
```

## Installation

Python 3.10 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
```

Tested with Python 3.12, NumPy 2.4, SciPy 1.17, Numba 0.68 and Matplotlib 3.10.

## Reproducing the results

```bash
bash code/run_all.sh
```

The full run takes about ten minutes on one CPU core. It executes, in order:

| script | writes | paper |
|---|---|---|
| `exp0_fold_structure.py` | `results/fold_table.json`, `figs/fig1_*` | Table 2, Figure 1 |
| `exp1_fluid_limit.py` | `results/exp1.json`, `figs/fig2_*` | Tables 3-6, Figure 2 |
| `exp2_slowing.py` | `results/exp2.json`, `figs/fig3_*` | Table 7, Figure 3 |
| `exp3_sweeps.py` | `results/exp3.json`, `figs/fig4_*`, `figs/fig5_*` | Tables 8-10, Figures 4-5 |
| `gen_section7.py` | `sec_numerics_revised.tex` | Section 7 (text and Tables 1-10) |

To regenerate only the LaTeX section from the stored results (seconds, no simulation):

```bash
cd code && python3 gen_section7.py
```

Run the scripts from inside `code/`, since output paths are relative (`../results`, `../figs`).

## Reproducibility notes

* Seeds are fixed. Replica `r` at size `c` uses a seed determined by `(c, r)`, so results are reproducible bit for bit on the same software versions.
* Markov chains are simulated exactly with the direct (Gillespie) method, compiled with Numba.
* Fluid ODEs: LSODA with relative tolerance `1e-9` to `1e-10` and absolute tolerance `1e-12` to `1e-13`; the decay fits in `exp2_slowing.py` use DOP853 with relative tolerance `1e-13`.
* In the saturated regime the indicator `1{x0 > 0}` is regularised as `min(1, x0 / eps)` with `eps = 1e-3`.
* Replica counts for the large-`c` runs are modest (see the table captions of the paper); standard errors are reported wherever a mean over replicas is quoted.

## Scope and limitations

The fluid limit is proved away from the saturation boundary `x0 = 0`. The saturated (overload) regime and the backlog formula for the recovery load are treated by a formal sliding-mode argument and are supported only numerically, by the experiments in `exp1_fluid_limit.py` and `exp3_sweeps.py`.

## Citation

If you use this code, please cite the paper. A Zenodo DOI can be attached to a tagged release of this repository, and the paper's data availability statement should point to it.

## License

MIT (see `LICENSE`). Change this if your institution requires another license.
