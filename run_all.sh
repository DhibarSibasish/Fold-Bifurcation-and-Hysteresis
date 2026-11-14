#!/usr/bin/env bash
# Reproduces every number, table and figure of the numerical section (about 10 minutes on one CPU core).
set -e
cd "$(dirname "$0")"
python3 exp0_fold_structure.py     # closed-form fold structure        -> results/fold_table.json, figs/fig1
python3 exp1_fluid_limit.py        # CTMC vs fluid, CLT, saturation    -> results/exp1.json,       figs/fig2
python3 exp2_slowing.py            # critical slowing down             -> results/exp2.json,       figs/fig3
python3 exp3_sweeps.py             # hysteresis sweeps (fluid + CTMC)  -> results/exp3.json,       figs/fig4, fig5
python3 gen_section7.py            # tables and text                   -> ../sec_numerics_revised.tex
