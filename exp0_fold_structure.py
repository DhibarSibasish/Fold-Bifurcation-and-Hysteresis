"""Experiment 0: closed-form fold structure (Theorem 6.1) -> Table 1 and Figure 1."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from qsim import *
plt.rcParams.update({"font.size": 11, "font.family": "serif", "axes.grid": True, "grid.alpha": .3})

rows = []
for g in [8.5, 9.0, 9.5, 10.0, 20.0, 60.0, 100.0]:
    rm, rp = fold_points(g)
    astar, alow = A(rm, g), A(rp, g)
    rows.append(dict(gamma=g, rho_minus=rm, rho_plus=rp, a_upper=astar, a_lower=alow, Abar=Abar(g),
                     width=astar-alow, sat=bool(astar > Abar(g))))
g1 = brentq(lambda g: A(fold_points(g)[0], g) - Abar(g), 8.0001, 12.0)
json.dump(dict(rows=rows, gamma1=g1, rho_c=1/np.sqrt(3), a_c=1/(3*np.sqrt(3))), open("../results/fold_table.json", "w"), indent=1)
print("gamma_1 =", g1)
for r in rows: print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

# --- consistency check of the closed forms against brute-force root finding on A'(rho)
h = 1e-7
for g in [9.0, 20.0, 100.0]:
    rm, rp = fold_points(g)
    d = lambda r: (A(r+h, g) - A(r-h, g))/(2*h)
    print("check g=%g: A'(rho_-)=%.2e  A'(rho_+)=%.2e" % (g, d(rm), d(rp)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
r = np.linspace(1e-4, 0.9999, 4000)
for g, st, col in [(0, '-', 'tab:blue'), (5, '--', 'tab:orange'), (8, ':', 'tab:green'), (9.5, '-.', 'tab:purple'), (20, '-', 'tab:red')]:
    lab = r"$\gamma=%g$" % g + (r" ($=\gamma_c$)" if g == 8 else "")
    ax[0].plot(A(r, g), r, st, color=col, lw=2, label=lab)
ax[0].set_xlim(0, 0.35); ax[0].set_ylim(0, 1)
ax[0].set_xlabel(r"baseline load $a=\lambda E[S]$"); ax[0].set_ylabel(r"equilibrium busy fraction $\rho^\ast$")
ax[0].set_title("(a) Equilibrium curve $a=A(\\rho)$"); ax[0].legend(fontsize=9, loc="lower right")
rr = np.linspace(0.02, 0.98, 4000); gg = (1+rr**2)**2/(rr**2*(1-rr**2))
ax[1].plot(rr, gg, color='tab:purple', lw=2); ax[1].set_ylim(0, 60)
ax[1].plot([1/np.sqrt(3)], [8], 'ko'); ax[1].axhline(8, color='gray', ls='--', lw=1); ax[1].axvline(1/np.sqrt(3), color='gray', ls='--', lw=1)
ax[1].annotate(r"$(\rho_c,\gamma_c)=(1/\sqrt{3},\,8)$", (1/np.sqrt(3), 8), (0.62, 16), fontsize=10)
ax[1].set_xlabel(r"$\rho$"); ax[1].set_ylabel(r"fold locus $\gamma(\rho)$"); ax[1].set_title("(b) Fold locus $\\gamma(\\rho)$")
fig.tight_layout(); fig.savefig("../figs/fig1_fold_structure.pdf"); fig.savefig("../figs/fig1_fold_structure.png", dpi=150)
