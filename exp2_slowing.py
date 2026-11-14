"""Experiment 2: critical slowing down near the lower fold (Prop. 6.3): mu_c = kappa*g' + O(g'^2), kappa = 2E/E[S^2]."""
import json, numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qsim import *
plt.rcParams.update({"font.size": 11, "font.family": "serif", "axes.grid": True, "grid.alpha": .3})
G = 20.0
rm, rp = fold_points(G)
gp_of_rho = lambda r: r*dphi(r, G)/phi(r, G) - 1.0           # g'(rho*) at an equilibrium
targets = [-0.2, -0.1, -0.05, -0.02, -0.01]
rows = []
for fam in FAMILIES:
    alpha, T = ph_family(fam); E, E2, cv2 = ph_moments(alpha, T); kappa = 2*E/E2; m = len(alpha)
    for gp in targets:
        rs = brentq(lambda r: gp_of_rho(r) - gp, 1e-3, rm - 1e-12, xtol=1e-15)
        a = A(rs, G); J, s = jacobian_x(alpha, T, G, a, rs)
        ev = np.linalg.eigvals(J); mu_exact = ev.real.max()
        # time domain: full interior fluid ODE, perturb phase-1 occupancy by 1e-6, fit the late decay of rho-rho*
        xs = (a/E)*phi(rs, G)*(alpha @ np.linalg.inv(-T))
        lam = a/E
        def rhs(t, x): 
            rho = x.sum(); return (lam*phi(rho, G))*alpha + x @ T
        tend = 8.0/abs(mu_exact)
        y0 = xs.copy(); y0[0] += 1e-6
        sol = solve_ivp(rhs, [0, tend], y0, method="DOP853", rtol=1e-13, atol=1e-20, dense_output=True)
        tt = np.linspace(0.35*tend, tend, 400); dev = np.abs(sol.sol(tt).sum(axis=0) - rs)
        mu_td = np.polyfit(tt, np.log(dev), 1)[0]
        rows.append(dict(family=fam, E2=E2, cv2=cv2, kappa=kappa, gprime=gp, rho_star=rs, a=a, mu_exact=float(mu_exact), mu_td=float(mu_td),
                         ratio_exact=float(mu_exact/(kappa*gp)), ratio_td=float(mu_td/(kappa*gp))))
        print("%-12s CV2=%.3f kappa=%.4f g'=%+.2f rho*=%.4f  mu(eig)=%+.5f  mu(time)=%+.5f  kappa*g'=%+.5f  ratio=%.4f" % (fam, cv2, kappa, gp, rs, mu_exact, mu_td, kappa*gp, mu_exact/(kappa*gp)))
json.dump(rows, open("../results/exp2.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
cols = {"Erlang-4": "tab:green", "Exponential": "tab:blue", "Coxian-2": "tab:orange", "Hyperexp-2": "tab:red"}
gg = np.linspace(0.0, 0.22, 50)
for fam in FAMILIES:
    rr = [r for r in rows if r["family"] == fam]; k = rr[0]["kappa"]
    ax[0].plot(gg, k*gg, '-', color=cols[fam], lw=1.2)
    ax[0].plot([-r["gprime"] for r in rr], [-r["mu_exact"] for r in rr], 'o', color=cols[fam], label="%s ($\\kappa=%.2f$)" % (fam, k))
    ax[0].plot([-r["gprime"] for r in rr], [-r["mu_td"] for r in rr], 'x', color='k', ms=6)
ax[0].set_xlabel(r"$|g'(\rho^\ast)|$ (distance to the fold)"); ax[0].set_ylabel(r"relaxation rate $|\mu_c|$"); ax[0].set_title(r"(a) Slowest eigenvalue vs $\kappa|g'|$ (lines)")
ax[0].legend(fontsize=9, loc="upper left")
for fam in FAMILIES:
    rr = [r for r in rows if r["family"] == fam]
    ax[1].plot([-r["gprime"] for r in rr], [r["ratio_exact"] for r in rr], 'o-', color=cols[fam], label=fam)
ax[1].axhline(1, color='k', ls='--', lw=1); ax[1].set_xlabel(r"$|g'(\rho^\ast)|$"); ax[1].set_ylabel(r"$\mu_c/(\kappa g')$"); ax[1].set_title("(b) Ratio to the asymptotic prediction"); ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig("../figs/fig3_slowing.pdf"); fig.savefig("../figs/fig3_slowing.png", dpi=150)
