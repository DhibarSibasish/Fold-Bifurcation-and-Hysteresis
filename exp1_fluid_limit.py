"""Experiment 1: validation of the fluid limit against the Markov chain (Theorem 5.1, Prop 5.2, Rem 5.3)."""
import json, time, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qsim import *
plt.rcParams.update({"font.size": 11, "font.family": "serif", "axes.grid": True, "grid.alpha": .3})
res = {}
G = 20.0
t0 = time.time()

# ---------- (a) transient convergence in c.  gamma=20, a=lambda=0.10, Coxian-2, start empty.
fam = "Coxian-2"; alpha, T = ph_family(fam); a = 0.10; Tend = 40.0; dts = 0.5
tgrid = np.arange(0, Tend + dts/2, dts)
sol = integrate_fluid(alpha, T, G, lambda t: a, np.r_[np.zeros(len(alpha)), 0.0], Tend, tgrid)
rho_fl = sol.y[:len(alpha)].sum(axis=0)
rho_star = equilibria(a, G)[0]
cs = [100, 400, 1600, 6400, 25600, 102400]; reps = [400, 200, 100, 50, 30, 20]
rows = []; example = {}
for c, R in zip(cs, reps):
    sup, paths, esc = [], [], 0
    for r in range(R):
        o = simulate(fam, c, G, a, rho0=0.0, t_end=Tend, dt_s=dts, seed=1000*c % 99991 + r)
        n = min(len(o), len(tgrid)); rho = o[:n, 2]
        if rho.max() > 0.6: esc += 1; continue            # noise-induced escape over the unstable equilibrium rho=0.5
        paths.append(rho); sup.append(np.max(np.abs(rho - rho_fl[:n])))
        if r == 0: example[c] = o[:n]
    P = np.array(paths)
    rows.append(dict(c=c, reps=R, escaped=esc/R, sup_mean=float(np.mean(sup)), sup_se=float(np.std(sup, ddof=1)/np.sqrt(len(sup))),
                     bias_sup=float(np.max(np.abs(P.mean(axis=0) - rho_fl[:P.shape[1]])))))
    print("c=%6d  esc=%.3f  E sup|rho^c-rho|=%.4f +- %.4f   sup|mean path - fluid|=%.4f" % (c, rows[-1]["escaped"], rows[-1]["sup_mean"], rows[-1]["sup_se"], rows[-1]["bias_sup"]))
lc = np.log([r["c"] for r in rows[1:]]); ls = np.log([r["sup_mean"] for r in rows[1:]])
slope = np.polyfit(lc, ls, 1)[0]
print("log-log slope of E sup error vs c (c>=400): %.3f" % slope)
res["transient"] = dict(rows=rows, slope=float(slope), rho_star=rho_star, gamma=G, a=a, family=fam)

# ---------- (b) CLT: stationary variance of rho, a=0.05 (single stable branch), several service laws.
a2 = 0.05; clt = []
for fam in FAMILIES:
    alpha, T = ph_family(fam); rs = equilibria(a2, G)[0]
    pred = clt_variance_rho(alpha, T, G, a2, rs)
    for c, R in [(1600, 8), (6400, 8)]:
        v = []
        for r in range(R):
            o = simulate(fam, c, G, a2, rho0=rs, t_end=3000.0, dt_s=1.0, seed=777 + r)
            rho = o[50:, 2]; v.append(c*np.var(rho, ddof=1))
        clt.append(dict(family=fam, c=c, pred=pred, emp=float(np.mean(v)), se=float(np.std(v, ddof=1)/np.sqrt(R)), rho_star=rs))
        print("CLT %-12s c=%5d  predicted c*Var(rho)=%.4f   empirical=%.4f +- %.4f" % (fam, c, pred, clt[-1]["emp"], clt[-1]["se"]))
res["clt"] = clt

# ---------- (c) saturation: gamma=20, a=0.10 from a high start; orbit growth rate vs lambda*phi(1)-1/E[S]
fam = "Coxian-2"; alpha, T = ph_family(fam); a = 0.10
pred_slope = a*phi(1.0, G) - 1.0
sat = []
for c, R in [(100, 40), (400, 40), (1600, 20), (6400, 20)]:
    sl, rb = [], []
    for r in range(R):
        o = simulate(fam, c, G, a, rho0=1.0, t_end=150.0, dt_s=0.5, seed=4242 + r)
        m = (o[:, 0] >= 80) & (o[:, 0] <= 150)
        rb.append(o[m, 2].mean())
        if rb[-1] > 0.9: sl.append(np.polyfit(o[m, 0], o[m, 3], 1)[0])      # replicas that remained saturated
    sat.append(dict(c=c, reps=R, frac_saturated=len(sl)/R, slope=float(np.mean(sl)), se=float(np.std(sl, ddof=1)/np.sqrt(len(sl))) if len(sl) > 1 else float('nan'),
                    rho_mean=float(np.mean([x for x in rb if x > 0.9]))))
    print("saturation c=%5d  fraction saturated %.2f  orbit growth %.4f +- %.4f (pred %.4f)  mean rho=%.4f" % (c, sat[-1]["frac_saturated"], sat[-1]["slope"], sat[-1]["se"], pred_slope, sat[-1]["rho_mean"]))
solh = integrate_fluid(alpha, T, G, lambda t: a, np.r_[1.0, 0.0, 0.0], 150.0, np.linspace(0, 150, 301))
qq = solh.y[-1]; msk = solh.t >= 80
res["saturation"] = dict(rows=sat, pred_slope=pred_slope, fluid_slope=float(np.polyfit(solh.t[msk], qq[msk], 1)[0]))
print("regularised fluid ODE orbit slope:", res["saturation"]["fluid_slope"])

# ---------- (d) equilibria across service laws (same mean): CTMC at c=25600 vs predicted rho*
eq = []
for a_ in [0.05, 0.10]:
    rs = equilibria(a_, G)[0]
    for fam in FAMILIES:
        m_ = []
        for r in range(6):
            o = simulate(fam, 25600, G, a_, rho0=rs, t_end=150.0, dt_s=0.5, seed=99 + r)
            m_.append(o[o[:, 0] >= 40, 2].mean())
        eq.append(dict(a=a_, family=fam, pred=rs, emp=float(np.mean(m_)), se=float(np.std(m_, ddof=1)/np.sqrt(6))))
        print("equilibrium a=%.2f %-12s predicted rho*=%.5f  CTMC(c=25600)=%.5f +- %.5f" % (a_, fam, rs, eq[-1]["emp"], eq[-1]["se"]))
res["equilibria"] = eq
json.dump(res, open("../results/exp1.json", "w"), indent=1)

# ---------- Figure 2
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ax[0].plot(tgrid, rho_fl, 'k', lw=2.2, label="fluid ODE")
for c, col in [(100, 'tab:red'), (1600, 'tab:blue'), (102400, 'tab:green')]:
    o = example[c]; ax[0].plot(o[:, 0], o[:, 2], color=col, lw=1.0, alpha=.85, label="CTMC, $c=%d$" % c)
ax[0].set_xlabel("time $t$"); ax[0].set_ylabel(r"busy fraction $\rho$"); ax[0].set_title(r"(a) Transient, $\gamma=20$, $a=0.10$"); ax[0].legend(fontsize=9)
cc = np.array([r["c"] for r in rows]); ss = np.array([r["sup_mean"] for r in rows])
ax[1].loglog(cc, ss, 'o-', color='tab:blue', label=r"$E\sup_t|\rho^{(c)}-\rho|$")
ax[1].loglog(cc, ss[1]*(cc/cc[1])**-0.5, 'k--', label=r"$c^{-1/2}$")
ax[1].set_xlabel("number of servers $c$"); ax[1].set_title("(b) Convergence rate"); ax[1].legend(fontsize=9)
o = simulate("Coxian-2", 1600, G, 0.10, rho0=1.0, t_end=150.0, dt_s=0.5, seed=4242)
ax[2].plot(o[:, 0], o[:, 3], 'tab:blue', lw=1.4, label="CTMC, $c=1600$")
ax[2].plot(solh.t, qq, 'k--', lw=1.6, label="fluid (regularised)")
tt = np.array([0, 150]); ax[2].plot(tt, qq[np.searchsorted(solh.t, 80)] + pred_slope*(tt - 80), 'r:', lw=1.4, label=r"slope $\lambda\varphi(1)-1/E[S]$")
ax[2].set_xlabel("time $t$"); ax[2].set_ylabel(r"orbit per server $q$"); ax[2].set_title("(c) Saturated state"); ax[2].legend(fontsize=9)
fig.tight_layout(); fig.savefig("../figs/fig2_fluid_limit.pdf"); fig.savefig("../figs/fig2_fluid_limit.png", dpi=150)
print("done in %.0fs" % (time.time() - t0))
