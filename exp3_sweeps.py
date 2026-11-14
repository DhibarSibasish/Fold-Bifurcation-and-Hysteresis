"""Experiment 3: hysteresis under slow sweeps of the baseline load a=lambda*E[S] (E[S]=1 so lambda=a)."""
import json, time, numpy as np
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qsim import *
plt.rcParams.update({"font.size": 11, "font.family": "serif", "axes.grid": True, "grid.alpha": .3})
t0 = time.time(); res = {}

def tri(t, lo, hi, Th):
    tt = t % (2*Th); return lo + (hi-lo)*(tt/Th if tt <= Th else 2 - tt/Th)

def ode_sweep(fam, g, lo, hi, Th, thr, n_samp=6000):
    alpha, T = ph_family(fam); m = len(alpha)
    rs = equilibria(lo, g)[0]; x0 = (lo*phi(rs, g))*(alpha @ np.linalg.inv(-T))
    rhs = fluid_rhs_factory(alpha, T, g, lambda t: tri(t, lo, hi, Th), eps=1e-3)
    ev = lambda t, y: y[:m].sum() - thr
    sol = solve_ivp(rhs, [0, 2*Th], np.r_[x0, 0.0], method="LSODA", rtol=1e-10, atol=1e-13,
                    events=[ev], t_eval=np.linspace(0, 2*Th, n_samp))
    te = sol.t_events[0]
    up = [t for t in te if t < Th]; dn = [t for t in te if t >= Th]
    a_up = tri(up[0], lo, hi, Th) if up else np.nan
    a_dn = tri(dn[0], lo, hi, Th) if dn else np.nan
    return a_up, a_dn, sol

# ------------- Part A: clean bistability, gamma=9 (a^* < Abar: both branches interior)
gA = 9.0; rm, rp = fold_points(gA); a_hi_fold, a_lo_fold, Ab = A(rm, gA), A(rp, gA), Abar(gA)
lo, hi = 0.172, 0.1805
print("gamma=9: a_*=%.5f a^*=%.5f Abar=%.5f ; sweep [%.4f, %.4f]" % (a_lo_fold, a_hi_fold, Ab, lo, hi))
Ths = [500, 2000, 8000, 32000]; rowsA = []; loops = {}
for fam in FAMILIES:
    alpha, T = ph_family(fam); E, E2, cv2 = ph_moments(alpha, T)
    for Th in Ths:
        a_up, a_dn, sol = ode_sweep(fam, gA, lo, hi, Th, 0.6)
        r = (hi - lo)/Th
        rowsA.append(dict(family=fam, kappa=2*E/E2, Th=Th, rate=r, a_up=a_up, a_dn=a_dn, lag_up=a_up - a_hi_fold, lag_dn=a_lo_fold - a_dn))
        print("A %-12s Th=%6d rate=%.2e  a_up=%.5f (lag %.2e)  a_dn=%.5f (lag %.2e)" % (fam, Th, r, a_up, a_up - a_hi_fold, a_dn, a_lo_fold - a_dn))
        if Th == 500 and fam in ("Erlang-4", "Hyperexp-2"):
            alpha_, _ = ph_family(fam); loops[fam] = (np.array([tri(t, lo, hi, Th) for t in sol.t]), sol.y[:len(alpha_)].sum(axis=0))
# fitted exponent of the delay: lag ~ rate^p (only sweeps in which the jump occurred inside the sweep window)
fit = {}
for fam in FAMILIES:
    rr = [x for x in rowsA if x["family"] == fam and np.isfinite(x["a_up"]) and x["lag_up"] > 0 and x["lag_dn"] > 0]
    p_up = np.polyfit(np.log([x["rate"] for x in rr]), np.log([x["lag_up"] for x in rr]), 1)[0]
    p_dn = np.polyfit(np.log([x["rate"] for x in rr]), np.log([x["lag_dn"] for x in rr]), 1)[0]
    fit[fam] = (float(p_up), float(p_dn), len(rr)); print("A exponent %-12s up %.3f  down %.3f  (%d sweeps)" % (fam, p_up, p_dn, len(rr)))
# scaling collapse lag ~ (rate/kappa)^(2/3): compare lag*kappa^(2/3) with the exponential law (kappa=1)
for x in rowsA:
    ref = [y for y in rowsA if y["family"] == "Exponential" and y["Th"] == x["Th"]][0]
    x["collapse_up"] = x["lag_up"]*x["kappa"]**(2/3)/ref["lag_up"] if np.isfinite(x["a_up"]) else float("nan")
    x["collapse_dn"] = x["lag_dn"]*x["kappa"]**(2/3)/ref["lag_dn"] if np.isfinite(x["a_up"]) else float("nan")
    print("A collapse %-12s Th=%6d  lag_up*kappa^(2/3)/lag_up(Exp) = %.3f   (down: %.3f)" % (x["family"], x["Th"], x["collapse_up"], x["collapse_dn"]))
res["A"] = dict(gamma=gA, a_star=a_hi_fold, a_lower=a_lo_fold, Abar=Ab, lo=lo, hi=hi, rows=rowsA, exponents=fit)

# ------------- Part B: overload regime, gamma=20 (a^* > Abar): backlog memory
gB = 20.0; rmB, rpB = fold_points(gB); a_star, a_low, AbB = A(rmB, gB), A(rpB, gB), Abar(gB)
loB, hiB = 0.03, 0.125
rowsB = []; loopB = {}
for fam in ["Exponential", "Hyperexp-2"]:
    for Th in [400, 1600, 6400]:
        a_up, a_dn, sol = ode_sweep(fam, gB, loB, hiB, Th, 0.5, n_samp=8000)
        u_hi, u_up = hiB - AbB, a_up - AbB
        pred = AbB - np.sqrt(max(2*u_hi**2 - u_up**2, 0.0))
        rowsB.append(dict(family=fam, Th=Th, a_up=a_up, a_dn=a_dn, a_dn_pred=float(pred), qmax=float(sol.y[-1].max())))
        print("B ODE %-12s Th=%5d  a_up=%.5f (a^*=%.5f)  recovery a_dn=%.5f  backlog prediction %.5f  q_max=%.2f" % (fam, Th, a_up, a_star, a_dn, pred, sol.y[-1].max()))
        if fam == "Exponential" and Th == 1600:
            loopB["ode"] = (np.array([tri(t, loB, hiB, Th) for t in sol.t]), sol.y[0], sol.y[-1], sol.t)
res["B"] = dict(gamma=gB, a_star=a_star, a_lower=a_low, Abar=AbB, lo=loB, hi=hiB, rows=rowsB)

# ------------- Part C: Markov chain sweeps (gamma=20): noise-induced early switching
Th = 1600; rowsC = []
for c, R in [(100, 60), (400, 60), (1600, 40), (6400, 30), (25600, 15)]:
    ups, dns = [], []
    for r in range(R):
        o = simulate("Exponential", c, gB, loB, hiB, Th, rho0=0.0, t_end=2*Th, dt_s=0.5, seed=31337 + r)
        n = len(o); half = int(Th/0.5)
        iu = np.where(o[:half, 2] > 0.5)[0]
        if len(iu): ups.append(o[iu[0], 1])
        idn = np.where(o[half:, 2] < 0.5)[0]
        if len(iu) and len(idn): dns.append(o[half + idn[0], 1])
        if r == 0 and c in (400, 6400): loopB["ctmc%d" % c] = (o[:, 1].copy(), o[:, 2].copy(), o[:, 3].copy(), o[:, 0].copy())
    rowsC.append(dict(c=c, reps=R, a_up_mean=float(np.mean(ups)), a_up_sd=float(np.std(ups, ddof=1)), a_dn_mean=float(np.mean(dns)) if dns else float('nan'),
                      a_dn_sd=float(np.std(dns, ddof=1)) if len(dns) > 1 else float('nan'), n_dn=len(dns)))
    print("C CTMC c=%6d  a_up = %.5f +- %.5f   recovery a_dn = %.5f +- %.5f (n=%d)" % (c, rowsC[-1]["a_up_mean"], rowsC[-1]["a_up_sd"], rowsC[-1]["a_dn_mean"], rowsC[-1]["a_dn_sd"], len(dns)))
res["C"] = dict(Th=Th, rows=rowsC)
json.dump(res, open("../results/exp3.json", "w"), indent=1)

# ------------- Figures
cols = {"Erlang-4": "tab:green", "Exponential": "tab:blue", "Coxian-2": "tab:orange", "Hyperexp-2": "tab:red"}
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
rr = np.linspace(0.3, 0.98, 2000); ax[0].plot(A(rr, gA), rr, color='gray', lw=1.2, label="equilibrium curve")
for fam, (aa, rh) in loops.items():
    h = len(aa)//2; ax[0].plot(aa[:h], rh[:h], color=cols[fam], lw=1.8, label="%s, sweep up" % fam); ax[0].plot(aa[h:], rh[h:], color=cols[fam], lw=1.8, ls='--')
for v in (a_lo_fold, a_hi_fold): ax[0].axvline(v, color='k', ls=':', lw=1)
ax[0].set_xlim(0.1715, 0.1806); ax[0].set_ylim(0, 1); ax[0].set_xlabel(r"$a(t)$"); ax[0].set_ylabel(r"$\rho(t)$")
ax[0].set_title(r"(a) $\gamma=9$, sweep half-period $500$"); ax[0].legend(fontsize=8, loc="center left")
for fam in FAMILIES:
    rr_ = [x for x in rowsA if x["family"] == fam]
    ax[1].loglog([x["rate"] for x in rr_], [x["lag_up"] for x in rr_], 'o-', color=cols[fam], label="%s ($\\kappa=%.2f$)" % (fam, rr_[0]["kappa"]))
rate = np.array([x["rate"] for x in rowsA if x["family"] == "Exponential"]); l0 = [x["lag_up"] for x in rowsA if x["family"] == "Exponential"][0]
ax[1].loglog(rate, l0*(rate/rate[0])**(2/3), 'k--', label=r"rate$^{2/3}$")
ax[1].set_xlabel(r"sweep rate $da/dt$"); ax[1].set_ylabel(r"upward delay $a_{\rm jump}-a^\ast$"); ax[1].set_title("(b) Delay of the saddle-node passage"); ax[1].legend(fontsize=8)
ca = np.array([x["c"] for x in rowsC]); ax[2].semilogx(ca, [x["a_up_mean"] for x in rowsC], 'o-', color='tab:blue', label="CTMC (mean $\\pm$ sd)")
ax[2].errorbar(ca, [x["a_up_mean"] for x in rowsC], yerr=[x["a_up_sd"] for x in rowsC], fmt='none', ecolor='tab:blue', capsize=3)
ax[2].axhline(a_star, color='k', ls=':', label=r"fold $a^\ast$"); ode_up = [x for x in rowsB if x["family"] == "Exponential" and x["Th"] == 1600][0]["a_up"]
ax[2].axhline(ode_up, color='tab:red', ls='--', label="fluid ODE, same sweep"); ax[2].set_xlabel("number of servers $c$"); ax[2].set_ylabel(r"upward switching load $a_{\rm up}$")
ax[2].set_title(r"(c) Noise-induced early switching, $\gamma=20$"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig("../figs/fig4_sweeps.pdf"); fig.savefig("../figs/fig4_sweeps.png", dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
aa, rho, q, tt = loopB["ode"]; h = len(aa)//2
ax[0].plot(A(np.linspace(0.01, 0.999, 4000), gB), np.linspace(0.01, 0.999, 4000), color='gray', lw=1, label="equilibrium curve")
ax[0].plot(aa[:h], rho[:h], 'tab:red', lw=2, label="fluid, sweep up"); ax[0].plot(aa[h:], rho[h:], 'tab:blue', lw=2, label="fluid, sweep down")
for k, st in [("ctmc6400", ':'), ("ctmc400", '-.')]:
    if k in loopB:
        al, rh, qq_, t_ = loopB[k]; ax[0].plot(al, rh, color='k', lw=.8, ls=st, alpha=.8, label="CTMC $c=%s$" % k[4:])
for v, l in [(a_star, r"$a^\ast$"), (AbB, r"$\bar A$")]: ax[0].axvline(v, color='k', ls=':', lw=1)
ax[0].set_xlim(0.03, 0.125); ax[0].set_ylim(0, 1.02); ax[0].set_xlabel(r"$a(t)$"); ax[0].set_ylabel(r"$\rho(t)$"); ax[0].set_title(r"(a) Overload regime, $\gamma=20$: loop"); ax[0].legend(fontsize=8, loc="center right")
ax[1].plot(tt, q, 'k', lw=1.8); ax[1].set_xlabel("time $t$"); ax[1].set_ylabel(r"orbit per server $q(t)$"); ax[1].set_title("(b) Backlog accumulated during overload (fluid)")
a2 = ax[1].twinx(); a2.plot(tt, aa, 'tab:blue', lw=1, ls='--'); a2.axhline(AbB, color='gray', ls=':'); a2.set_ylabel(r"$a(t)$", color='tab:blue')
fig.tight_layout(); fig.savefig("../figs/fig5_overload.pdf"); fig.savefig("../figs/fig5_overload.png", dpi=150)
print("done %.0fs" % (time.time() - t0))
