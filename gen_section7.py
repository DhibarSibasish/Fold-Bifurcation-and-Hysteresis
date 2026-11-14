"""Generate sec_numerics_revised.tex from results/*.json (every number in the section comes from the data)."""
import json, numpy as np
R = "../results/"
e1 = json.load(open(R+"exp1.json")); e2 = json.load(open(R+"exp2.json")); e3 = json.load(open(R+"exp3.json")); f0 = json.load(open(R+"fold_table.json"))
from qsim import FAMILIES, ph_family, ph_moments
f4 = lambda x: "%.4f" % x
f5 = lambda x: "%.5f" % x
def pm(x, s, d=4): return ("%." + str(d) + "f $\\pm$ %." + str(d) + "f") % (x, s)

# ---- Table: service laws
rows = ""
desc = {"Erlang-4": "Erlang-4, rate 4 per phase", "Exponential": "Exponential, rate 1", "Coxian-2": "Coxian-2, $\\mu_1=2,\\ \\mu_2=\\tfrac12,\\ p=\\tfrac14$", "Hyperexp-2": "Hyperexp-2, $\\boldsymbol\\alpha=(0.9,0.1)$, rates $(1.8,0.2)$"}
for fam in FAMILIES:
    a, T = ph_family(fam); E, E2, cv2 = ph_moments(a, T)
    rows += "%s & %d & %.3f & %.3f & %.3f & %.3f \\\\\n" % (desc[fam], len(a), E, E2, cv2, 2*E/E2)
TAB_LAWS = rows

# ---- Table: fold structure
rows = ""
for r in f0["rows"]:
    rows += "%g & %s & %s & %s & %s & %s & %s & %s \\\\\n" % (r["gamma"], f4(r["rho_minus"]), f4(r["rho_plus"]), f4(r["a_lower"]), f4(r["a_upper"]), f4(r["Abar"]), f4(r["width"]), "overload" if r["sat"] else "interior")
TAB_FOLD = rows

# ---- Table: convergence
rows = ""
for r in e1["transient"]["rows"]:
    rows += "%d & %d & %.3f & %s & %s \\\\\n" % (r["c"], r["reps"], r["escaped"], pm(r["sup_mean"], r["sup_se"]), f4(r["bias_sup"]))
TAB_CONV = rows
slope = e1["transient"]["slope"]

# ---- Table: saturation
rows = ""
for r in e1["saturation"]["rows"]:
    rows += "%d & %d & %.2f & %s & %s \\\\\n" % (r["c"], r["reps"], r["frac_saturated"], pm(r["slope"], r["se"]), f4(r["rho_mean"]))
TAB_SAT = rows
pred_slope = e1["saturation"]["pred_slope"]; fl_slope = e1["saturation"]["fluid_slope"]

# ---- Table: equilibria across laws
eq = e1["equilibria"]; rows = ""; zeq = []
pred05 = [x for x in eq if x["a"] == 0.05][0]["pred"]; pred10 = [x for x in eq if x["a"] == 0.10][0]["pred"]
for fam in FAMILIES:
    x5 = [x for x in eq if x["a"] == 0.05 and x["family"] == fam][0]; x10 = [x for x in eq if x["a"] == 0.10 and x["family"] == fam][0]
    zeq += [abs(x5["emp"]-x5["pred"])/x5["se"], abs(x10["emp"]-x10["pred"])/x10["se"]]
    rows += "%s & %s & %s \\\\\n" % (fam, pm(x5["emp"], x5["se"], 5), pm(x10["emp"], x10["se"], 5))
TAB_EQ = rows
maxdev_eq = max(abs(x["emp"]-x["pred"]) for x in eq)

# ---- Table: CLT variance
clt = e1["clt"]; rows = ""; zc = []
pred_var = clt[0]["pred"]; rho_s = clt[0]["rho_star"]
for fam in FAMILIES:
    c1 = [x for x in clt if x["family"] == fam and x["c"] == 1600][0]; c2 = [x for x in clt if x["family"] == fam and x["c"] == 6400][0]
    zc += [abs(c1["emp"]-c1["pred"])/c1["se"], abs(c2["emp"]-c2["pred"])/c2["se"]]
    rows += "%s & %s & %s \\\\\n" % (fam, pm(c1["emp"], c1["se"]), pm(c2["emp"], c2["se"]))
TAB_CLT = rows
print("max z (equilibria) = %.2f, max z (CLT) = %.2f, max |dev| equilibria = %.5f" % (max(zeq), max(zc), maxdev_eq))

# ---- Table: slowing down
rows = ""; maxtd = max(abs(r["mu_td"]-r["mu_exact"]) for r in e2)
for fam in FAMILIES:
    rr = [r for r in e2 if r["family"] == fam]
    r1 = [r for r in rr if abs(r["gprime"]+0.10) < 1e-9][0]; r2 = [r for r in rr if abs(r["gprime"]+0.01) < 1e-9][0]; r3 = [r for r in rr if abs(r["gprime"]+0.20) < 1e-9][0]
    rows += "%s & %.3f & %.3f & %.3f & %.4f & %.4f & %.4f \\\\\n" % (fam, rr[0]["cv2"], rr[0]["E2"], rr[0]["kappa"], r3["ratio_exact"], r1["ratio_exact"], r2["ratio_exact"])
TAB_SLOW = rows

# ---- Table: sweeps (interior regime)
A = e3["A"]; rows = ""
fmtlag = lambda v: "--" if not np.isfinite(v) else "%.2f" % (v*1e4)
fmtc = lambda v: "--" if not np.isfinite(v) else "%.3f" % v
for fam in FAMILIES:
    rr = {x["Th"]: x for x in A["rows"] if x["family"] == fam}; ex = A["exponents"][fam]
    rows += "%s & %.3f & %.2f / %.2f & %s & %s & %s & %s \\\\\n" % (fam, rr[500]["kappa"], ex[0], ex[1], fmtlag(rr[2000]["lag_up"]), fmtlag(rr[32000]["lag_up"]), fmtc(rr[2000]["collapse_up"]), fmtc(rr[32000]["collapse_up"]))
TAB_SWEEP = rows

# ---- Table: overload regime (fluid)
B = e3["B"]; rows = ""
for x in B["rows"]:
    rows += "%s & %d & %s & %s & %s & %.1f \\\\\n" % (x["family"], x["Th"], f5(x["a_up"]), f5(x["a_dn"]), f5(x["a_dn_pred"]), x["qmax"])
TAB_OVER = rows
ode_ref = [x for x in B["rows"] if x["family"] == "Exponential" and x["Th"] == 1600][0]
# ---- Table: CTMC thresholds
rows = ""
for x in e3["C"]["rows"]:
    rows += "%d & %d & %s & %s \\\\\n" % (x["c"], x["reps"], pm(x["a_up_mean"], x["a_up_sd"], 5), pm(x["a_dn_mean"], x["a_dn_sd"], 5))
TAB_CTMC = rows

rowA = {r["gamma"]: r for r in f0["rows"]}
vals = dict(
    GAMMA1="%.3f" % f0["gamma1"], SLOPE="%.3f" % abs(slope), PREDVAR="%.4f" % pred_var, RHOS="%.5f" % rho_s,
    SE_PRED="%.4f" % (rho_s / pred_var), PREDSLOPE="%.4f" % pred_slope, FLSLOPE="%.4f" % fl_slope,
    PRED05="%.5f" % pred05, PRED10="%.5f" % pred10, MAXZC="%.1f" % max(zc), MAXZE="%.1f" % max(zeq), MAXDEV="%.4f" % maxdev_eq, MAXTD=(lambda m,e:"$%s\\times10^{%d}$"%(m,int(e)))(*("%.1e" % maxtd).split("e")),
    A9STAR=f5(A["a_star"]), A9LOW=f5(A["a_lower"]), A9BAR=f5(A["Abar"]), A20STAR=f5(B["a_star"]), A20LOW=f5(B["a_lower"]), A20BAR=f5(B["Abar"]),
    ODE_UP=f5(ode_ref["a_up"]), ODE_DN=f5(ode_ref["a_dn"]), W60=f4(rowA[60.0]["width"]), W100=f4(rowA[100.0]["width"]),
    ESC="%.0f" % (100*e1["transient"]["rows"][0]["escaped"]), SAT100="%d" % round(100*(1-e1["saturation"]["rows"][0]["frac_saturated"])),
)
tpl = open("section7_template.tex").read()
for k, v in vals.items(): tpl = tpl.replace("@@%s@@" % k, v)
for k, v in dict(TAB_LAWS=TAB_LAWS, TAB_FOLD=TAB_FOLD, TAB_CONV=TAB_CONV, TAB_SAT=TAB_SAT, TAB_EQ=TAB_EQ, TAB_CLT=TAB_CLT, TAB_SLOW=TAB_SLOW, TAB_SWEEP=TAB_SWEEP, TAB_OVER=TAB_OVER, TAB_CTMC=TAB_CTMC).items():
    tpl = tpl.replace("@@%s@@" % k, v.rstrip("\n"))
assert "@@" not in tpl, [l for l in tpl.split("\n") if "@@" in l]
open("../sec_numerics_revised.tex", "w").write(tpl); print("written; %d lines" % tpl.count("\n"))
