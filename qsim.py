"""
qsim.py -- shared library for the numerical study of the phase-type multi-server
retrial queue with congestion feedback (model of Sections 4-6).

Model (per server scaling):  arrivals ~ Poisson(c*lam*phi(rho)), admitted iff an idle
server exists, otherwise they join an orbit; each orbit customer retries at rate xi and
succeeds iff a server is idle.  Service ~ PH(alpha, T).  phi(rho)=1+gamma*rho^2/(1+rho^2).
"""
import numpy as np
import numba as nb
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov

XI = 1.0   # retrial rate used throughout

# ----------------------------------------------------------------- phase-type families (all E[S]=1)
def ph_family(name):
    if name == "Exponential":
        return np.array([1.0]), np.array([[-1.0]])
    if name == "Erlang-4":
        k = 4; mu = float(k)
        T = -mu*np.eye(k) + mu*np.diag(np.ones(k-1), 1); a = np.zeros(k); a[0] = 1.0
        return a, T
    if name == "Coxian-2":                      # mu1=2, mu2=1/2, p=1/4 : E[S]=1, CV^2=2
        return np.array([1.0, 0.0]), np.array([[-2.0, 0.5], [0.0, -0.5]])
    if name == "Hyperexp-2":                    # (0.9,0.1), rates (1.8,0.2)
        return np.array([0.9, 0.1]), np.diag([-1.8, -0.2])
    raise ValueError(name)

FAMILIES = ["Erlang-4", "Exponential", "Coxian-2", "Hyperexp-2"]

def ph_moments(alpha, T):
    one = np.ones(len(alpha)); Ti = np.linalg.inv(-T)
    m1 = float(alpha @ Ti @ one); m2 = float(2*alpha @ Ti @ Ti @ one)
    return m1, m2, m2/m1**2 - 1.0            # E[S], E[S^2], CV^2

# ----------------------------------------------------------------- feedback and closed-form fold structure
def phi(r, g):  return 1.0 + g*r**2/(1.0 + r**2)
def dphi(r, g): return 2.0*g*r/(1.0 + r**2)**2
def A(r, g):    return r/phi(r, g)                      # equilibrium curve a = rho/phi(rho)
def Abar(g):    return 2.0/(2.0 + g)                    # A(1^-)

def fold_points(g):
    """rho_-, rho_+ (closed form, Theorem 6.1); requires g > 8."""
    d = np.sqrt(g*(g - 8.0))
    return np.sqrt(((g-2) - d)/(2*(g+1))), np.sqrt(((g-2) + d)/(2*(g+1)))

def equilibria(a, g):
    """all interior equilibria rho* in (0,1) of rho = a*phi(rho), by bracketing on a fine grid"""
    r = np.linspace(1e-9, 1 - 1e-9, 200001); h = a*phi(r, g) - r
    idx = np.where(h[:-1]*h[1:] < 0)[0]
    return [brentq(lambda x: a*phi(x, g) - x, r[i], r[i+1], xtol=1e-14) for i in idx]

# ----------------------------------------------------------------- fluid ODEs
def fluid_rhs_factory(alpha, T, g, lam_of_t, eps=1e-3, xi=XI):
    """full (m+1)-dim fluid ODE; indicator 1{x0>0} regularised as h=min(1,x0/eps) (Remark on saturation)"""
    m = len(alpha)
    def rhs(t, y):
        x = y[:m]; q = max(y[m], 0.0)
        rho = min(max(x.sum(), 0.0), 1.0); x0 = 1.0 - rho
        h = min(1.0, max(x0, 0.0)/eps)
        lam = lam_of_t(t); L = lam*phi(rho, g)
        dx = (L + xi*q)*h*alpha + x @ T
        dq = L*(1.0 - h) - xi*q*h
        return np.concatenate([dx, [dq]])
    return rhs

def integrate_fluid(alpha, T, g, lam_of_t, y0, t_end, t_eval, rtol=1e-9, atol=1e-12, eps=1e-3):
    rhs = fluid_rhs_factory(alpha, T, g, lam_of_t, eps)
    return solve_ivp(rhs, [0, t_end], y0, t_eval=t_eval, method="LSODA", rtol=rtol, atol=atol)

def jacobian_x(alpha, T, g, a_load, rho_star, E=1.0):
    lam = a_load/E; s = lam*dphi(rho_star, g)
    return T.T + s*np.outer(alpha, np.ones(len(alpha))), s

def clt_variance_rho(alpha, T, g, a_load, rho_star, E=1.0):
    """stationary variance of rho in sqrt(c)(rho^c-rho*) from the Lyapunov equation J X + X J^T + G = 0"""
    m = len(alpha); lam = a_load/E
    x = lam*phi(rho_star, g)*(alpha @ np.linalg.inv(-T))
    J, _ = jacobian_x(alpha, T, g, a_load, rho_star, E)
    tvec = -T.sum(axis=1)
    G = np.zeros((m, m))
    for j in range(m):
        e = np.zeros(m); e[j] = 1.0
        G += lam*phi(rho_star, g)*alpha[j]*np.outer(e, e)         # admitted arrivals
        G += x[j]*tvec[j]*np.outer(e, e)                           # completions
        for k in range(m):
            if k != j:
                d = np.zeros(m); d[k] += 1; d[j] -= 1
                G += x[j]*T[j, k]*np.outer(d, d)                   # phase transitions
    X = solve_continuous_lyapunov(J, -G)
    one = np.ones(m)
    return float(one @ X @ one)

# ----------------------------------------------------------------- Gillespie simulator of the actual CTMC
@nb.njit(cache=True)
def _pick(cum, u):
    for i in range(cum.shape[0]):
        if u < cum[i]:
            return i
    return cum.shape[0] - 1

@nb.njit(cache=True)
def gillespie(c, alpha_cum, outrate, dest_cum, g, xi, lam_lo, lam_hi, Th, rho0, t_end, dt_s, seed):
    """
    state: n[j] servers in phase j, Q orbit size.  lambda(t) = lam_lo if Th<=0 else triangular sweep
    lam_lo -> lam_hi -> lam_lo with half-period Th.  Returns samples of (t, lambda, rho, q) every dt_s.
    """
    np.random.seed(seed)
    m = alpha_cum.shape[0]
    n = np.zeros(m, dtype=np.int64)
    n_init = int(rho0*c)
    for _ in range(n_init):
        n[_pick(alpha_cum, np.random.random())] += 1
    Q = 0
    ns = int(t_end/dt_s) + 1
    out = np.zeros((ns, 4))
    t = 0.0; k = 0
    while t < t_end:
        busy = 0
        for j in range(m):
            busy += n[j]
        rho = busy/c
        if Th <= 0.0:
            lam = lam_lo
        else:
            tt = t % (2*Th)
            lam = lam_lo + (lam_hi - lam_lo)*(tt/Th if tt <= Th else 2.0 - tt/Th)
        ra = c*lam*(1.0 + g*rho*rho/(1.0 + rho*rho))
        rr = xi*Q if busy < c else 0.0
        rj = 0.0
        for j in range(m):
            rj += n[j]*outrate[j]
        tot = ra + rr + rj
        dt = -np.log(np.random.random())/tot
        while k < ns and k*dt_s < t + dt:
            out[k, 0] = k*dt_s; out[k, 1] = lam; out[k, 2] = rho; out[k, 3] = Q/c
            k += 1
        t += dt
        u = np.random.random()*tot
        if u < ra:
            if busy < c:
                n[_pick(alpha_cum, np.random.random())] += 1
            else:
                Q += 1
        elif u < ra + rr:
            n[_pick(alpha_cum, np.random.random())] += 1
            Q -= 1
        else:
            v = (u - ra - rr)
            j = 0; acc = n[0]*outrate[0]
            while v >= acc and j < m - 1:
                j += 1; acc += n[j]*outrate[j]
            d = _pick(dest_cum[j], np.random.random())
            n[j] -= 1
            if d < m:
                n[d] += 1
    return out

def prep_ph(alpha, T):
    m = len(alpha); out = -np.diag(T)
    dest = np.zeros((m, m + 1))
    for j in range(m):
        for k in range(m):
            if k != j: dest[j, k] = T[j, k]/out[j]
        dest[j, m] = (-T[j].sum())/out[j]
    return np.cumsum(alpha), out.copy(), np.cumsum(dest, axis=1)

def simulate(family, c, g, lam_lo, lam_hi=0.0, Th=0.0, rho0=0.0, t_end=100.0, dt_s=0.5, seed=1, xi=XI):
    alpha, T = ph_family(family)
    ac, outr, dc = prep_ph(alpha, T)
    return gillespie(int(c), ac, outr, dc, float(g), float(xi), float(lam_lo), float(lam_hi),
                     float(Th), float(rho0), float(t_end), float(dt_s), int(seed))
