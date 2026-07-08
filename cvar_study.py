"""
STAGE 4: CVaR risk-averse thermal-hydraulic co-optimisation of cold plates.

Two additions over the previous study:

  (1) Pumping power enters the objective, so the optimiser trades junction
      temperature against hydraulic cost rather than treating coolant as a free
      fixed budget. Because the flow field is workload-independent, pumping is a
      single deterministic design property sitting outside the risk measure.

  (2) The workload risk is measured with Conditional Value-at-Risk (CVaR), the
      expected cost in the worst (1 - alpha) probability mass of the workload
      distribution, via the Rockafellar-Uryasev formulation. This is a genuine
      risk measure that interpolates between the risk-neutral expected design
      (alpha -> 0) and the worst-case min-max design (alpha -> 1), and is the
      distinctive methodological contribution.

Objective:  minimise  CVaR_alpha[ thermal cost ]  +  lambda_pump * pumping power
Optimiser:  box-constrained projected gradient (design in [0,1]) with Heaviside
            projection continuation. Gradients come from the finite-difference
            verified adjoints in robust_coldplate.py.

Author: Ashish Gad
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from robust_coldplate import (Grid, build_filter, BC, forward_and_grad,
                              pump_and_grad, project)


# ---------------------------------------------------------------------------
# Workload scenarios and probabilities
# ---------------------------------------------------------------------------
def make_scenarios(grid, positions, q_bg=1.0, q_hot=14.0, width=0.05):
    scen = []
    for xpos in positions:
        Q = np.zeros(grid.n)
        for i in range(grid.nx):
            xf = (i + 0.5) / grid.nx
            Q[grid.eid(i, 0)] = q_bg + q_hot * np.exp(
                -0.5 * ((xf - xpos) / width)**2)
        scen.append(Q)
    return scen


# ---------------------------------------------------------------------------
# CVaR value and gradient weights (Rockafellar-Uryasev, discrete)
# ---------------------------------------------------------------------------
def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _softplus(z):
    # stable softplus: log(1+exp(z))
    return np.where(z > 30.0, z, np.log1p(np.exp(np.minimum(z, 30.0))))


def cvar_hard(Js, w, alpha):
    """Exact discrete CVaR (used for reporting)."""
    Js = np.asarray(Js, float); w = np.asarray(w, float)
    if alpha <= 1e-9:
        return float(np.sum(w * Js)), w.copy()
    order = np.argsort(Js)
    cum, VaR_idx = 0.0, order[-1]
    for s in order:
        cum += w[s]
        if cum >= alpha - 1e-12:
            VaR_idx = s
            break
    VaR = Js[VaR_idx]
    tail = Js > VaR
    p_excess = np.sum(w[tail])
    CVaR = (1.0 / (1.0 - alpha)) * (np.sum(w[tail] * Js[tail])
                                    + (1.0 - alpha - p_excess) * VaR)
    return float(CVaR), None


def cvar_smooth(Js, w, alpha, eps=None):
    """Smoothed CVaR (Rockafellar-Uryasev with softplus). Returns value and
    smooth gradient weights c (c_s = dCVaR/dJ_s). Smooth tail weighting removes
    the tail-switching that destabilises the hard formulation."""
    Js = np.asarray(Js, float); w = np.asarray(w, float)
    if alpha <= 1e-9:
        return float(np.sum(w * Js)), w.copy()
    if eps is None:
        eps = max(1e-6, 0.06 * float(np.mean(Js)))
    # solve for t*: sum_s w_s sigmoid((J_s - t)/eps) = 1 - alpha (monotone in t)
    lo, hi = Js.min() - 12 * eps, Js.max() + 12 * eps
    target = 1.0 - alpha
    for _ in range(60):
        t = 0.5 * (lo + hi)
        s = np.sum(w * _sigmoid((Js - t) / eps))
        if s > target:
            lo = t
        else:
            hi = t
    t = 0.5 * (lo + hi)
    sig = _sigmoid((Js - t) / eps)
    c = w * sig / (1.0 - alpha)
    CVaR = t + np.sum(w * eps * _softplus((Js - t) / eps)) / (1.0 - alpha)
    return float(CVaR), c


# ---------------------------------------------------------------------------
# Combined objective and gradient
# ---------------------------------------------------------------------------
def objective(grid, gamma, H, beta, eta, bc, scenarios, chip_cells, w, alpha,
              lam_pump, eps=None):
    """Combined objective. The smoothing width eps is fixed for the whole
    optimisation run (frozen at the first evaluation) so that the gradient
    weights c are the exact derivative of the reported smoothed CVaR value.
    Leaving eps to track mean(Js) between iterations would make the objective
    iterate-dependent and the gradient formally inconsistent with it."""
    Js, grads = [], []
    for Q in scenarios:
        J, g, _ = forward_and_grad(grid, gamma, H, beta, eta, bc, Q, chip_cells)
        Js.append(J); grads.append(g)
    Js = np.array(Js)
    if eps is None and alpha > 1e-9:
        eps = max(1e-6, 0.06 * float(np.mean(Js)))
    CVaR, c = cvar_smooth(Js, w, alpha, eps=eps)
    Jp, gp = pump_and_grad(grid, gamma, H, beta, eta, bc)
    obj = CVaR + lam_pump * Jp
    grad = lam_pump * gp.copy()
    for s in range(len(scenarios)):
        grad += c[s] * grads[s]
    return obj, grad, dict(Js=Js, CVaR=CVaR, Jp=Jp, eps=eps)


# ---------------------------------------------------------------------------
# Box-constrained projected-gradient optimiser
# ---------------------------------------------------------------------------
def oc_update(gamma, dJ, vol_frac, move=0.10):
    """Optimality-criteria update with a coolant-volume constraint (stable)."""
    l1, l2 = 1e-12, 1e12
    while (l2 - l1) / (l1 + l2) > 1e-6:
        lmid = 0.5 * (l1 + l2)
        Be = np.maximum(0.0, -dJ) / lmid
        gnew = np.clip(gamma * np.sqrt(Be),
                       np.maximum(0.0, gamma - move),
                       np.minimum(1.0, gamma + move))
        if gnew.mean() > vol_frac:
            l1 = lmid
        else:
            l2 = lmid
    return gnew


def optimise(grid, H, bc, chip_cells, scenarios, w, alpha, lam_pump,
             vol_frac=0.40, n_iter=120, label="", gamma0=None):
    gamma = np.full(grid.n, vol_frac) if gamma0 is None else gamma0.copy()
    eta = 0.5
    eps = None                              # frozen at the first evaluation
    best_obj, best_gamma = np.inf, gamma.copy()
    for it in range(n_iter):
        beta = min(6.0, 1.0 + it / 14.0)
        obj, grad, info = objective(grid, gamma, H, beta, eta, bc, scenarios,
                                    chip_cells, w, alpha, lam_pump, eps=eps)
        eps = info["eps"]
        gamma = oc_update(gamma, grad, vol_frac)
        if beta >= 5.99 and obj < best_obj:
            best_obj, best_gamma = obj, gamma.copy()
        if it % 20 == 0 or it == n_iter - 1:
            print(f"  [{label}] it {it:3d} beta={beta:.1f} obj={obj:9.2f} "
                  f"CVaR={info['CVaR']:8.2f} pump={info['Jp']:7.4f} "
                  f"vol={gamma.mean():.3f}")
    gb = project(np.asarray(H @ best_gamma).ravel(), 6.0, eta)
    return best_gamma, gb


# ---------------------------------------------------------------------------
# Evaluation across the workload distribution
# ---------------------------------------------------------------------------
def evaluate(grid, gamma, H, bc, scenarios, chip_cells, w):
    Js, peaks = [], []
    for Q in scenarios:
        J, info = forward_and_grad(grid, gamma, H, 6.0, 0.5, bc, Q, chip_cells,
                                   need_grad=False)
        Js.append(J); peaks.append(float(np.max(info["T"][chip_cells])))
    Js = np.array(Js); peaks = np.array(peaks)
    Jp = pump_and_grad(grid, gamma, H, 6.0, 0.5, bc, need_grad=False)
    mean_T = float(np.sum(w * peaks))
    cvar_T, _ = cvar_hard(peaks, w, 0.7)
    return dict(Js=Js, peaks=peaks, pump=Jp, mean=mean_T,
                cvar=cvar_T, worst=float(peaks.max()))


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------
def calibrate_lam(grid, H, bc, scenarios, chip_cells, frac):
    """Choose pumping weight so lam*|pump grad| = frac * |thermal grad|."""
    g0 = np.full(grid.n, 0.4)
    _, gth, _ = forward_and_grad(grid, g0, H, 3.0, 0.5, bc,
                                 scenarios[len(scenarios) // 2], chip_cells)
    _, gp = pump_and_grad(grid, g0, H, 3.0, 0.5, bc)
    return frac * np.mean(np.abs(gth)) / (np.mean(np.abs(gp)) + 1e-12)


def main():
    grid = Grid(50, 32)
    H = build_filter(grid, r=2.5 * grid.h)
    bc = BC(grid, p_in=1.0, T_in=0.0)
    chip_cells = [grid.eid(i, 0) for i in range(grid.nx)]

    positions = np.linspace(0.15, 0.85, 7)
    scenarios = make_scenarios(grid, list(positions))
    K = len(scenarios)
    w = np.full(K, 1.0 / K)

    lam = calibrate_lam(grid, H, bc, scenarios, chip_cells, frac=0.1)
    print(f"Layout pumping weight lambda = {lam:.0f}\n")

    # three risk attitudes at a fixed coolant budget
    designs = {}
    for name, alpha in [("expected", 0.0), ("cvar", 0.6), ("worst-case", 0.85)]:
        print(f"{name} design (alpha={alpha}):")
        g, gb = optimise(grid, H, bc, chip_cells, scenarios, w, alpha, lam,
                         vol_frac=0.40, label=name)
        designs[name] = dict(gamma=g, gb=gb, alpha=alpha,
                             ev=evaluate(grid, g, H, bc, scenarios, chip_cells, w))
        print()

    print("=" * 74)
    print("RISK ATTITUDE COMPARISON (peak chip temperature rise + pumping)")
    print("=" * 74)
    print(f"{'design':>14}{'mean T':>10}{'CVaR T':>10}{'worst T':>10}"
          f"{'pumping':>12}")
    for name in designs:
        e = designs[name]["ev"]
        print(f"{name:>14}{e['mean']:>10.1f}{e['cvar']:>10.1f}{e['worst']:>10.1f}"
              f"{e['pump']:>12.4f}")
    print("=" * 74)

    # Pareto front: sweep the coolant budget at the CVaR risk level
    print("\nPareto sweep (CVaR alpha=0.6, varying coolant budget):")
    pareto = []
    for vf in [0.25, 0.35, 0.45, 0.55, 0.65]:
        g, gb = optimise(grid, H, bc, chip_cells, scenarios, w, 0.6, lam,
                         vol_frac=vf, n_iter=110, label=f"pareto vf{vf}")
        e = evaluate(grid, g, H, bc, scenarios, chip_cells, w)
        pareto.append((vf, e["cvar"], e["pump"], gb))
        print(f"  budget={vf}  CVaR_T={e['cvar']:8.1f}  pump={e['pump']:8.4f}")

    make_figures(grid, positions, scenarios, designs, pareto, w)
    return designs, pareto


def field2d(grid, v):
    return v.reshape(grid.ny, grid.nx)


def make_figures(grid, positions, scenarios, designs, pareto, w):
    ext = [0, grid.Lx, 0, grid.Ly]

    # Figure 1: three risk-attitude topologies
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.2))
    for k, name in enumerate(["expected", "cvar", "worst-case"]):
        ax[k].imshow(field2d(grid, designs[name]["gb"]), origin="lower",
                     extent=ext, cmap="Greys_r", vmin=0, vmax=1, aspect="auto")
        a = designs[name]["alpha"]
        ax[k].set_title(f"{name} (alpha={a})  coolant=white")
        ax[k].set_xticks([]); ax[k].set_yticks([])
    fig.tight_layout()
    fig.savefig("/home/claude/cvar_designs.png", dpi=150)
    plt.close(fig)

    # Figure 2: cost distribution + Pareto front
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    colours = {"expected": "#3E8E5A", "cvar": "#2C6E8F", "worst-case": "#B0413E"}
    xpos = positions
    for name in ["expected", "cvar", "worst-case"]:
        pk = designs[name]["ev"]["peaks"]
        ax[0].plot(xpos, pk, "-o", ms=4, color=colours[name], label=name)
    ax[0].set_title("(a) Peak temperature across the workload distribution")
    ax[0].set_xlabel("hotspot position x")
    ax[0].set_ylabel("peak chip temperature rise")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

    lams = [p[0] for p in pareto]
    cvarTs = [p[1] for p in pareto]
    pumps = [p[2] for p in pareto]
    ax[1].plot(pumps, cvarTs, "-o", color="#2C6E8F")
    for vf, ct, pm, _ in pareto:
        ax[1].annotate(f"{vf:.2f}", (pm, ct), fontsize=7,
                       textcoords="offset points", xytext=(4, 4))
    ax[1].set_title("(b) Risk-averse temperature vs pumping Pareto front")
    ax[1].set_xlabel("pumping power")
    ax[1].set_ylabel("CVaR of peak temperature")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("/home/claude/cvar_pareto.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
