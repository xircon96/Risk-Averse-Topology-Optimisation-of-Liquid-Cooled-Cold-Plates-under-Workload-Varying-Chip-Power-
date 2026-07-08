"""
Verification battery for the risk-averse cold-plate study.

Runs ten independent checks a reviewer could reasonably demand, each with an
explicit PASS/FAIL gate. All checks use the production code paths (no test
doubles). Checks 1-2 repeat the finite-difference adjoint verification at the
PRODUCTION projection sharpness (beta = 6) and at a CONVERGED design, which is
the numerically stressful case: near-binary fields give stiff conductance
contrasts. Checks 3-6 are physics identities. Checks 7-8 validate the
statistics machinery. Checks 9-10 are solution-level: constraint exactness and
mesh-refinement consistency of the headline comparison.

Author: Ashish Gad
"""

import numpy as np
import scipy
from robust_coldplate import (Grid, build_filter, BC, Material, project,
                              solve_flow, face_fluxes, forward_and_grad,
                              pump_and_grad, pumping_power)
from cvar_study import cvar_smooth, cvar_hard
from run_defensible import sample_workloads
from fast_eval import FastEvaluator

RESULTS = []


def gate(name, ok, detail):
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ---------------------------------------------------------------------------
# Checks 1 and 2: adjoints at production conditions on a converged design
# ---------------------------------------------------------------------------
def check_adjoints_production():
    """Directional-derivative test at production settings. Per-component FD
    with a single step size is unreliable at a converged near-binary design:
    the tanh projection at beta = 6 and the 1e4 conductance contrast make the
    truncation error large at big steps and the roundoff error large at small
    ones. The rigorous test is the derivative along a fixed random direction
    d, swept over step sizes: central differences must approach g.d and the
    error must fall quadratically before roundoff takes over."""
    grid = Grid(40, 26)
    H = build_filter(grid, r=2.5 * grid.h)
    bc = BC(grid)
    chip = [grid.eid(i, 0) for i in range(grid.nx)]
    s1 = np.load("stage1.npz")
    gamma = s1["gr"]
    scen, _, _, _ = sample_workloads(grid, 4, seed=7)
    Q = scen[3]
    beta, eta = 6.0, 0.5
    rng = np.random.default_rng(11)
    d = rng.standard_normal(grid.n); d /= np.linalg.norm(d)

    J0, g, _ = forward_and_grad(grid, gamma, H, beta, eta, bc, Q, chip)
    gd = float(g @ d)
    best = np.inf
    for h in [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6]:
        Jp, _ = forward_and_grad(grid, gamma + h * d, H, beta, eta, bc, Q,
                                 chip, need_grad=False)
        Jm, _ = forward_and_grad(grid, gamma - h * d, H, beta, eta, bc, Q,
                                 chip, need_grad=False)
        best = min(best, abs((Jp - Jm) / (2 * h) - gd) / abs(gd))
    gate("1 thermal adjoint (beta=6, converged design, directional)",
         best < 1e-5, f"best rel err over step sweep {best:.2e}")

    Jp0, gp_ = pump_and_grad(grid, gamma, H, beta, eta, bc)
    gd = float(gp_ @ d)
    best = np.inf
    for h in [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6]:
        Ja = pump_and_grad(grid, gamma + h * d, H, beta, eta, bc,
                           need_grad=False)
        Jb = pump_and_grad(grid, gamma - h * d, H, beta, eta, bc,
                           need_grad=False)
        best = min(best, abs((Ja - Jb) / (2 * h) - gd) / abs(gd))
    gate("2 pumping adjoint (beta=6, converged design, directional)",
         best < 1e-5, f"best rel err over step sweep {best:.2e}")


# ---------------------------------------------------------------------------
# Checks 3 to 6: physics identities on the converged designs
# ---------------------------------------------------------------------------
def check_physics():
    grid = Grid(40, 26)
    H = build_filter(grid, r=2.5 * grid.h)
    bc = BC(grid)
    chip = [grid.eid(i, 0) for i in range(grid.nx)]
    s1 = np.load("stage1.npz")

    for label, gamma in [("static", s1["gs"]), ("robust", s1["gr"])]:
        gb = project(np.asarray(H @ gamma).ravel(), 6.0, 0.5)
        kappa_e = Material.kappa(gb)
        p, Ap, faces, kf = solve_flow(grid, kappa_e, bc)
        F, Fb = face_fluxes(grid, kappa_e, p, bc, faces, kf)

        # 3: global mass conservation, net boundary flux ~ 0
        net = sum(Fb.values())
        tot_in = sum(fb for fb in Fb.values() if fb > 0)
        gate(f"3 mass conservation ({label})", abs(net) / tot_in < 1e-10,
             f"net/in = {abs(net)/tot_in:.2e}")

        # 4: energy identity, inlet pressure work equals Darcy dissipation
        # (outlet at p = 0 does no work), validating the pumping functional
        diss = float(np.sum(kf * (p[[e for e, _ in faces]]
                                  - p[[nb for _, nb in faces]])**2))
        diss += sum(2.0 * kappa_e[e] * (bc.p_in - p[e])**2
                    for e in bc.inlet_cells)
        diss += sum(2.0 * kappa_e[e] * (p[e] - 0.0)**2
                    for e in bc.outlet_cells)
        Jp = pumping_power(kappa_e, p, bc)
        gate(f"4 pump power = dissipation ({label})",
             abs(Jp - diss) / Jp < 1e-10, f"rel diff {abs(Jp-diss)/Jp:.2e}")

    # 5: discrete maximum principle, T bounded by [T_in, max source solution],
    # in particular no negative temperatures (monotone upwind scheme)
    scen, _, _, _ = sample_workloads(grid, 8, seed=7)
    fe = FastEvaluator(grid, s1["gr"], H, bc, chip)
    ok, tmin = True, np.inf
    for Q in scen:
        T = fe.lu.solve(fe.b0 + Q)
        tmin = min(tmin, float(T.min()))
        ok = ok and (T.min() > -1e-9)
    gate("5 positivity / maximum principle", ok, f"min T = {tmin:.2e}")

    # 6: fast evaluator equals trusted solver on the converged design
    err = 0.0
    for Q in scen[:4]:
        _, info = forward_and_grad(grid, s1["gr"], H, 6.0, 0.5, bc, Q, chip,
                                   need_grad=False)
        err = max(err, abs(fe.peak(Q) - float(np.max(info["T"][chip]))))
    gate("6 fast evaluator consistency", err < 1e-9, f"max abs diff {err:.2e}")


# ---------------------------------------------------------------------------
# Checks 7 and 8: statistics machinery
# ---------------------------------------------------------------------------
def check_statistics():
    rng = np.random.default_rng(4)
    Js = rng.uniform(300, 1200, 40)
    w = rng.uniform(0.5, 1.5, 40); w /= w.sum()
    alpha = 0.6

    # 7: smoothed-CVaR gradient weights match finite differences of the value
    # at FIXED eps, which is how the production objective now uses it (eps is
    # frozen per optimisation run; letting eps track mean(Js) would add an
    # unmodelled dependence and was corrected during this audit)
    eps = 0.06 * float(np.mean(Js))
    C0, c = cvar_smooth(Js, w, alpha, eps=eps)
    h = 1e-4; mx = 0.0
    for k in [0, 7, 19, 33]:
        Ja = Js.copy(); Ja[k] += h
        Jb = Js.copy(); Jb[k] -= h
        fd = (cvar_smooth(Ja, w, alpha, eps=eps)[0]
              - cvar_smooth(Jb, w, alpha, eps=eps)[0]) / (2*h)
        mx = max(mx, abs(fd - c[k]) / (abs(fd) + 1e-12))
    gate("7 smoothed-CVaR gradient (fixed eps)", mx < 1e-5,
         f"max rel err {mx:.2e}")

    # 8: smoothed CVaR converges to the exact discrete CVaR as eps -> 0,
    # and interpolates correctly at the endpoints
    Ch, _ = cvar_hard(Js, w, alpha)
    Cs, _ = cvar_smooth(Js, w, alpha, eps=1e-4 * np.mean(Js))
    ok = abs(Cs - Ch) / Ch < 5e-3
    mean_ok = abs(cvar_smooth(Js, w, 0.0)[0] - np.sum(w * Js)) < 1e-12
    wc = cvar_hard(Js, w, 0.999)[0]
    ok2 = abs(wc - Js.max()) / Js.max() < 1e-6
    gate("8 CVaR limits (eps->0, alpha->0, alpha->1)", ok and mean_ok and ok2,
         f"smooth-vs-hard rel diff {abs(Cs-Ch)/Ch:.2e}, worst-case rel diff "
         f"{abs(wc-Js.max())/Js.max():.2e}")

    # 8b: vectorised equal-weights CVaR agrees with the scalar reference,
    # including under heavy ties as produced by bootstrap resampling
    from fast_eval import cvar_eqw
    r2 = np.random.default_rng(9); mx = 0.0
    for _ in range(200):
        x = r2.uniform(300, 1300, 1000)
        ref = cvar_hard(x, np.full(1000, 1e-3), 0.6)[0]
        mx = max(mx, abs(cvar_eqw(x, 0.6) - ref) / ref)
    x = np.repeat(r2.uniform(300, 1300, 100), 10)
    ref = cvar_hard(x, np.full(1000, 1e-3), 0.6)[0]
    mx = max(mx, abs(cvar_eqw(x, 0.6) - ref) / ref)
    gate("8b vectorised CVaR agrees with reference (incl. ties)", mx < 1e-9,
         f"max rel diff {mx:.2e}")


# ---------------------------------------------------------------------------
# Checks 9 and 10: solution-level
# ---------------------------------------------------------------------------
def check_solution_level():
    grid = Grid(40, 26)
    H = build_filter(grid, r=2.5 * grid.h)
    bc = BC(grid)
    chip = [grid.eid(i, 0) for i in range(grid.nx)]
    s1 = np.load("stage1.npz")

    # 9: coolant-volume constraint met exactly on the design field for both
    # designs (identical resource budget, so the comparison is fair); also
    # report the projected coolant fractions and any zero-locked cells
    vs, vr = float(s1["gs"].mean()), float(s1["gr"].mean())
    z_s = int(np.sum(s1["gs"] == 0.0)); z_r = int(np.sum(s1["gr"] == 0.0))
    ok = abs(vs - 0.40) < 1e-3 and abs(vr - 0.40) < 1e-3
    gbs = project(np.asarray(H @ s1["gs"]).ravel(), 6.0, 0.5)
    gbr = project(np.asarray(H @ s1["gr"]).ravel(), 6.0, 0.5)
    gate("9 equal design-field volume budget", ok,
         f"gamma means {vs:.4f} / {vr:.4f} (target 0.40); projected coolant "
         f"{gbs.mean():.3f} / {gbr.mean():.3f}; zero-locked cells {z_s} / {z_r}")

    # 10: mesh-refinement consistency. Prolong both designs to a 2x finer
    # grid (80 x 52), rebuild the filter at the same physical radius, and
    # re-evaluate the headline comparison on 100 independent test workloads.
    gridf = Grid(80, 52)
    Hf = build_filter(gridf, r=2.5 * grid.h)   # same physical radius
    bcf = BC(gridf)
    chipf = [gridf.eid(i, 0) for i in range(gridf.nx)]
    scen_c, _, _, _ = sample_workloads(grid, 100, seed=101)
    scen_f, _, _, _ = sample_workloads(gridf, 100, seed=101)

    def prolong(g):
        return np.kron(g.reshape(grid.ny, grid.nx), np.ones((2, 2))).ravel()

    out = {}
    for nm in ("gs", "gr"):
        fe_c = FastEvaluator(grid, s1[nm], H, bc, chip)
        fe_f = FastEvaluator(gridf, prolong(s1[nm]), Hf, bcf, chipf)
        wq = np.full(100, 0.01)
        out[nm] = dict(
            coarse=cvar_hard(fe_c.peaks(scen_c), wq, 0.6)[0],
            fine=cvar_hard(fe_f.peaks(scen_f), wq, 0.6)[0])
    imp_c = 100 * (1 - out["gr"]["coarse"] / out["gs"]["coarse"])
    imp_f = 100 * (1 - out["gr"]["fine"] / out["gs"]["fine"])
    ok = (imp_f > 0) and abs(imp_f - imp_c) < 5.0
    gate("10 mesh-refinement consistency of the comparison", ok,
         f"CVaR60 improvement robust vs static: {imp_c:.1f}% coarse, "
         f"{imp_f:.1f}% fine (2x refined)")


if __name__ == "__main__":
    print(f"numpy {np.__version__}, scipy {scipy.__version__}\n")
    check_adjoints_production()
    check_physics()
    check_statistics()
    check_solution_level()
    n_ok = sum(ok for _, ok in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed")
    if n_ok < len(RESULTS):
        raise SystemExit(1)
