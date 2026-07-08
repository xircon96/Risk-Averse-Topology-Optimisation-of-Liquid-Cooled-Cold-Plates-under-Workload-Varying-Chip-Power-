"""Fast fixed-design evaluator: factorise the thermal system once, back-solve
for many workloads. Exactly consistent with robust_coldplate (verified against
forward_and_grad below)."""
import numpy as np
import scipy.sparse.linalg as spla
from robust_coldplate import (Material, project, solve_flow, face_fluxes,
                              solve_thermal)


def cvar_eqw(X, alpha):
    """Vectorised equal-weights discrete CVaR over the last axis. Agrees with
    cvar_study.cvar_hard to machine precision, including under the heavy ties
    produced by bootstrap resampling (verified in verify_all.py). Guarded at
    alpha <= 0 (mean) and clipped VaR index for tiny alpha."""
    X = np.asarray(X, float)
    if alpha <= 1e-9:
        return X.mean(axis=-1)
    A = np.sort(X, axis=-1)
    K = A.shape[-1]
    ja = max(int(np.ceil(alpha * K)) - 1, 0)
    VaR = A[..., ja]
    tail = A > VaR[..., None]
    p_exc = tail.mean(axis=-1)
    return ((A * tail).sum(axis=-1) / K
            + (1.0 - alpha - p_exc) * VaR) / (1.0 - alpha)


class FastEvaluator:
    def __init__(self, grid, gamma, H, bc, chip_cells, beta=6.0, eta=0.5):
        gt = np.asarray(H @ gamma).ravel()
        gb = project(gt, beta, eta)
        kappa_e = Material.kappa(gb)
        kcond_e = Material.kcond(gb)
        p, Ap, faces, kf = solve_flow(grid, kappa_e, bc)
        F, Fb = face_fluxes(grid, kappa_e, p, bc, faces, kf)
        # build thermal matrix once with Q=0 (Q enters RHS only)
        _, AT = solve_thermal(grid, kcond_e, F, Fb, faces,
                              np.zeros(grid.n), bc)
        self.lu = spla.splu(AT.tocsc())
        self.b0 = np.zeros(grid.n)
        for e, fb in Fb.items():
            if fb >= 0.0:
                self.b0[e] += fb * bc.T_in
        self.chip = chip_cells
        self.gb = gb

    def peak(self, Q):
        T = self.lu.solve(self.b0 + Q)
        return float(np.max(T[self.chip]))

    def peaks(self, scenarios):
        return np.array([self.peak(Q) for Q in scenarios])


if __name__ == "__main__":
    # verification vs the trusted forward solver
    from robust_coldplate import Grid, build_filter, BC, forward_and_grad
    rng = np.random.default_rng(3)
    grid = Grid(40, 26)
    H = build_filter(grid, r=2.5 * grid.h)
    bc = BC(grid)
    chip = [grid.eid(i, 0) for i in range(grid.nx)]
    gamma = np.clip(0.45 + 0.15 * rng.standard_normal(grid.n), 0, 1)
    fe = FastEvaluator(grid, gamma, H, bc, chip)
    err = 0.0
    for _ in range(5):
        Q = np.zeros(grid.n)
        Q[[grid.eid(i, 0) for i in range(grid.nx)]] = rng.uniform(1, 15, grid.nx)
        _, info = forward_and_grad(grid, gamma, H, 6.0, 0.5, bc, Q, chip,
                                   need_grad=False)
        ref = float(np.max(info["T"][chip]))
        fast = fe.peak(Q)
        err = max(err, abs(ref - fast) / abs(ref))
    print(f"max relative mismatch vs trusted solver: {err:.2e}")
    print("FAST EVALUATOR VERIFIED" if err < 1e-10 else "MISMATCH")
    import time
    Qs = []
    for _ in range(500):
        Q = np.zeros(grid.n)
        Q[[grid.eid(i, 0) for i in range(grid.nx)]] = rng.uniform(1, 15, grid.nx)
        Qs.append(Q)
    t = time.time(); fe.peaks(Qs)
    print(f"500 workload evaluations in {time.time()-t:.2f} s")
