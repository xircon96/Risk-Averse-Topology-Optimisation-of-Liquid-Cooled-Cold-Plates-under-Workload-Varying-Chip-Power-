"""
Robust density-based topology optimisation of liquid-cooled cold plates
under workload-varying chip power maps.

STAGE 1 of the build: the forward multiphysics engine and its discrete adjoint,
with a finite-difference verification gate. Nothing downstream is trustworthy
until the analytic gradient matches finite differences, so that check runs first.

Physics (reduced-order, deliberately not full Navier-Stokes):
  Flow  : Darcy-Brinkman. Cell conductance kappa(gamma) high in coolant, low in
          solid. Pressure Poisson  div(kappa grad p) = 0 with an inlet/outlet
          pressure boundary. Face volumetric fluxes F = -kappa_face (p_nb - p_e)
          are divergence-free by construction.
  Thermal: steady advection-diffusion  div(F T) - div(k(gamma) grad T) = Q,
          first-order upwind advection for stability, chip heat entering as a
          bottom-edge flux, coolant entering cold at the inlet.

Design variable gamma in [0,1] per cell (1 = coolant, 0 = solid metal), passed
through a density filter and a tanh projection before material interpolation.

This module is intentionally self-contained (NumPy/SciPy only), with the adjoint
derived and assembled by hand rather than via an automatic-differentiation
framework.

Author: Ashish Gad
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ---------------------------------------------------------------------------
# Grid and index helpers
# ---------------------------------------------------------------------------
class Grid:
    def __init__(self, nx, ny, Lx=1.0):
        self.nx, self.ny = nx, ny
        self.n = nx * ny
        self.Lx = Lx
        self.h = Lx / nx
        self.Ly = self.h * ny  # square cells by construction

    def eid(self, i, j):
        return j * self.nx + i

    def interior_faces(self):
        """Yield (e, nb, direction) for each interior face, each counted once.
        direction 'x' or 'y' just for bookkeeping."""
        faces = []
        for j in range(self.ny):
            for i in range(self.nx):
                e = self.eid(i, j)
                if i + 1 < self.nx:
                    faces.append((e, self.eid(i + 1, j)))
                if j + 1 < self.ny:
                    faces.append((e, self.eid(i, j + 1)))
        return faces


# ---------------------------------------------------------------------------
# Filter, projection, material interpolation
# ---------------------------------------------------------------------------
def build_filter(grid, r):
    """Linear density filter matrix H (row-normalised)."""
    nx, ny, h = grid.nx, grid.ny, grid.h
    rows, cols, vals = [], [], []
    rr = int(np.ceil(r / h))
    xc = (np.arange(nx) + 0.5) * h
    yc = (np.arange(ny) + 0.5) * h
    for j in range(ny):
        for i in range(nx):
            e = grid.eid(i, j)
            wsum = 0.0
            local = []
            for jj in range(max(0, j - rr), min(ny, j + rr + 1)):
                for ii in range(max(0, i - rr), min(nx, i + rr + 1)):
                    dist = np.hypot(xc[i] - xc[ii], yc[j] - yc[jj])
                    w = max(0.0, r - dist)
                    if w > 0:
                        local.append((grid.eid(ii, jj), w))
                        wsum += w
            for (f, w) in local:
                rows.append(e); cols.append(f); vals.append(w / wsum)
    return sp.csr_matrix((vals, (rows, cols)), shape=(grid.n, grid.n))


def project(gt, beta, eta):
    num = np.tanh(beta * eta) + np.tanh(beta * (gt - eta))
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    return num / den


def dproject(gt, beta, eta):
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    return beta * (1.0 - np.tanh(beta * (gt - eta))**2) / den


class Material:
    # flow conductance: coolant high, solid low
    kappa_fluid = 1.0
    kappa_solid = 1.0e-4
    # thermal conductivity: solid (metal) high, coolant low diffusion
    k_fluid = 0.02
    k_solid = 1.0
    q_ramp = 8.0  # RAMP penalisation for kappa

    @classmethod
    def kappa(cls, gb):
        # RAMP: pushes intermediate densities towards solid conductance
        r = cls.q_ramp
        f = gb / (1.0 + r * (1.0 - gb))
        return cls.kappa_solid + (cls.kappa_fluid - cls.kappa_solid) * f

    @classmethod
    def dkappa(cls, gb):
        r = cls.q_ramp
        df = (1.0 + r) / (1.0 + r * (1.0 - gb))**2
        return (cls.kappa_fluid - cls.kappa_solid) * df

    @classmethod
    def kcond(cls, gb):
        return cls.k_solid + (cls.k_fluid - cls.k_solid) * gb

    @classmethod
    def dkcond(cls, gb):
        return (cls.k_fluid - cls.k_solid) * np.ones_like(gb)


def harmonic(a, b):
    return 2.0 * a * b / (a + b)


def dharmonic(a, b):
    # d/da of 2ab/(a+b)
    return 2.0 * b * b / (a + b)**2


# ---------------------------------------------------------------------------
# Boundary configuration (inlet across the top edge, outlet across the bottom)
# ---------------------------------------------------------------------------
class BC:
    def __init__(self, grid, p_in=1.0, T_in=0.0, **kwargs):
        # coolant enters across the whole top edge and leaves across the whole
        # bottom edge, so flow is symmetric in x and hotspot position is not
        # confounded by downstream coolant warming
        self.p_in, self.T_in = p_in, T_in
        self.inlet_cells = [grid.eid(i, grid.ny - 1) for i in range(grid.nx)]
        self.outlet_cells = [grid.eid(i, 0) for i in range(grid.nx)]


# ---------------------------------------------------------------------------
# Flow solve:  div(kappa grad p) = 0
# ---------------------------------------------------------------------------
def solve_flow(grid, kappa_e, bc):
    n = grid.n
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    faces = grid.interior_faces()
    kf_list = []
    for (e, nb) in faces:
        kf = harmonic(kappa_e[e], kappa_e[nb])
        kf_list.append(kf)
        rows += [e, e, nb, nb]
        cols += [e, nb, nb, e]
        vals += [kf, -kf, kf, -kf]
    # boundary Dirichlet faces: flux = kappa_e * 2 * (p_bc - p_e)
    for e in bc.inlet_cells:
        g = 2.0 * kappa_e[e]
        rows.append(e); cols.append(e); vals.append(g)
        b[e] += g * bc.p_in
    for e in bc.outlet_cells:
        g = 2.0 * kappa_e[e]
        rows.append(e); cols.append(e); vals.append(g)
        b[e] += g * 0.0
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    p = spla.spsolve(A.tocsc(), b)
    return p, A, faces, np.array(kf_list)


def face_fluxes(grid, kappa_e, p, bc, faces, kf):
    """Interior face volumetric fluxes F (e->nb positive) and boundary fluxes."""
    F = np.zeros(len(faces))
    for idx, (e, nb) in enumerate(faces):
        F[idx] = -kf[idx] * (p[nb] - p[e])
    # boundary inflow/outflow per cell (positive = into domain)
    Fb = {}
    for e in bc.inlet_cells:
        Fb[e] = 2.0 * kappa_e[e] * (bc.p_in - p[e])
    for e in bc.outlet_cells:
        Fb[e] = 2.0 * kappa_e[e] * (0.0 - p[e])
    return F, Fb


# ---------------------------------------------------------------------------
# Thermal solve:  div(F T) - div(k grad T) = Q,  upwind advection
# ---------------------------------------------------------------------------
def solve_thermal(grid, kcond_e, F, Fb, faces, Q, bc):
    n = grid.n
    rows, cols, vals = [], [], []
    b = np.array(Q, dtype=float)
    # diffusion + advection on interior faces
    for idx, (e, nb) in enumerate(faces):
        kf = harmonic(kcond_e[e], kcond_e[nb])
        # diffusion (Laplacian)
        rows += [e, e, nb, nb]
        cols += [e, nb, nb, e]
        vals += [kf, -kf, kf, -kf]
        # advection, upwind. F is e->nb positive.
        f = F[idx]
        if f >= 0.0:      # leaves e, enters nb, upwind = e
            rows += [e, nb]; cols += [e, e]; vals += [f, -f]
        else:             # enters e, leaves nb, upwind = nb
            rows += [e, nb]; cols += [nb, nb]; vals += [f, -f]
    # boundary advection
    for e, fb in Fb.items():
        if fb >= 0.0:     # inflow at T_in: source
            b[e] += fb * bc.T_in
        else:             # outflow carrying T_e
            rows.append(e); cols.append(e); vals.append(-fb)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    T = spla.spsolve(A.tocsc(), b)
    return T, A


# ---------------------------------------------------------------------------
# Objective: p-norm of temperature over the chip (bottom row) cells
# ---------------------------------------------------------------------------
def pnorm_T(grid, T, chip_cells, P=12.0):
    t = T[chip_cells]
    m = len(chip_cells)
    s = np.sum(t**P) / m
    J = s**(1.0 / P)
    # dJ/dT on chip cells
    dJ = np.zeros_like(T)
    dJ[chip_cells] = (1.0 / P) * s**(1.0 / P - 1.0) * (P * t**(P - 1.0)) / m
    return J, dJ


# ---------------------------------------------------------------------------
# Full forward + discrete adjoint gradient w.r.t. raw design gamma
# ---------------------------------------------------------------------------
def forward_and_grad(grid, gamma, H, beta, eta, bc, Q, chip_cells,
                     need_grad=True):
    gt = np.asarray(H @ gamma).ravel()
    gb = project(gt, beta, eta)
    kappa_e = Material.kappa(gb)
    kcond_e = Material.kcond(gb)

    p, Ap, faces, kf = solve_flow(grid, kappa_e, bc)
    F, Fb = face_fluxes(grid, kappa_e, p, bc, faces, kf)
    T, AT = solve_thermal(grid, kcond_e, F, Fb, faces, Q, bc)
    J, dJdT = pnorm_T(grid, T, chip_cells)

    if not need_grad:
        return J, dict(p=p, T=T, gb=gb, F=F)

    n = grid.n
    # ---- thermal adjoint: AT^T lamT = -dJ/dT ----
    lamT = spla.spsolve(AT.transpose().tocsc(), -dJdT)

    # ---- dR_T/dp  (thermal residual wrt pressure), via F(p) ----
    # R_T = AT(F) T - bT(F);   dR_T/dp = (dAT/dF T - dbT/dF) dF/dp
    # dF_idx/dp_e = +kf,  dF_idx/dp_nb = -kf  (interior)
    # boundary Fb depends on p too.
    # Build vector g_p[k] = sum_i lamT[i] dR_T[i]/dp[k]
    g_p = np.zeros(n)
    for idx, (e, nb) in enumerate(faces):
        f = F[idx]
        # advective residual contribution depends on f (=F[idx]); T upwind fixed
        # residual rows affected: e and nb
        # dR_e/dF = (T_up if row e) ... derivative of (AT T)_e wrt f:
        # from assembly: e row advection added f*T_up ; nb row added -f*T_up
        Tup = T[e] if f >= 0 else T[nb]
        dRe_df = Tup
        dRnb_df = -Tup
        # dF/dp
        dF_dpe = kf[idx]
        dF_dpnb = -kf[idx]
        contrib = lamT[e] * dRe_df + lamT[nb] * dRnb_df
        g_p[e] += contrib * dF_dpe
        g_p[nb] += contrib * dF_dpnb
    # boundary faces
    for e, fb in Fb.items():
        # dFb/dp_e = -2 kappa_e
        dfb_dpe = -2.0 * kappa_e[e]
        if fb >= 0:
            # bT[e] += fb*T_in  -> R_T = AT T - bT, dR_e/dfb = -T_in
            dRe_dfb = -bc.T_in
        else:
            # AT[e,e] += -fb  -> (AT T)_e has -fb*T_e ; dR_e/dfb = -T[e]
            dRe_dfb = -T[e]
        g_p[e] += lamT[e] * dRe_dfb * dfb_dpe

    # ---- flow adjoint: Ap^T lamP = -g_p ----
    lamP = spla.spsolve(Ap.transpose().tocsc(), -g_p)

    # ---- assemble dJ/dgb  = explicit terms through kappa(gb) and k(gb) ----
    dkappa = Material.dkappa(gb)
    dkcond = Material.dkcond(gb)
    dJ_dgb = np.zeros(n)

    # (A) thermal diffusion depends on kcond(gb): term lamT^T (dAT_diff/dgb) T
    for idx, (e, nb) in enumerate(faces):
        # kf = harmonic(kcond_e, kcond_nb); dkf/dkcond_e, /dkcond_nb
        dkf_de = dharmonic(kcond_e[e], kcond_e[nb]) * dkcond[e]
        dkf_dnb = dharmonic(kcond_e[nb], kcond_e[e]) * dkcond[nb]
        # diffusion residual: R_e += kf(T_e-T_nb), R_nb += kf(T_nb-T_e)
        dRe = (T[e] - T[nb])
        dRnb = (T[nb] - T[e])
        base = lamT[e] * dRe + lamT[nb] * dRnb
        dJ_dgb[e] += base * dkf_de
        dJ_dgb[nb] += base * dkf_dnb

    # (B) flow matrix depends on kappa(gb): lamP^T (dAp/dgb) p - lamP^T dbp/dgb
    for idx, (e, nb) in enumerate(faces):
        dkfe = dharmonic(kappa_e[e], kappa_e[nb]) * dkappa[e]
        dkfnb = dharmonic(kappa_e[nb], kappa_e[e]) * dkappa[nb]
        # Ap contribution: rows e,nb with +kf diag, -kf offdiag
        # R_p = Ap p ; dR_e/dkf = (p_e - p_nb); dR_nb/dkf = (p_nb - p_e)
        dRe = (p[e] - p[nb])
        dRnb = (p[nb] - p[e])
        base = lamP[e] * dRe + lamP[nb] * dRnb
        dJ_dgb[e] += base * dkfe
        dJ_dgb[nb] += base * dkfnb
    # boundary Dirichlet faces: Ap diag += 2 kappa_e ; bp += 2 kappa_e p_bc
    for e in bc.inlet_cells:
        # R_e += 2 kappa_e p_e - 2 kappa_e p_in
        dR_dkappa = 2.0 * p[e] - 2.0 * bc.p_in
        dJ_dgb[e] += lamP[e] * dR_dkappa * dkappa[e]
    for e in bc.outlet_cells:
        dR_dkappa = 2.0 * p[e] - 0.0
        dJ_dgb[e] += lamP[e] * dR_dkappa * dkappa[e]

    # (C) flow adjoint also couples into thermal via F depending on kappa(gb):
    #     g already used lamP for Ap(kappa); but F in thermal also depends on
    #     kappa directly (F = -kf(kappa) dp). That enters R_T through F(kappa).
    #     Handle: lamT^T dR_T/dkappa (through F) .
    for idx, (e, nb) in enumerate(faces):
        f = F[idx]
        Tup = T[e] if f >= 0 else T[nb]
        dRe_df = Tup
        dRnb_df = -Tup
        contrib = lamT[e] * dRe_df + lamT[nb] * dRnb_df
        # dF/dkappa via kf: F = -kf*(p_nb-p_e); dF/dkf = -(p_nb-p_e)
        dF_dkf = -(p[nb] - p[e])
        dkfe = dharmonic(kappa_e[e], kappa_e[nb]) * dkappa[e]
        dkfnb = dharmonic(kappa_e[nb], kappa_e[e]) * dkappa[nb]
        dJ_dgb[e] += contrib * dF_dkf * dkfe
        dJ_dgb[nb] += contrib * dF_dkf * dkfnb
    for e, fb in Fb.items():
        if fb >= 0:
            dRe_dfb = -bc.T_in
        else:
            dRe_dfb = -T[e]
        # dFb/dkappa_e = 2 (p_bc - p_e); p_bc = p_in (inlet) or 0 (outlet)
        p_bc = bc.p_in if e in bc.inlet_cells else 0.0
        dfb_dkappa = 2.0 * (p_bc - p[e])
        dJ_dgb[e] += lamT[e] * dRe_dfb * dfb_dkappa * dkappa[e]

    # ---- chain back through projection and filter ----
    dJ_dgt = dJ_dgb * dproject(gt, beta, eta)
    dJ_dgamma = np.asarray(H.transpose() @ dJ_dgt).ravel()
    return J, dJ_dgamma, dict(p=p, T=T, gb=gb, F=F)


# ---------------------------------------------------------------------------
# Finite-difference verification of the adjoint gradient
# ---------------------------------------------------------------------------
def fd_check():
    rng = np.random.default_rng(0)
    grid = Grid(24, 10)
    H = build_filter(grid, r=2.0 * grid.h)
    bc = BC(grid)
    beta, eta = 4.0, 0.5
    chip_cells = [grid.eid(i, 0) for i in range(grid.nx)]
    # a workload power map with a hotspot
    Q = np.zeros(grid.n)
    for i in range(grid.nx):
        e = grid.eid(i, 0)
        xf = (i + 0.5) / grid.nx
        Q[e] = 1.0 + 6.0 * np.exp(-0.5 * ((xf - 0.7) / 0.06)**2)
    gamma = 0.5 + 0.1 * rng.standard_normal(grid.n)
    gamma = np.clip(gamma, 0.0, 1.0)

    J0, g_analytic, _ = forward_and_grad(grid, gamma, H, beta, eta, bc, Q,
                                         chip_cells)
    # FD on a handful of random components
    idxs = rng.choice(grid.n, size=8, replace=False)
    h = 1e-6
    print(f"{'cell':>6}{'analytic':>16}{'finite-diff':>16}{'rel.err':>12}")
    max_rel = 0.0
    for k in idxs:
        gp = gamma.copy(); gp[k] += h
        gm = gamma.copy(); gm[k] -= h
        Jp, _ = forward_and_grad(grid, gp, H, beta, eta, bc, Q, chip_cells,
                                 need_grad=False)
        Jm, _ = forward_and_grad(grid, gm, H, beta, eta, bc, Q, chip_cells,
                                 need_grad=False)
        fd = (Jp - Jm) / (2 * h)
        rel = abs(fd - g_analytic[k]) / (abs(fd) + 1e-12)
        max_rel = max(max_rel, rel)
        print(f"{k:>6}{g_analytic[k]:>16.6e}{fd:>16.6e}{rel:>12.2e}")
    print(f"\nJ0 = {J0:.6f}   max relative error = {max_rel:.2e}")
    print("ADJOINT VERIFIED" if max_rel < 1e-4 else "ADJOINT MISMATCH")


def pumping_power(kappa_e, p, bc):
    """Total pump power = pressure work delivered at the inlet.
    J_pump = p_in * sum_inlet 2 kappa_e (p_in - p_e). Equals the Darcy
    dissipation by energy balance, and is independent of the workload because
    the flow field does not depend on the heat load (one-way coupling)."""
    s = 0.0
    for e in bc.inlet_cells:
        s += 2.0 * kappa_e[e] * (bc.p_in - p[e])
    return bc.p_in * s


def pump_and_grad(grid, gamma, H, beta, eta, bc, need_grad=True):
    """Pumping power and its gradient w.r.t. raw design gamma."""
    gt = np.asarray(H @ gamma).ravel()
    gb = project(gt, beta, eta)
    kappa_e = Material.kappa(gb)
    p, Ap, faces, kf = solve_flow(grid, kappa_e, bc)
    Jp = pumping_power(kappa_e, p, bc)
    if not need_grad:
        return Jp
    n = grid.n
    # dJp/dp : inlet cells only
    dJp_dp = np.zeros(n)
    for e in bc.inlet_cells:
        dJp_dp[e] = -2.0 * bc.p_in * kappa_e[e]
    # flow adjoint
    lamP = spla.spsolve(Ap.transpose().tocsc(), -dJp_dp)
    dkappa = Material.dkappa(gb)
    dJp_dgb = np.zeros(n)
    # explicit kappa dependence at inlet faces: dJp/dkappa_e = 2 p_in (p_in - p_e)
    for e in bc.inlet_cells:
        dJp_dgb[e] += 2.0 * bc.p_in * (bc.p_in - p[e]) * dkappa[e]
    # flow matrix kappa dependence via adjoint (interior faces)
    for idx, (e, nb) in enumerate(faces):
        dkfe = dharmonic(kappa_e[e], kappa_e[nb]) * dkappa[e]
        dkfnb = dharmonic(kappa_e[nb], kappa_e[e]) * dkappa[nb]
        base = lamP[e] * (p[e] - p[nb]) + lamP[nb] * (p[nb] - p[e])
        dJp_dgb[e] += base * dkfe
        dJp_dgb[nb] += base * dkfnb
    # boundary Dirichlet faces kappa dependence
    for e in bc.inlet_cells:
        dJp_dgb[e] += lamP[e] * (2.0 * p[e] - 2.0 * bc.p_in) * dkappa[e]
    for e in bc.outlet_cells:
        dJp_dgb[e] += lamP[e] * (2.0 * p[e]) * dkappa[e]
    dJp_dgt = dJp_dgb * dproject(gt, beta, eta)
    dJp_dgamma = np.asarray(H.transpose() @ dJp_dgt).ravel()
    return Jp, dJp_dgamma


def fd_check_pump():
    rng = np.random.default_rng(1)
    grid = Grid(24, 10)
    H = build_filter(grid, r=2.0 * grid.h)
    bc = BC(grid)
    beta, eta = 4.0, 0.5
    gamma = np.clip(0.5 + 0.1 * rng.standard_normal(grid.n), 0.0, 1.0)
    Jp0, g = pump_and_grad(grid, gamma, H, beta, eta, bc)
    idxs = rng.choice(grid.n, size=8, replace=False)
    h = 1e-6
    print("Pumping-power adjoint check:")
    print(f"{'cell':>6}{'analytic':>16}{'finite-diff':>16}{'rel.err':>12}")
    max_rel = 0.0
    for k in idxs:
        gp = gamma.copy(); gp[k] += h
        gm = gamma.copy(); gm[k] -= h
        Jpp = pump_and_grad(grid, gp, H, beta, eta, bc, need_grad=False)
        Jpm = pump_and_grad(grid, gm, H, beta, eta, bc, need_grad=False)
        fd = (Jpp - Jpm) / (2 * h)
        rel = abs(fd - g[k]) / (abs(fd) + 1e-12)
        max_rel = max(max_rel, rel)
        print(f"{k:>6}{g[k]:>16.6e}{fd:>16.6e}{rel:>12.2e}")
    print(f"\nJp0 = {Jp0:.6f}   max relative error = {max_rel:.2e}")
    print("PUMP ADJOINT VERIFIED" if max_rel < 1e-4 else "PUMP ADJOINT MISMATCH")


if __name__ == "__main__":
    fd_check()
    print()
    fd_check_pump()
