"""
Navier-Stokes spot check of the reduced-order Darcy flow model.

The optimisation engine models flow as Darcy: u = -kappa grad p, which drops
viscous shear and inertia. This script solves the full incompressible
Brinkman-penalised momentum equations on the SAME geometry, boundary
conditions, and pressure drop,

    alpha(x) u + (u . grad) u = -grad p + nu lap u,    div u = 0,

with alpha = 1/kappa (drag high in solid, unity in coolant), on a staggered
MAC grid, solved monolithically with Picard linearisation of the advection
term (the first iterate is the Stokes-Brinkman solution). The resulting face
fluxes are fed into the UNCHANGED verified thermal solver, so any difference
in outcome is attributable to the flow physics alone.

Validation ladder:
  darcy   : the model used for optimisation (no shear, no inertia)
  stokes  : + viscous shear     (nu > 0, no advection)
  ns      : + inertia           (Picard-converged Navier-Stokes-Brinkman)

Correctness gates before any comparison is trusted:
  G1 analytic Brinkman channel: numeric velocity profile in a straight
     channel must match the closed-form cosh solution
  G2 discrete incompressibility of the computed field
  G3 Picard convergence for the NS solve

Author: Ashish Gad
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from robust_coldplate import (Grid, build_filter, BC, Material, project,
                              solve_thermal)


# ---------------------------------------------------------------------------
# Staggered-grid Brinkman flow solver (Stokes or Navier-Stokes via Picard)
# ---------------------------------------------------------------------------
class BrinkmanFlow:
    """Pressure-driven flow through the design: p = p_in across the top edge,
    p = 0 across the bottom edge, no-slip side walls, zero-gradient tangential
    velocity at the open top/bottom boundaries."""

    def __init__(self, grid, alpha_cell, nu, p_in=1.0):
        self.g, self.nu, self.p_in = grid, nu, p_in
        nx, ny = grid.nx, grid.ny
        self.nx, self.ny, self.h = nx, ny, grid.h
        self.a = alpha_cell.reshape(ny, nx)
        self.nu_ = nu
        self.Nu = ny * (nx + 1)
        self.Nv = (ny + 1) * nx
        self.Np = nx * ny
        self.N = self.Nu + self.Nv + self.Np

    def Iu(self, j, i): return j * (self.nx + 1) + i
    def Iv(self, j, i): return self.Nu + j * self.nx + i
    def Ip(self, j, i): return self.Nu + self.Nv + j * self.nx + i

    def _alpha_u(self, j, i):
        # drag at a u-face: mean of the two adjacent cells (single-sided at walls)
        if i == 0: return self.a[j, 0]
        if i == self.nx: return self.a[j, -1]
        return 0.5 * (self.a[j, i - 1] + self.a[j, i])

    def _alpha_v(self, j, i):
        if j == 0: return self.a[0, i]
        if j == self.ny: return self.a[-1, i]
        return 0.5 * (self.a[j - 1, i] + self.a[j, i])

    def assemble(self, u_prev=None, v_prev=None):
        """One Picard matrix. With u_prev/v_prev None the advection term is
        omitted and the system is Stokes-Brinkman (linear, exact in one solve)."""
        nx, ny, h, nu = self.nx, self.ny, self.h, self.nu
        rows, cols, vals, b = [], [], [], np.zeros(self.N)

        def add(r, c, v): rows.append(r); cols.append(c); vals.append(v)

        adv = u_prev is not None

        # ---- u-momentum ----
        for j in range(ny):
            for i in range(nx + 1):
                r = self.Iu(j, i)
                if i == 0 or i == nx:            # no-slip side walls
                    add(r, r, 1.0)
                    continue
                al = self._alpha_u(j, i)
                diag = al + 4.0 * nu / h**2
                add(r, self.Iu(j, i - 1), -nu / h**2)
                add(r, self.Iu(j, i + 1), -nu / h**2)
                # vertical neighbours with zero-gradient ghosts at open ends
                if j > 0: add(r, self.Iu(j - 1, i), -nu / h**2)
                else: diag -= nu / h**2
                if j < ny - 1: add(r, self.Iu(j + 1, i), -nu / h**2)
                else: diag -= nu / h**2
                if adv:
                    up = u_prev[j, i]
                    vp = 0.25 * (v_prev[j, i - 1] + v_prev[j, i]
                                 + v_prev[j + 1, i - 1] + v_prev[j + 1, i])
                    # first-order upwind, Picard-linearised
                    if up >= 0: add(r, self.Iu(j, i - 1), -up / h); diag += up / h
                    else:       add(r, self.Iu(j, i + 1),  up / h); diag -= up / h
                    if vp >= 0:
                        if j > 0: add(r, self.Iu(j - 1, i), -vp / h)
                        diag += vp / h if j > 0 else 0.0
                    else:
                        if j < ny - 1: add(r, self.Iu(j + 1, i), vp / h)
                        diag -= vp / h if j < ny - 1 else 0.0
                add(r, r, diag)
                add(r, self.Ip(j, i), 1.0 / h)
                add(r, self.Ip(j, i - 1), -1.0 / h)

        # ---- v-momentum ----
        for j in range(ny + 1):
            for i in range(nx):
                r = self.Iv(j, i)
                al = self._alpha_v(j, i)
                diag = al + 4.0 * nu / h**2
                if i > 0: add(r, self.Iv(j, i - 1), -nu / h**2)
                else: diag += nu / h**2          # no-slip wall ghost v=-v
                if i < nx - 1: add(r, self.Iv(j, i + 1), -nu / h**2)
                else: diag += nu / h**2
                if j > 0: add(r, self.Iv(j - 1, i), -nu / h**2)
                else: diag -= nu / h**2          # open outlet, zero gradient
                if j < ny: add(r, self.Iv(j + 1, i), -nu / h**2)
                else: diag -= nu / h**2          # open inlet, zero gradient
                if adv:
                    vp = v_prev[j, i]
                    jj = min(max(j, 1), self.ny - 1)
                    up = 0.25 * (u_prev[jj - 1, i] + u_prev[jj - 1, i + 1]
                                 + u_prev[jj, i] + u_prev[jj, i + 1])
                    if vp >= 0:
                        if j > 0: add(r, self.Iv(j - 1, i), -vp / h)
                        diag += vp / h if j > 0 else 0.0
                    else:
                        if j < ny: add(r, self.Iv(j + 1, i), vp / h)
                        diag -= vp / h if j < ny else 0.0
                    if up >= 0:
                        if i > 0: add(r, self.Iv(j, i - 1), -up / h)
                        diag += up / h if i > 0 else 0.0
                    else:
                        if i < nx - 1: add(r, self.Iv(j, i + 1), up / h)
                        diag -= up / h if i < nx - 1 else 0.0
                add(r, r, diag)
                # pressure gradient; boundary pressures sit exactly at the
                # domain faces (distance h/2 to the adjacent cell centre),
                # matching the Darcy solver's half-cell boundary conductance
                if j == 0:
                    add(r, self.Ip(0, i), 2.0 / h)
                    b[r] += 0.0                  # outlet pressure at the face
                elif j == ny:
                    add(r, self.Ip(ny - 1, i), -2.0 / h)
                    b[r] += -self.p_in * 2.0 / h
                else:
                    add(r, self.Ip(j, i), 1.0 / h)
                    add(r, self.Ip(j - 1, i), -1.0 / h)

        # ---- continuity ----
        for j in range(ny):
            for i in range(nx):
                r = self.Ip(j, i)
                add(r, self.Iu(j, i + 1), 1.0)
                add(r, self.Iu(j, i), -1.0)
                add(r, self.Iv(j + 1, i), 1.0)
                add(r, self.Iv(j, i), -1.0)

        A = sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))
        return A, b

    def solve(self, navier=False, n_picard=25, tol=1e-8, relax=0.7):
        A, b = self.assemble()
        x = spla.spsolve(A.tocsc(), b)
        u = x[:self.Nu].reshape(self.ny, self.nx + 1)
        v = x[self.Nu:self.Nu + self.Nv].reshape(self.ny + 1, self.nx)
        p = x[self.Nu + self.Nv:].reshape(self.ny, self.nx)
        info = dict(picard_iters=0, picard_resid=0.0)
        if navier:
            for k in range(n_picard):
                A, b = self.assemble(u, v)
                x = spla.spsolve(A.tocsc(), b)
                un = x[:self.Nu].reshape(self.ny, self.nx + 1)
                vn = x[self.Nu:self.Nu + self.Nv].reshape(self.ny + 1, self.nx)
                pn = x[self.Nu + self.Nv:].reshape(self.ny, self.nx)
                res = max(np.abs(un - u).max(), np.abs(vn - v).max()) \
                    / max(np.abs(vn).max(), 1e-12)
                u = relax * un + (1 - relax) * u
                v = relax * vn + (1 - relax) * v
                p = pn
                info = dict(picard_iters=k + 1, picard_resid=float(res))
                if res < tol:
                    break
        return u, v, p, info

    def div_residual(self, u, v):
        d = (u[:, 1:] - u[:, :-1] + v[1:, :] - v[:-1, :])
        return float(np.abs(d).max() / max(np.abs(v).max(), 1e-12))


def to_face_fluxes(grid, u, v, bc):
    """Convert MAC velocities to the interior/boundary volumetric face fluxes
    consumed by the verified thermal solver (F = u_face * h)."""
    h = grid.h
    faces = grid.interior_faces()
    F = np.zeros(len(faces))
    for idx, (e, nb) in enumerate(faces):
        j, i = divmod(e, grid.nx)
        if nb == e + 1:
            F[idx] = u[j, i + 1] * h
        else:
            F[idx] = v[j + 1, i] * h
    Fb = {}
    for e in bc.inlet_cells:
        i = e % grid.nx
        Fb[e] = -v[grid.ny, i] * h
    for e in bc.outlet_cells:
        i = e % grid.nx
        Fb[e] = v[0, i] * h
    return F, Fb, faces


# ---------------------------------------------------------------------------
# Gate G1: analytic Brinkman channel
# ---------------------------------------------------------------------------
def gate_analytic_channel(nu=0.02, alpha_f=1.0, p_in=1.0):
    """Uniform-drag channel spanning the whole domain, whose no-slip side
    walls are exact (imposed via mirror ghosts, not penalisation). The fully
    developed Brinkman profile under gradient G = dp/dy = p_in / Ly is
        v(x) = -(G/alpha)[1 - cosh(k (x - Lx/2)) / cosh(k Lx/2)],
    with k = sqrt(alpha/nu). The numeric mid-height profile must match."""
    grid = Grid(48, 30)
    nx, ny = grid.nx, grid.ny
    a = np.full((ny, nx), alpha_f)
    fl = BrinkmanFlow(grid, a.ravel(), nu, p_in=p_in)
    u, v, p, _ = fl.solve(navier=False)

    jmid = ny // 2
    G = p_in / grid.Ly
    k = np.sqrt(alpha_f / nu)
    xs = (np.arange(nx) + 0.5) * grid.h
    v_ana = -(G / alpha_f) * (1 - np.cosh(k * (xs - 0.5 * grid.Lx))
                              / np.cosh(k * grid.Lx / 2))
    v_num = 0.5 * (v[jmid, :] + v[jmid + 1, :])
    err = np.linalg.norm(v_num - v_ana) / np.linalg.norm(v_ana)
    ok = err < 0.02
    print(f"[{'PASS' if ok else 'FAIL'}] G1 analytic Brinkman channel: "
          f"L2 profile error {100*err:.2f}% (gate 2%)")
    return ok


# ---------------------------------------------------------------------------
# Thermal evaluation with externally supplied fluxes
# ---------------------------------------------------------------------------
class FlowThermalEvaluator:
    def __init__(self, grid, gb, F, Fb, faces, bc, chip):
        kcond_e = Material.kcond(gb)
        _, AT = solve_thermal(grid, kcond_e, F, Fb, faces,
                              np.zeros(grid.n), bc)
        self.lu = spla.splu(AT.tocsc())
        self.b0 = np.zeros(grid.n)
        for e, fb in Fb.items():
            if fb >= 0.0:
                self.b0[e] += fb * bc.T_in
        self.chip = chip

    def peaks(self, scenarios):
        return np.array([float(np.max(self.lu.solve(self.b0 + Q)[self.chip]))
                         for Q in scenarios])


if __name__ == "__main__":
    gate_analytic_channel()
