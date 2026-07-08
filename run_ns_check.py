"""Navier-Stokes validation of the Darcy-based design conclusions.
Both trained designs are re-evaluated with the flow field replaced by
Stokes-Brinkman (viscous shear) and Navier-Stokes-Brinkman (shear + inertia),
holding geometry, pressure drop, and the thermal solver fixed.
Author: Ashish Gad"""
import numpy as np, json, time
from robust_coldplate import (Grid, build_filter, BC, Material, project,
                              solve_flow, face_fluxes)
from run_defensible import sample_workloads
from fast_eval import cvar_eqw
from ns_check import (BrinkmanFlow, to_face_fluxes, gate_analytic_channel,
                      FlowThermalEvaluator)

grid = Grid(40, 26); nx, ny = grid.nx, grid.ny
H = build_filter(grid, r=2.5*grid.h)
bc = BC(grid, p_in=1.0, T_in=0.0)
chip = [grid.eid(i, 0) for i in range(nx)]
s1 = np.load("stage1.npz")
scen_te, _, _, _ = sample_workloads(grid, 1000, seed=101)
scen_100 = scen_te[:100]

ok1 = gate_analytic_channel()
NU_STOKES, NU_NS = 0.02, 0.01
results, fieldstore = {}, {}
t0 = time.time()
for dname, g in [("static", s1["gs"]), ("robust", s1["gr"])]:
    gb = project(np.asarray(H @ g).ravel(), 6.0, 0.5)
    kappa_e = Material.kappa(gb)
    alpha = 1.0 / kappa_e
    results[dname] = {}

    # Darcy (the optimisation model)
    p, Ap, faces, kf = solve_flow(grid, kappa_e, bc)
    F, Fb = face_fluxes(grid, kappa_e, p, bc, faces, kf)
    fe = FlowThermalEvaluator(grid, gb, F, Fb, faces, bc, chip)
    pk = fe.peaks(scen_100)
    results[dname]["darcy"] = dict(
        cvar60=float(cvar_eqw(pk, 0.6)), mean=float(pk.mean()),
        inflow=float(sum(fb for fb in Fb.values() if fb > 0)))
    fieldstore[(dname, "darcy")] = (F, Fb)

    # Stokes-Brinkman and Navier-Stokes-Brinkman
    for mname, nu, navier in [("stokes", NU_STOKES, False),
                              ("ns", NU_NS, True)]:
        fl = BrinkmanFlow(grid, alpha, nu, p_in=bc.p_in)
        u, v, pns, info = fl.solve(navier=navier)
        dres = fl.div_residual(u, v)
        F2, Fb2, faces2 = to_face_fluxes(grid, u, v, bc)
        fe2 = FlowThermalEvaluator(grid, gb, F2, Fb2, faces2, bc, chip)
        pk2 = fe2.peaks(scen_100)
        vmax = float(np.abs(v).max())
        Re = vmax * 0.30 / nu
        results[dname][mname] = dict(
            cvar60=float(cvar_eqw(pk2, 0.6)), mean=float(pk2.mean()),
            inflow=float(sum(fb for fb in Fb2.values() if fb > 0)),
            div_resid=dres, Re_channel=Re, **info)
        fieldstore[(dname, mname)] = (u.copy(), v.copy())
        tag = f"G2 div-free ({dname}/{mname})"
        print(f"[{'PASS' if dres < 1e-9 else 'FAIL'}] {tag}: "
              f"residual {dres:.2e}")
        if navier:
            tag = f"G3 Picard convergence ({dname})"
            okp = info["picard_resid"] < 1e-8
            print(f"[{'PASS' if okp else 'FAIL'}] {tag}: "
                  f"{info['picard_iters']} iters, resid {info['picard_resid']:.2e}, "
                  f"channel Re ~ {Re:.0f}")
    print(f"{dname} done [{time.time()-t0:.0f}s]")

print("\nCVaR60 of peak chip temperature (100 held-out workloads):")
print(f"{'model':>8}{'static':>10}{'robust':>10}{'improvement':>13}{'inflow s/r':>16}")
imps = {}
for m in ("darcy", "stokes", "ns"):
    cs, cr = results["static"][m]["cvar60"], results["robust"][m]["cvar60"]
    imp = 100*(1 - cr/cs); imps[m] = imp
    print(f"{m:>8}{cs:>10.1f}{cr:>10.1f}{imp:>12.1f}%"
          f"{results['static'][m]['inflow']:>9.3f}/"
          f"{results['robust'][m]['inflow']:.3f}")
json.dump(dict(nu_stokes=NU_STOKES, nu_ns=NU_NS, results=results,
               improvement_pct=imps),
          open("/home/claude/ns_summary.json", "w"), indent=1)
np.savez("/home/claude/ns_fields.npz",
         **{f"{d}_{m}_u": fieldstore[(d, m)][0] for d in ("static","robust")
            for m in ("stokes","ns")},
         **{f"{d}_{m}_v": fieldstore[(d, m)][1] for d in ("static","robust")
            for m in ("stokes","ns")},
         robust_gb=project(np.asarray(H @ s1["gr"]).ravel(), 6.0, 0.5),
         static_gb=project(np.asarray(H @ s1["gs"]).ravel(), 6.0, 0.5))
print("saved ns_summary.json, ns_fields.npz")
