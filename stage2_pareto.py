import numpy as np, time, sys
from robust_coldplate import Grid, build_filter, BC, pump_and_grad
from cvar_study import optimise
from run_defensible import sample_workloads

grid = Grid(40, 26)
H = build_filter(grid, r=2.5*grid.h)
bc = BC(grid, p_in=1.0, T_in=0.0)
chip = [grid.eid(i,0) for i in range(grid.nx)]
scen, w, meta, _ = sample_workloads(grid, 24, seed=7)

budgets = [float(x) for x in sys.argv[1].split(",")]
warm = sys.argv[2] if len(sys.argv) > 2 else None
gp = np.load(warm)["g_last"] if warm else None

t0 = time.time(); out = {}
for vf in budgets:
    g, gb = optimise(grid, H, bc, chip, scen, w, 0.6, 0.0, vol_frac=vf,
                     n_iter=80, label=f"vf{vf}", gamma0=gp)
    gp = g.copy()
    out[f"g_{vf}"] = g; out[f"gb_{vf}"] = gb
    out[f"pump_{vf}"] = pump_and_grad(grid, g, H, 6.0, 0.5, bc, need_grad=False)
    print(f"budget {vf} done [{time.time()-t0:.0f}s]")
out["g_last"] = gp
np.savez(f"/home/claude/stage2_{budgets[0]}.npz", **out)
print("saved")
