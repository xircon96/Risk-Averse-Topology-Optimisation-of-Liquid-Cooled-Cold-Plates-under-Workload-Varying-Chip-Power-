import numpy as np, time
from robust_coldplate import Grid, build_filter, BC, pump_and_grad
from cvar_study import optimise
from run_defensible import sample_workloads

grid = Grid(40, 26)
H = build_filter(grid, r=2.5*grid.h)
bc = BC(grid, p_in=1.0, T_in=0.0)
chip = [grid.eid(i,0) for i in range(grid.nx)]

K_TRAIN = 24
scen, w, meta, centres = sample_workloads(grid, K_TRAIN, seed=7)
print("train ensemble: K =", K_TRAIN, "| active-core counts:",
      [m["n_act"] for m in meta])
meanQ = np.mean(np.array(scen), axis=0)

t0 = time.time()
gs, gbs = optimise(grid, H, bc, chip, [meanQ], np.array([1.0]), 0.0, 0.0,
                   vol_frac=0.40, n_iter=90, label="static")
print(f"static done [{time.time()-t0:.0f}s]")
gr, gbr = optimise(grid, H, bc, chip, scen, w, 0.6, 0.0, vol_frac=0.40,
                   n_iter=90, label="robust", gamma0=gs)
print(f"robust done [{time.time()-t0:.0f}s]")
np.savez("/home/claude/stage1.npz", gs=gs, gbs=gbs, gr=gr, gbr=gbr,
         pump_s=pump_and_grad(grid, gs, H, 6.0, 0.5, bc, need_grad=False),
         pump_r=pump_and_grad(grid, gr, H, 6.0, 0.5, bc, need_grad=False))
print("saved stage1.npz")
