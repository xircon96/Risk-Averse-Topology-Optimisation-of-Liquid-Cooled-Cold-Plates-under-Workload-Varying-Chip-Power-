"""Training-seed replicate: retrain the CVaR design on an independent training
ensemble (seed 13) and evaluate on the same held-out test set. If the headline
improvement is real, it must survive the change of training draw.
Author: Ashish Gad"""
import numpy as np, json
from robust_coldplate import Grid, build_filter, BC
from cvar_study import optimise
from run_defensible import sample_workloads
from fast_eval import FastEvaluator, cvar_eqw

grid = Grid(40, 26)
H = build_filter(grid, r=2.5*grid.h)
bc = BC(grid, p_in=1.0, T_in=0.0)
chip = [grid.eid(i,0) for i in range(grid.nx)]
s1 = np.load("stage1.npz")

scen13, w13, _, _ = sample_workloads(grid, 24, seed=13)
meanQ13 = np.mean(np.array(scen13), axis=0)
gs13, _ = optimise(grid, H, bc, chip, [meanQ13], np.array([1.0]), 0.0, 0.0,
                   vol_frac=0.40, n_iter=90, label="static-13")
gr13, _ = optimise(grid, H, bc, chip, scen13, w13, 0.6, 0.0, vol_frac=0.40,
                   n_iter=90, label="robust-13", gamma0=gs13)

scen_te, _, _, _ = sample_workloads(grid, 1000, seed=101)
out = {}
for nm, g in [("static_seed7", s1["gs"]), ("robust_seed7", s1["gr"]),
              ("static_seed13", gs13), ("robust_seed13", gr13)]:
    pk = FastEvaluator(grid, g, H, bc, chip).peaks(scen_te)
    out[nm] = dict(mean=float(pk.mean()), cvar60=float(cvar_eqw(pk, 0.6)),
                   worst=float(pk.max()))
imp7 = 100*(1 - out["robust_seed7"]["cvar60"]/out["static_seed7"]["cvar60"])
imp13 = 100*(1 - out["robust_seed13"]["cvar60"]/out["static_seed13"]["cvar60"])
print(f"\nout-of-sample CVaR60 improvement, robust vs static:")
print(f"  training seed  7: {imp7:.1f}%")
print(f"  training seed 13: {imp13:.1f}%")
json.dump(dict(designs=out, improvement_pct=dict(seed7=imp7, seed13=imp13)),
          open("/home/claude/replicate_summary.json","w"), indent=1)
print("saved replicate_summary.json")
