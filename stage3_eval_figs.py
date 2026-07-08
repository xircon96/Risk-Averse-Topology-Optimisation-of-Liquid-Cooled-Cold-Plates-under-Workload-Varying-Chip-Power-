"""Stage 3: out-of-sample evaluation with bootstrap confidence intervals, and
all publication figures (PDF + SVG + PNG). Designs come from stages 1-2, all
trained with the frozen-eps smoothed-CVaR objective.
Author: Ashish Gad"""
import numpy as np, json, datetime, scipy
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from robust_coldplate import (Grid, build_filter, BC, Material, project,
                              solve_flow, face_fluxes, forward_and_grad)
from cvar_study import cvar_hard
from run_defensible import sample_workloads
from fast_eval import FastEvaluator, cvar_eqw

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman","STIXGeneral","DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.3,
    "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "figure.dpi": 140,
    "svg.fonttype": "none"})
C_STAT, C_ROB = "#A8322F", "#1F5C7A"

ALPHA = 0.6
K_TEST = 1000
B = 8000

# self-check of the vectorised CVaR against the reference implementation
_rng = np.random.default_rng(9)
for _ in range(200):
    K_ = int(_rng.integers(5, 60))
    x_ = _rng.uniform(0, 1000, K_)
    if _rng.random() < 0.5:                       # include tied values
        x_[_rng.integers(0, K_)] = x_[_rng.integers(0, K_)]
    ref = cvar_hard(x_, np.full(K_, 1.0/K_), ALPHA)[0]
    assert abs(cvar_eqw(x_, ALPHA) - ref) < 1e-9 * max(ref, 1.0)
print("cvar_eqw verified against cvar_hard (200 random cases incl. ties)")

grid = Grid(40, 26); nx, ny = grid.nx, grid.ny; r = ny/nx
H = build_filter(grid, r=2.5*grid.h)
bc = BC(grid, p_in=1.0, T_in=0.0)
chip = [grid.eid(i,0) for i in range(nx)]
xf = (np.arange(nx)+0.5)/nx

s1 = np.load("stage1.npz")
srcs = {0.22:"stage2_0.22.npz", 0.32:"stage2_0.22.npz", 0.44:"stage2_0.44.npz",
        0.56:"stage2_0.56.npz", 0.66:"stage2_0.56.npz"}
budgets = sorted(srcs)
pareto_g = {vf: np.load(srcs[vf])[f"g_{vf}"] for vf in budgets}
pareto_pump = {vf: float(np.load(srcs[vf])[f"pump_{vf}"]) for vf in budgets}

scen_tr, w_tr, meta_tr, centres = sample_workloads(grid, 24, seed=7)
scen_te, _, meta_te, _ = sample_workloads(grid, K_TEST, seed=101)
print(f"test ensemble: K = {K_TEST} (independent seed)")

fe_s = FastEvaluator(grid, s1["gs"], H, bc, chip)
fe_r = FastEvaluator(grid, s1["gr"], H, bc, chip)
pk_s, pk_r = fe_s.peaks(scen_te), fe_r.peaks(scen_te)
pk_s_tr, pk_r_tr = fe_s.peaks(scen_tr), fe_r.peaks(scen_tr)
pk_par = {vf: FastEvaluator(grid, pareto_g[vf], H, bc, chip).peaks(scen_te)
          for vf in budgets}

rng = np.random.default_rng(0)
idx = rng.integers(0, K_TEST, size=(B, K_TEST))
def ci(a): lo, hi = np.percentile(a, [2.5, 97.5]); return [float(lo), float(hi)]
def stats_of(pk):
    R = pk[idx]
    return {"mean": dict(value=float(pk.mean()), ci=ci(R.mean(axis=1))),
            "CVaR60": dict(value=float(cvar_eqw(pk, ALPHA)),
                           ci=ci(cvar_eqw(R, ALPHA))),
            "P95": dict(value=float(np.percentile(pk, 95)),
                        ci=ci(np.percentile(R, 95, axis=1))),
            "worst": float(pk.max())}
report = {"static": stats_of(pk_s), "robust": stats_of(pk_r)}
Rs, Rr = pk_s[idx], pk_r[idx]
diff = {"mean": dict(value=float(pk_s.mean()-pk_r.mean()),
                     ci=ci(Rs.mean(axis=1)-Rr.mean(axis=1))),
        "CVaR60": dict(value=float(cvar_eqw(pk_s,ALPHA)-cvar_eqw(pk_r,ALPHA)),
                       ci=ci(cvar_eqw(Rs,ALPHA)-cvar_eqw(Rr,ALPHA))),
        "P95": dict(value=float(np.percentile(pk_s,95)-np.percentile(pk_r,95)),
                    ci=ci(np.percentile(Rs,95,axis=1)-np.percentile(Rr,95,axis=1)))}
par_val = {vf: float(cvar_eqw(pk_par[vf], ALPHA)) for vf in budgets}
par_ci = {vf: ci(cvar_eqw(pk_par[vf][idx], ALPHA)) for vf in budgets}

print(f"\nOUT-OF-SAMPLE (K={K_TEST}), 95% bootstrap CIs (B={B}):")
for nm in ("static","robust"):
    q = report[nm]
    print(f"  {nm:>7}: mean {q['mean']['value']:.1f} {q['mean']['ci']} | "
          f"CVaR60 {q['CVaR60']['value']:.1f} {q['CVaR60']['ci']} | "
          f"P95 {q['P95']['value']:.1f} {q['P95']['ci']} | worst {q['worst']:.1f}")
print("  paired static-robust differences:")
for fn, d in diff.items():
    print(f"    {fn}: {d['value']:+.1f} [{d['ci'][0]:+.1f},{d['ci'][1]:+.1f}]")
rel = 100*diff["CVaR60"]["value"]/report["static"]["CVaR60"]["value"]
print(f"  relative CVaR60 reduction: {rel:.1f}%")
print(f"  in-sample check: CVaR60 static {cvar_eqw(pk_s_tr,ALPHA):.1f} "
      f"robust {cvar_eqw(pk_r_tr,ALPHA):.1f}")

sev = int(np.argmax(pk_s))
fields = {}
for nm, g in [("static", s1["gs"]), ("robust", s1["gr"])]:
    _, info = forward_and_grad(grid, g, H, 6.0, 0.5, bc, scen_te[sev], chip,
                               need_grad=False)
    fields[nm] = info["T"]

def velocities(g):
    gb = project(np.asarray(H @ g).ravel(), 6.0, 0.5)
    kappa_e = Material.kappa(gb)
    p, Ap, faces, kf = solve_flow(grid, kappa_e, bc)
    F, Fb = face_fluxes(grid, kappa_e, p, bc, faces, kf)
    vx = np.zeros(grid.n); vy = np.zeros(grid.n)
    cx = np.zeros(grid.n); cy = np.zeros(grid.n)
    for i,(e,nb) in enumerate(faces):
        if nb == e+1: vx[e]+=F[i]; vx[nb]+=F[i]; cx[e]+=1; cx[nb]+=1
        else: vy[e]+=F[i]; vy[nb]+=F[i]; cy[e]+=1; cy[nb]+=1
    for e, fb in Fb.items():
        vy[e] += -abs(fb); cy[e] += 1
    vx = np.where(cx>0, vx/np.maximum(cx,1), 0).reshape(ny,nx)
    vy = np.where(cy>0, vy/np.maximum(cy,1), 0).reshape(ny,nx)
    return gb.reshape(ny,nx), vx, vy

gb_s, vxs, vys = velocities(s1["gs"])
gb_r, vxr, vyr = velocities(s1["gr"])

def save(fig, stem):
    for ext in ("pdf","svg","png"):
        fig.savefig(f"/home/claude/{stem}.{ext}",
                    **(dict(dpi=160) if ext=="png" else {}))
    plt.close(fig)

# ---- Fig 1 ----
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7))
prof = np.array([m["prof"] for m in meta_tr])
for p_ in prof: ax[0].plot(xf, p_, color=C_ROB, alpha=0.22, lw=0.85)
ax[0].plot(xf, prof.mean(0), color=C_STAT, lw=1.9, label="ensemble mean (static target)")
for cc in centres: ax[0].axvline(cc, color="0.82", ls=":", lw=0.7, zorder=0)
ax[0].set_title(r"(a) Training workload power maps ($K=24$)")
ax[0].set_xlabel(r"position on die $x$"); ax[0].set_ylabel("chip heat load")
ax[0].set_xlim(0,1); ax[0].legend(loc="upper right"); ax[0].tick_params(top=True, right=True)
cen = np.array([m["centroid"] for m in meta_te]); na = np.array([m["n_act"] for m in meta_te])
tot = np.array([m["total"] for m in meta_te])
jit = 0.13*np.random.default_rng(2).standard_normal(len(na))
scp = ax[1].scatter(cen, na+jit, c=tot, cmap="magma", s=6, alpha=0.7, linewidths=0)
ax[1].set_title(rf"(b) Independent test ensemble ($K={K_TEST}$)")
ax[1].set_xlabel("hotspot centroid position"); ax[1].set_ylabel("active-core count")
ax[1].set_yticks(range(1,7)); ax[1].set_xlim(0,1); ax[1].tick_params(top=True, right=True)
cb = fig.colorbar(scp, ax=ax[1], pad=0.02); cb.set_label("total heat load", fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.tight_layout(); save(fig, "fig1_workloads")

# ---- Fig 2 ----
cmap_des = LinearSegmentedColormap.from_list("des", ["#3A3A44", "#CFE9F5"])
Xc = np.linspace(0.5/nx, 1-0.5/nx, nx); Yc = np.linspace(0.5/ny*r, r-0.5/ny*r, ny)
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45),
                       gridspec_kw=dict(width_ratios=[1,1,1.06]))
for k,(gb2,vx,vy,tt,pmp) in enumerate([
        (gb_s,vxs,vys,"(a) Static-map design",float(s1["pump_s"])),
        (gb_r,vxr,vyr,"(b) Distribution-aware CVaR",float(s1["pump_r"]))]):
    ax[k].imshow(gb2, origin="lower", extent=[0,1,0,r], cmap=cmap_des,
                 vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    sp = np.sqrt(vx**2+vy**2)
    U = np.ma.masked_where(gb2<0.5, vx); V = np.ma.masked_where(gb2<0.5, vy)
    ax[k].streamplot(Xc, Yc, U, V, density=0.75, color="#0F3D57",
                     linewidth=1.6*(sp/max(sp.max(),1e-12))+0.25,
                     arrowsize=1.0, arrowstyle="-|>")
    ax[k].plot([0,1],[0.004,0.004], color=C_STAT, lw=2.2, solid_capstyle="butt")
    ax[k].set_title(tt, fontsize=8.6)
    ax[k].set_xticks([]); ax[k].set_yticks([]); ax[k].set_xlim(0,1); ax[k].set_ylim(0,r)
    ax[k].text(0.985, 0.03, f"pump {pmp:.2f}", transform=ax[k].transAxes,
               fontsize=6.6, ha="right", color="#0F3D57",
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
d = gb_r - gb_s
im = ax[2].imshow(d, origin="lower", extent=[0,1,0,r], cmap="RdBu",
                  vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
ax[2].plot([0,1],[0.004,0.004], color=C_STAT, lw=2.2, solid_capstyle="butt")
ax[2].set_title("(c) Coolant relocation", fontsize=8.6)
ax[2].set_xticks([]); ax[2].set_yticks([]); ax[2].set_xlim(0,1); ax[2].set_ylim(0,r)
cb = fig.colorbar(im, ax=ax[2], pad=0.03, fraction=0.05, ticks=[-1,0,1])
cb.ax.set_yticklabels(["metal\nadded","no\nchange","coolant\nadded"], fontsize=6)
ax[0].annotate("coolant in", xy=(0.30, r*0.985), xytext=(0.30, r*0.78),
               ha="center", fontsize=6.4, color="#0F3D57",
               arrowprops=dict(arrowstyle="-|>", color="#0F3D57", lw=1.0),
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
ax[0].annotate("chip heat load", xy=(0.72, 0.012), xytext=(0.72, r*0.22),
               ha="center", fontsize=6.4, color=C_STAT,
               arrowprops=dict(arrowstyle="-|>", color=C_STAT, lw=1.0),
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
fig.suptitle("Optimised cold-plate topologies with Darcy streamlines "
             "(blue = coolant, grey = metal)", fontsize=9, y=1.04)
fig.tight_layout(); save(fig, "fig2_designs")

# ---- Fig 3 ----
vmax = max(fields[nm].max() for nm in fields)
m = meta_te[sev]
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7)); im = None
for k,(nm,tt) in enumerate([("static","Static-map design"),
                            ("robust","Distribution-aware CVaR")]):
    T = fields[nm].reshape(ny, nx)
    pk = float(np.max(T[0,:]))
    im = ax[k].imshow(T, origin="lower", extent=[0,1,0,r], cmap="inferno",
                      vmin=0, vmax=vmax, aspect="auto")
    ax[k].contour(Xc, Yc, (gb_s if nm=="static" else gb_r), levels=[0.5],
                  colors="#7FD3FF", linewidths=0.8)
    ax[k].set_title(f"{tt}: peak rise {pk:.0f}", fontsize=8.5)
    ax[k].set_xticks([]); ax[k].set_yticks([])
fig.suptitle(f"Most severe test workload (centroid x={m['centroid']:.2f}, "
             f"{m['n_act']} active cores) — out of sample", fontsize=9, y=1.03)
fig.tight_layout(rect=[0,0,0.9,1])
cax = fig.add_axes([0.92, 0.13, 0.016, 0.70]); cb = fig.colorbar(im, cax=cax)
cb.set_label("temperature rise", fontsize=8); cb.ax.tick_params(labelsize=7)
save(fig, "fig3_fields")

# ---- Fig 4 ----
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.9))
qs = np.linspace(0.002, 0.998, 300)
for nm, pk, cc, ls, lab in [("static",pk_s,C_STAT,"--","static-map design"),
                            ("robust",pk_r,C_ROB,"-","distribution-aware CVaR")]:
    curve = np.quantile(pk, 1-qs)
    boot = np.quantile(pk[idx[:1500]], 1-qs, axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=1)
    ax[0].fill_between(qs, lo, hi, color=cc, alpha=0.16, lw=0)
    ax[0].plot(qs, curve, color=cc, ls=ls, lw=1.6, label=lab)
ax[0].axvspan(0, 1-ALPHA, color="0.90", zorder=0)
ax[0].text((1-ALPHA)/2, ax[0].get_ylim()[0]+10, "CVaR tail (worst 40%)",
           ha="center", va="bottom", fontsize=7, color="0.35")
ax[0].set_title(rf"(a) Peak-temperature exceedance, $K={K_TEST}$ (95% bands)")
ax[0].set_xlabel("fraction of workloads at least this hot")
ax[0].set_ylabel("peak chip temperature rise"); ax[0].set_xlim(0,1)
ax[0].legend(loc="upper right"); ax[0].tick_params(top=True, right=True)
ax[0].grid(alpha=0.25, lw=0.4)
pumps = [pareto_pump[vf] for vf in budgets]
vals = [par_val[vf] for vf in budgets]
errs = np.array([[par_val[vf]-par_ci[vf][0] for vf in budgets],
                 [par_ci[vf][1]-par_val[vf] for vf in budgets]])
ax[1].errorbar(pumps, vals, yerr=errs, fmt="-o", color=C_ROB, ms=5,
               mfc="white", mec=C_ROB, mew=1.1, capsize=2.5, elinewidth=0.9)
for vf, pm, cv in zip(budgets, pumps, vals):
    ax[1].annotate(f"$\\phi$={vf:.2f}", (pm, cv), fontsize=6.8,
                   textcoords="offset points", xytext=(5,4))
ax[1].set_title("(b) Temperature vs pumping (95% CIs)")
ax[1].set_xlabel("pumping power")
ax[1].set_ylabel(rf"CVaR of peak temperature ($\alpha={ALPHA}$)")
ax[1].tick_params(top=True, right=True); ax[1].grid(alpha=0.25, lw=0.4)
fig.tight_layout(); save(fig, "fig4_risk_pareto")

manifest = dict(
    date=str(datetime.date.today()), numpy=np.__version__,
    scipy=scipy.__version__, grid=[nx, ny], filter_radius="2.5 h",
    beta_max=6.0, eta=0.5, pnorm_P=12, vol_frac=0.40, alpha=ALPHA,
    K_train=24, seed_train=7, K_test=K_TEST, seed_test=101,
    bootstrap_B=B, bootstrap_seed=0,
    eps_policy="frozen at first evaluation per optimisation run",
    optimiser="optimality criteria, move 0.10, warm-started continuation")
json.dump(dict(manifest=manifest, report=report, paired_diff=diff,
               relative_cvar_reduction_percent=rel,
               pareto={str(vf): dict(pump=pareto_pump[vf], cvar=par_val[vf],
                                     ci=par_ci[vf]) for vf in budgets},
               severe=dict(index=sev, centroid=m["centroid"], n_act=m["n_act"])),
          open("/home/claude/confidence_summary.json","w"), indent=1)
print("\nfigures (pdf+svg+png) + confidence_summary.json written")
