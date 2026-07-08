"""
Defensible workload model for risk-averse cold-plate co-optimisation.
Workload distribution generated from a literature-grounded model (see caption):
right-skewed active-core fraction (low-mean, skewed server utilisation),
workload-dependent hotspot location (active-core configuration / core hopping),
overlapping Gaussian core footprints (core-to-core thermal coupling).
Two designs are compared: one optimised for a single static (mean) power map,
one optimised for the CVaR of the workload distribution (warm-started from the
static design). All figures are IEEE-styled vector PDF.
Author: Ashish Gad
"""
import time, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from robust_coldplate import (Grid, build_filter, BC, forward_and_grad,
                              pump_and_grad)
from cvar_study import optimise, cvar_hard

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.3,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.dpi": 300, "figure.dpi": 140})

C_STAT, C_ROB = "#A8322F", "#1F5C7A"


def sample_workloads(grid, K, seed=7, M=6, sig=0.060, P_hi=14.0, P_lo=1.0):
    """Monte-Carlo workload power maps on an M-core die. Two coupled sources
    of uncertainty, both literature-grounded: (i) the active-core fraction u
    is right-skewed with a low mean (server utilisation statistics), and the
    active cluster location is drawn across the die (workload-dependent
    hotspot mobility); (ii) the per-core power amplitude scales with u,
    reflecting DVFS and boost behaviour, so higher utilisation runs hotter
    per core. The amplitude coupling makes the workload support continuous
    rather than the finite set of active-core configurations."""
    rng = np.random.default_rng(seed)
    centres = (np.arange(M) + 0.5) / M
    xf = (np.arange(grid.nx) + 0.5) / grid.nx
    scen, meta = [], []
    for _ in range(K):
        u = rng.beta(1.5, 3.5)
        n = int(max(1, round(u * M)))
        c = rng.uniform(0.12, 0.88)
        act = np.sort(np.argsort(np.abs(centres - c))[:n])
        amp = P_hi * (0.7 + 0.6 * u)     # per-core power rises with utilisation
        prof = P_lo + (amp - P_lo) * sum(
            np.exp(-0.5 * ((xf - centres[a]) / sig)**2) for a in act)
        Q = np.zeros(grid.n); Q[[grid.eid(i, 0) for i in range(grid.nx)]] = prof
        scen.append(Q)
        meta.append(dict(u=float(u), n_act=n, centroid=float(centres[act].mean()),
                         peak=float(prof.max()), total=float(prof.sum()), prof=prof.tolist()))
    return scen, np.full(K, 1.0 / K), meta, centres


def field_of(grid, g, H, bc, Q, chip):
    _, info = forward_and_grad(grid, g, H, 6.0, 0.5, bc, Q, chip, need_grad=False)
    return info["T"], float(np.max(info["T"][chip]))


def peaks_of(grid, g, H, bc, scen, chip):
    return np.array([field_of(grid, g, H, bc, Q, chip)[1] for Q in scen])


def main():
    grid = Grid(40, 26)
    H = build_filter(grid, r=2.5 * grid.h)
    bc = BC(grid, p_in=1.0, T_in=0.0)
    chip = [grid.eid(i, 0) for i in range(grid.nx)]
    K = 12
    scen, w, meta, centres = sample_workloads(grid, K)
    print("active-core counts:", [m["n_act"] for m in meta])
    meanQ = np.mean(np.array(scen), axis=0)
    t0 = time.time()

    gs, gbs = optimise(grid, H, bc, chip, [meanQ], np.array([1.0]), 0.0, 0.0,
                       vol_frac=0.40, n_iter=90, label="static")
    gr, gbr = optimise(grid, H, bc, chip, scen, w, 0.6, 0.0, vol_frac=0.40,
                       n_iter=90, label="robust", gamma0=gs)
    D = {}
    for nm, g, gb in [("static", gs, gbs), ("robust", gr, gbr)]:
        pk = peaks_of(grid, g, H, bc, scen, chip)
        pump = pump_and_grad(grid, g, H, 6.0, 0.5, bc, need_grad=False)
        D[nm] = dict(g=g, gb=gb, peaks=pk, mean=float(np.sum(w * pk)),
                     cvar=cvar_hard(pk, w, 0.6)[0], worst=float(pk.max()), pump=pump)
        print(f"{nm:>8} mean={D[nm]['mean']:.1f} CVaR={D[nm]['cvar']:.1f} "
              f"worst={D[nm]['worst']:.1f} pump={pump:.4f} [{time.time()-t0:.0f}s]")

    sev = int(np.argmax(D["static"]["peaks"]))
    for nm in D:
        T, pkT = field_of(grid, D[nm]["g"], H, bc, scen[sev], chip)
        D[nm]["Tfield"], D[nm]["Tpk_sev"] = T, pkT

    par, gp = [], None
    for vf in [0.22, 0.32, 0.44, 0.56, 0.66]:
        g, gb = optimise(grid, H, bc, chip, scen, w, 0.6, 0.0, vol_frac=vf,
                         n_iter=80, label=f"vf{vf}", gamma0=gp)
        gp = g.copy()
        pk = peaks_of(grid, g, H, bc, scen, chip)
        par.append(dict(vf=vf, cvar=cvar_hard(pk, w, 0.6)[0],
                        pump=pump_and_grad(grid, g, H, 6.0, 0.5, bc, need_grad=False)))
        print(f"  budget={vf} CVaR_T={par[-1]['cvar']:.1f} pump={par[-1]['pump']:.4f} "
              f"[{time.time()-t0:.0f}s]")

    figs(grid, scen, w, meta, centres, D, par, sev)
    json.dump({"meta": [{k: v for k, v in m.items() if k != "prof"} for m in meta],
               "designs": {k: {kk: v[kk] for kk in ("mean", "cvar", "worst", "pump", "Tpk_sev")}
                           for k, v in D.items()}, "pareto": par, "severe": sev},
              open("/home/claude/defensible_summary.json", "w"))
    print("done", round(time.time() - t0), "s")


def figs(grid, scen, w, meta, centres, D, par, sev):
    nx, ny = grid.nx, grid.ny; r = ny / nx
    xf = (np.arange(nx) + 0.5) / nx
    chip = [grid.eid(i, 0) for i in range(nx)]

    def save(fig, stem):
        fig.savefig(f"/home/claude/{stem}.pdf"); fig.savefig(f"/home/claude/{stem}.png", dpi=160)
        plt.close(fig)

    # Fig 1: workload model
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7))
    prof = np.array([m["prof"] for m in meta])
    for p in prof: ax[0].plot(xf, p, color=C_ROB, alpha=0.28, lw=0.9)
    ax[0].plot(xf, prof.mean(0), color=C_STAT, lw=1.9, label="ensemble mean (static target)")
    for cc in centres: ax[0].axvline(cc, color="0.82", ls=":", lw=0.7, zorder=0)
    ax[0].set_title("(a) Monte-Carlo workload power maps")
    ax[0].set_xlabel(r"position on die $x$"); ax[0].set_ylabel("chip heat load")
    ax[0].set_xlim(0, 1); ax[0].legend(loc="upper right"); ax[0].tick_params(top=True, right=True)
    nact = np.array([m["n_act"] for m in meta]); cent = np.array([m["centroid"] for m in meta])
    jit = 0.08 * np.random.default_rng(2).standard_normal(len(nact))
    scp = ax[1].scatter(cent, nact + jit, c=[m["total"] for m in meta], cmap="magma",
                        s=34, edgecolor="0.25", linewidth=0.4)
    ax[1].set_title("(b) Sampled workloads"); ax[1].set_xlabel("hotspot centroid position")
    ax[1].set_ylabel("active-core count"); ax[1].set_yticks(range(1, 7)); ax[1].set_xlim(0, 1)
    ax[1].tick_params(top=True, right=True)
    cb = fig.colorbar(scp, ax=ax[1], pad=0.02); cb.set_label("total heat load", fontsize=8)
    cb.ax.tick_params(labelsize=7); fig.tight_layout(); save(fig, "fig1_workloads")

    # Fig 2: topologies
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7))
    for k, (nm, tt) in enumerate([("static", "Static-map design"),
                                  ("robust", r"Distribution-aware CVaR design")]):
        ax[k].imshow(D[nm]["gb"].reshape(ny, nx), origin="lower", extent=[0, 1, 0, r],
                     cmap="Greys_r", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax[k].set_title(tt, fontsize=9); ax[k].set_xticks([]); ax[k].set_yticks([])
        ax[k].text(0.02, 0.03, f"$\\phi$={D[nm]['gb'].mean():.2f}, pump={D[nm]['pump']:.2f}",
                   transform=ax[k].transAxes, fontsize=7, color=C_STAT,
                   bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    ax[0].annotate("coolant in", xy=(0.5, r*0.99), xytext=(0.5, r*0.80),
                   ha="center", va="center", fontsize=6.5, color=C_ROB,
                   arrowprops=dict(arrowstyle="-|>", color=C_ROB, lw=1.1),
                   bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    ax[0].annotate("coolant out\n+ chip load", xy=(0.5, r*0.01), xytext=(0.5, r*0.19),
                   ha="center", va="center", fontsize=6.5, color=C_STAT,
                   arrowprops=dict(arrowstyle="-|>", color=C_STAT, lw=1.1),
                   bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    fig.suptitle("Optimised cold-plate topologies (coolant = white)", fontsize=9, y=1.05)
    fig.tight_layout(); save(fig, "fig2_designs")

    # Fig 3: severe-workload temperature fields
    m = meta[sev]
    vmax = max(D[nm]["Tfield"].max() for nm in D)
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7)); im = None
    for k, (nm, tt) in enumerate([("static", "Static-map design"),
                                  ("robust", "Distribution-aware CVaR")]):
        T = D[nm]["Tfield"].reshape(ny, nx)
        im = ax[k].imshow(T, origin="lower", extent=[0, 1, 0, r], cmap="inferno",
                          vmin=0, vmax=vmax, aspect="auto")
        ax[k].contour(np.linspace(0, 1, nx), np.linspace(0, r, ny),
                      D[nm]["gb"].reshape(ny, nx), levels=[0.5], colors="#7FD3FF", linewidths=0.8)
        ax[k].set_title(f"{tt}: peak rise {D[nm]['Tpk_sev']:.0f}", fontsize=8.5)
        ax[k].set_xticks([]); ax[k].set_yticks([])
    fig.suptitle(f"Temperature under most severe sampled workload "
                 f"(centroid x={m['centroid']:.2f}, {m['n_act']} active cores)",
                 fontsize=9, y=1.03)
    fig.tight_layout(rect=[0, 0, 0.9, 1])
    cax = fig.add_axes([0.92, 0.13, 0.016, 0.70]); cb = fig.colorbar(im, cax=cax)
    cb.set_label("temperature rise", fontsize=8); cb.ax.tick_params(labelsize=7)
    save(fig, "fig3_fields")

    # Fig 4: exceedance tail + Pareto
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.9))
    for nm, cc, ls, mk, lab in [("static", C_STAT, "--", "s", "static-map design"),
                                ("robust", C_ROB, "-", "o", "distribution-aware CVaR")]:
        pk = np.sort(D[nm]["peaks"])[::-1]; ex = np.arange(1, len(pk)+1)/len(pk)
        ax[0].step(ex, pk, where="post", color=cc, ls=ls, lw=1.6, label=lab)
    ax[0].axvspan(0, 0.4, color="0.88", zorder=0)
    ax[0].text(0.2, ax[0].get_ylim()[0]+8, "CVaR tail\n(worst 40%)", va="bottom",
               ha="center", fontsize=7, color="0.35")
    ax[0].set_title("(a) Peak-temperature exceedance")
    ax[0].set_xlabel("fraction of workloads at least this hot")
    ax[0].set_ylabel("peak chip temperature rise"); ax[0].set_xlim(0, 1)
    ax[0].legend(loc="upper right"); ax[0].tick_params(top=True, right=True)
    ax[0].grid(alpha=0.25, lw=0.4)
    pumps = [p["pump"] for p in par]; cvars = [p["cvar"] for p in par]; vfs = [p["vf"] for p in par]
    ax[1].plot(pumps, cvars, "-o", color=C_ROB, ms=5, mfc="white", mec=C_ROB, mew=1.1)
    for vf, pm, cv in zip(vfs, pumps, cvars):
        ax[1].annotate(f"$\\phi$={vf:.2f}", (pm, cv), fontsize=6.8,
                       textcoords="offset points", xytext=(4, 4))
    ax[1].set_title("(b) Risk-averse temperature vs pumping")
    ax[1].set_xlabel("pumping power")
    ax[1].set_ylabel(r"CVaR of peak temperature ($\alpha=0.6$)")
    ax[1].tick_params(top=True, right=True); ax[1].grid(alpha=0.25, lw=0.4)
    fig.tight_layout(); save(fig, "fig4_risk_pareto")


if __name__ == "__main__":
    main()
