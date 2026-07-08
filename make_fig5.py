import numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from robust_coldplate import Grid, build_filter, BC, Material, project, solve_flow, face_fluxes
plt.rcParams.update({
    "font.family":"serif","font.serif":["Times New Roman","STIXGeneral","DejaVu Serif"],
    "mathtext.fontset":"stix","font.size":9,"axes.titlesize":9,"axes.labelsize":9,
    "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"axes.linewidth":0.6,
    "lines.linewidth":1.3,"xtick.direction":"in","ytick.direction":"in",
    "legend.frameon":False,"savefig.bbox":"tight","savefig.dpi":300,
    "figure.dpi":140,"svg.fonttype":"none"})
C_STAT,C_ROB,C_NS = "#A8322F","#1F5C7A","#3E8E5A"

grid=Grid(40,26); nx,ny=grid.nx,grid.ny; r=ny/nx; h=grid.h
H=build_filter(grid,r=2.5*h); bc=BC(grid); s1=np.load("stage1.npz")
NS=np.load("ns_fields.npz"); S=json.load(open("ns_summary.json"))
gb_r=NS["robust_gb"].reshape(ny,nx)

# Darcy cell-centred velocities + chip-approach profile (robust design)
gb=NS["robust_gb"]; kappa=Material.kappa(gb)
p,Ap,faces,kf=solve_flow(grid,kappa,bc); F,Fb=face_fluxes(grid,kappa,p,bc,faces,kf)
ux=np.zeros(grid.n); uy=np.zeros(grid.n); cx=np.zeros(grid.n); cy=np.zeros(grid.n)
v_chip_d=np.zeros(nx)
for idx,(e,nb) in enumerate(faces):
    if nb==e+1: ux[e]+=F[idx]/h; ux[nb]+=F[idx]/h; cx[e]+=1; cx[nb]+=1
    else:
        uy[e]+=F[idx]/h; uy[nb]+=F[idx]/h; cy[e]+=1; cy[nb]+=1
        if e < nx: v_chip_d[e] = F[idx]/h          # face between rows 0 and 1
ux=np.where(cx>0,ux/np.maximum(cx,1),0).reshape(ny,nx)
uy=np.where(cy>0,uy/np.maximum(cy,1),0).reshape(ny,nx)
sp_d=np.hypot(ux,uy)

u_ns=NS["robust_ns_u"]; v_ns=NS["robust_ns_v"]
uc=0.5*(u_ns[:,:-1]+u_ns[:,1:]); vc=0.5*(v_ns[:-1,:]+v_ns[1:,:])
sp_n=np.hypot(uc,vc)
v_chip_s=NS["robust_stokes_v"][1,:]; v_chip_n=v_ns[1,:]

Xc=np.linspace(0.5/nx,1-0.5/nx,nx); Yc=np.linspace(0.5/ny*r,r-0.5/ny*r,ny)
xf=(np.arange(nx)+0.5)/nx
vmax=max(sp_d.max(),sp_n.max())

fig=plt.figure(figsize=(7.16,5.0))
gs=fig.add_gridspec(2,2,height_ratios=[1.05,1],hspace=0.42,wspace=0.28)
axA=fig.add_subplot(gs[0,0]); axB=fig.add_subplot(gs[0,1])
axC=fig.add_subplot(gs[1,0]); axD=fig.add_subplot(gs[1,1])

for ax,spd,U,V,tt in [(axA,sp_d,ux,uy,"(a) Darcy flow (optimisation model)"),
                      (axB,sp_n,uc,vc,"(b) Navier-Stokes-Brinkman, $Re\\approx28$")]:
    im=ax.imshow(np.where(gb_r>0.5,spd,np.nan),origin="lower",extent=[0,1,0,r],
                 cmap="viridis",vmin=0,vmax=vmax,aspect="auto")
    ax.imshow(np.where(gb_r<=0.5,1.0,np.nan),origin="lower",extent=[0,1,0,r],
              cmap=matplotlib.colors.ListedColormap(["#3A3A44"]),aspect="auto")
    Um=np.ma.masked_where(gb_r<0.5,U); Vm=np.ma.masked_where(gb_r<0.5,V)
    ax.streamplot(Xc,Yc,Um,Vm,density=0.7,color="white",linewidth=0.55,
                  arrowsize=0.8,arrowstyle="-|>")
    ax.plot([0,1],[0.004,0.004],color=C_STAT,lw=2.0,solid_capstyle="butt")
    ax.set_title(tt,fontsize=8.6); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0,1); ax.set_ylim(0,r)
cb=fig.colorbar(im,ax=[axA,axB],pad=0.012,fraction=0.03)
cb.set_label("flow speed",fontsize=8); cb.ax.tick_params(labelsize=7)

axC.plot(xf,-v_chip_d,color=C_STAT,ls="--",label="Darcy")
axC.plot(xf,-v_chip_s,color=C_ROB,ls="-",label=f"Stokes ($\\nu$={S['nu_stokes']})")
axC.plot(xf,-v_chip_n,color=C_NS,ls="-.",label=f"Navier-Stokes ($\\nu$={S['nu_ns']})")
axC.set_title("(c) Chip-approach velocity, robust design",fontsize=8.6)
axC.set_xlabel(r"position on die $x$"); axC.set_ylabel("downward velocity at chip row")
axC.set_xlim(0,1); axC.legend(fontsize=7); axC.tick_params(top=True,right=True)
axC.grid(alpha=0.25,lw=0.4)

models=["darcy","stokes","ns"]; lab={"darcy":"Darcy","stokes":"Stokes","ns":"Navier-\nStokes"}
w=0.36; xpos=np.arange(3)
cs=[S["results"]["static"][m]["cvar60"] for m in models]
cr=[S["results"]["robust"][m]["cvar60"] for m in models]
axD.bar(xpos-w/2,cs,w,color=C_STAT,label="static-map design")
axD.bar(xpos+w/2,cr,w,color=C_ROB,label="distribution-aware CVaR")
for k,m in enumerate(models):
    axD.text(k,max(cs[k],cr[k])+28,f"$-${S['improvement_pct'][m]:.1f}%",
             ha="center",fontsize=7.5,color="0.2")
axD.set_xticks(xpos); axD.set_xticklabels([lab[m] for m in models],fontsize=8)
axD.set_ylabel(r"CVaR$_{0.6}$ of peak temperature")
axD.set_title("(d) Design conclusion across flow models",fontsize=8.6)
axD.set_ylim(0,max(cs)*1.16); axD.legend(fontsize=7,loc="upper left")
axD.tick_params(top=True,right=True); axD.grid(alpha=0.25,lw=0.4,axis="y")

for ext in ("pdf","svg","png"):
    fig.savefig(f"/home/claude/fig5_ns_check.{ext}",**(dict(dpi=160) if ext=="png" else {}))
print("fig5 written")
