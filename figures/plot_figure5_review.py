"""Export Figure 5 from the archived cohort counts, group means and cluster intervals."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "rendered"
OUT.mkdir(exist_ok=True)
cov = pd.read_csv(DATA / "ecod_coverage.csv").set_index("split_group")
ec = pd.read_csv(DATA / "ecod_results.csv").set_index(["model","group"])
mp = pd.read_csv(DATA / "matched_pfam_results.csv").set_index(["model","group"])
full = pd.read_csv(DATA / "primary_results.csv").set_index("model")
core = "#B44E0E"
seen = "#3b6695"
ink, muted, faint = "#23344a", "#51667a", "#eaf0f3"
plt.rcParams.update({"font.family":"Liberation Sans", "font.size":10, "text.color":ink,
                     "svg.fonttype":"none", "axes.unicode_minus":True})
fig = plt.figure(figsize=(9.2,7.5),facecolor="white")
def txt(x,y,s,**kw):
    return fig.text(x,y,s,va="center",**kw)
def box(x,y,w,h,c):
    p=Rectangle((x,y),w,h,transform=fig.transFigure,facecolor=c,edgecolor="none",zorder=0)
    fig.add_artist(p)
def stage_title(y,s):
    box(.025,y-.016,.949,.032,"#edf3f6")
    txt(.037,y,s,weight="bold",size=10)

txt(.025,.965,"a   Selection of the Pfam–ECOD concordant subset",size=15,weight="bold")
txt(.025,.923,"Bar length shows the percentage retained from each original Pfam cohort.",size=10,color=muted)
stages=[("Starting Pfam cohort","frozen_units"),("Valid ECOD H-group architecture","with_valid_h_architecture"),
        ("2–6 nonoverlapping ECOD domains","clean_multidomain_2_6"),("Same exposure group under ECOD","replication_members")]
ys=[.826,.780,.734,.688]
for (name,_),y in zip(stages,ys):
    txt(.031,y,name,size=10,weight="bold" if y==ys[-1] else "normal")
for grp,color,left,name,n in [("core_sdua",core,.378,"Core SDUA",406),("seen_reference",seen,.689,"Seen reference",466)]:
    row=cov.loc[grp+"_replication"]
    denom=int(row.frozen_units)
    assert denom==n
    txt(left,.875,name,weight="bold",color=color,size=11)
    vals=[int(row[key]) for _,key in stages]
    assert vals==sorted(vals,reverse=True)
    assert vals[-1]==int(ec.loc[("E1_ECOD_H_bag",grp),"proteins"])
    for val,y in zip(vals,ys):
        width=.152
        box(left,y-.006,width,.012,faint)
        box(left,y-.006,width*val/denom,.012,color)
        txt(left+width+.010,y,f"{val}  ({val/denom:.0%})" if val==denom else f"{val}  ({val/denom:.1%})",size=9.6)
positives=[]; ess=[]
for grp in ("core_sdua","seen_reference"):
    r=ec.loc[("E1_ECOD_H_bag",grp)]
    positives.append(str(int(r.positive_weight_proteins)))
    ess.append(f"{r.weighted_ESS:.1f}")
    assert np.isclose(r.weighted_ESS,mp.loc[("M1_Pfam_bag",grp),"ESS"])
txt(.031,.638,f"Selected proteins with positive weight: {' / '.join(positives)}     ·     Effective sample size: {' / '.join(ess)}  (SDUA / seen)",size=9.2,color=muted)

txt(.025,.567,"b   Performance in the selected intersection and full Pfam cohorts",size=15,weight="bold")
stage_title(.474,"Selected intersection  ·  229 SDUA / 309 seen")
stage_title(.224,"Full Pfam cohorts  ·  406 SDUA / 466 seen")
txt(.035,.519,"Predictor",weight="bold",size=10)
txt(.418,.537,"Weighted mean AP",ha="center",weight="bold",size=10)
txt(.368,.511,"SDUA",ha="center",color=core,weight="bold",size=9)
txt(.469,.511,"Seen",ha="center",color=seen,weight="bold",size=9)
txt(.701,.52,"Seen − SDUA gap (95% CI)",ha="center",weight="bold",size=10)
txt(.934,.52,"Gap",ha="center",weight="bold",size=10)
records=[]
for key,label,table,gapcol,marker in [
    ("M1_Pfam_bag","M1 · Pfam bag",mp,"weighted_seen_minus_core_gap","o"),
    ("M2_Pfam_bag_order","M2 · Pfam + order",mp,"weighted_seen_minus_core_gap","o"),
    ("E1_ECOD_H_bag","E1 · ECOD bag",ec,"weighted_seen_minus_sdua_gap","D"),
    ("E2_ECOD_H_bag_order","E2 · ECOD + order",ec,"weighted_seen_minus_sdua_gap","D"),
    ("M3_ESM2_8M_REUSED","ESM2-8M (reused predictions)",ec,"weighted_seen_minus_sdua_gap","D")]:
    s=table.loc[(key,"contrast")]
    g1,g2=[table.loc[(key,group)] for group in ("core_sdua","seen_reference")]
    ncol="selected_proteins" if table is mp else "proteins"
    assert [g1[ncol],g2[ncol],g1.positive_weight_proteins,g2.positive_weight_proteins]==[229,309,227,309]
    records.append((label,g1.weighted_AP,g2.weighted_AP,s[gapcol],s.ci95_lower,s.ci95_upper,marker,True))
for key,label in [("M1","M1 · Pfam bag"),("M2","M2 · Pfam + order")]:
    r=full.loc[key]
    records.append((label,r.core,r.seen,r.gap,r.lo,r.hi,"o",False))
bottom,top=.112,.452
ax=fig.add_axes([.546,bottom,.339,top-bottom],facecolor="none")
ax.set(xlim=(-.017,.316),ylim=(bottom,top),xticks=[0,.1,.2,.3],yticks=[])
for name,spine in ax.spines.items(): spine.set_visible(name=="bottom")
ax.spines["bottom"].set_color("#91a2af")
ax.tick_params(axis="x",colors=muted,labelsize=9,length=3)
for lo_y,hi_y in [(.257,.452),(.112,.201)]:
    ax.vlines(0,lo_y,hi_y,color="#92a2af",lw=1)
ys=[.435,.394,.353,.312,.271,.183,.142]
for (label,a,b,g,lo,hi,marker,selected),y in zip(records,ys):
    assert np.isclose(b-a,g) and -.017<=lo<=g<=hi<=.316
    txt(.035,y,label,size=10)
    txt(.368,y,f"{a:.3f}",ha="center",size=10,color=core)
    txt(.469,y,f"{b:.3f}",ha="center",size=10,color=seen)
    txt(.934,y,f"{g:+.4f}",ha="center",size=10)
    color=ink if selected else muted
    ax.hlines(y,lo,hi,color=color,lw=1.4)
    ax.plot([lo,hi],[y,y],"|",color=color,ms=6)
    ax.plot(g,y,marker,ms=5.7,mec=color,mfc=color if selected else "white",mew=1.2)
txt(.031,.060,"Circles: Pfam analyses (filled, intersection; open, full cohorts). Diamonds: ECOD analyses, including reused ESM2 predictions.",size=9.1,color=muted)
txt(.031,.032,"The intersection reuses Pfam predictions on a subset of the original proteins, with the same functional labels.",size=9.1,color=muted)
fig.savefig(OUT / "Figure5_ecod_intersection_and_performance.svg")
fig.savefig(OUT / "Figure5_ecod_intersection_and_performance.png", dpi=320)
