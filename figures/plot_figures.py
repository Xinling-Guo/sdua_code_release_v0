"""Publication figures from prepared frozen-result CSVs. No model/statistical fitting.

Usage: python plot_figures.py --only Figure3  (first acceptance stage)
       python plot_figures.py                (all figures)
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

OUT=Path(__file__).resolve().parents[1]; DATA=OUT/'figure_data'; FIG=OUT/'figures'
FIG.mkdir(exist_ok=True)
CORE='#14817C'; SEEN='#416D98'; INK='#28343E'; MUTED='#64717C'; GRID='#E3E8EC'; PALE='#F2F5F7'
W=6.45
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
 'axes.titlesize':9,'xtick.labelsize':7.5,'ytick.labelsize':8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
 'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'savefig.dpi':450,'figure.facecolor':'white','text.color':INK,'axes.labelcolor':INK})

def read(name):return pd.read_csv(DATA/name)
def clean(ax,zero=False):
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',color=GRID,lw=.6,zorder=0);ax.set_axisbelow(True)
    if zero:ax.axvline(0,color=MUTED,lw=.8,zorder=1)
def title(fig,x,y,label,text):fig.text(x,y,f'{label}  {text}',fontsize=9.2,weight='bold',va='top')
def err(ax,x,y,lo,hi,color=INK,marker='o',open_=False):
    ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=marker,color=color,mfc='white' if open_ else color,
                ms=4.2,capsize=2.2,lw=1.0,zorder=3)
def save(fig,name):
    fig.canvas.draw();renderer=fig.canvas.get_renderer(); fw,fh=fig.canvas.get_width_height()
    issues=[]
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            bb=t.get_window_extent(renderer)
            if bb.x0<-.5 or bb.y0<-.5 or bb.x1>fw+.5 or bb.y1>fh+.5:
                # Invisible tick labels outside chosen limits are not drawn by axes.
                if t.axes is not None and t in t.axes.get_xticklabels():continue
                issues.append(t.get_text())
    for ext in ['svg','pdf','png']:fig.savefig(FIG/f'{name}.{ext}',facecolor='white')
    (OUT/'checks'/f'{name}_layout.json').write_text(json.dumps({'width_inches':fig.get_figwidth(),'height_inches':fig.get_figheight(),'word_width_inches':W,'png_dpi':450,'out_of_canvas_text':issues},indent=2))
    print(name, 'layout flags:',issues)
    plt.close(fig)

NAMES={'M0':'Label prior','M1':'Pfam bag','M2':'Pfam + ordered features','M3':'ESM2-8M','650M':'ESM2-650M'}
COND=['baseline_ge1','occurrence_ge2','occurrence_ge5','occurrence_ge10','context_ge2','occurrence_ge10_context_ge2']
# Exact condition keys are taken in source order (the labels below are display-only).
LABELS=['Baseline ≥1','Occurrence ≥2','Occurrence ≥5','Occurrence ≥10','Context ≥2','Occurrence ≥10\n+ context ≥2']

def figure3():
    d=read('primary_results.csv');p=read('paired_650m_results.csv')
    fig=plt.figure(figsize=(W,5.0))
    title(fig,.025,.98,'a','Weighted mean AP');title(fig,.65,.98,'b','Seen − SDUA gap')
    ax=fig.add_axes([.29,.43,.29,.46]); bx=fig.add_axes([.66,.43,.315,.46])
    y=np.arange(5)[::-1]
    roles=['Confirmatory','Corroborating','Corroborating','Diagnostic','Subsequent supplementary']
    for yy,r,role in zip(y,d.itertuples(),roles):
        ax.plot([r.core,r.seen],[yy,yy],color='#C8D0D6',lw=1.4)
        ax.scatter(r.core,yy,color=CORE,s=22,marker='o',zorder=3)
        ax.scatter(r.seen,yy,color=SEEN,s=22,marker='s',zorder=3)
        ax.text(-.04,yy+.09,NAMES[r.model],ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=8)
        ax.text(-.04,yy-.18,role,ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=6.8,color=MUTED)
        err(bx,r.gap,yy,r.lo,r.hi,open_=r.model=='650M')
    for a in [ax,bx]:
        a.set_yticks([]);a.set_ylim(-.5,4.6);clean(a,a is bx);a.axhline(.5,color=GRID,lw=.9)
    ax.set_xlim(0,.82);ax.set_xticks([0,.2,.4,.6,.8]);ax.set_xlabel('Weighted AP')
    bx.set_xlim(-.115,.26);bx.set_xticks([-.1,0,.1,.2]);bx.set_xlabel('AP difference (95% CI)')
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=CORE,label='SDUA'),Line2D([],[],marker='s',ls='',color=SEEN,label='Seen')],
               loc='upper left',bbox_to_anchor=(.28,.95),ncol=2,frameon=False,fontsize=7,columnspacing=1)
    title(fig,.025,.315,'c','Paired comparison: ESM2-650M − ESM2-8M')
    cx=fig.add_axes([.40,.095,.575,.155])
    for yy,r in zip([2,1,0],p.itertuples()):err(cx,r.estimate,yy,r.lo,r.hi,marker='D' if yy==0 else 'o')
    cx.set_yticks([2,1,0],['SDUA AP gain','Seen AP gain','Change in seen − SDUA gap']);cx.set_ylim(-.6,2.6)
    cx.set_xlim(-.12,.12);cx.set_xticks([-.1,-.05,0,.05,.1]);cx.set_xlabel('Paired AP difference (95% CI)');clean(cx,True)
    save(fig,'Figure3')

def rounded(ax,x,y,w,h,text,color=PALE,fs=8,white=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.025',
                               facecolor=color,edgecolor='none'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,color='white' if white else INK)

def figure1():
    fig=plt.figure(figsize=(W,5.9))
    title(fig,.025,.98,'a','Exposure condition (schematic)')
    ax=fig.add_axes([.03,.58,.44,.35]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    colors={'A':'#476D91','B':'#B58941','C':'#875F94','D':'#458C7B'}
    def chain(x,y,letters):
        ax.plot([x-.035,x+.15*(len(letters)-1)+.105],[y,y],color=MUTED,lw=1,zorder=1)
        for i,c in enumerate(letters):rounded(ax,x+i*.15,y-.055,.105,.11,c,colors[c],8,True)
    ax.text(0,.96,'Actual supervised train',fontsize=8,weight='bold')
    chain(.07,.79,'AB');chain(.55,.79,'DC')
    ax.text(0,.61,'Test: architecture-seen',fontsize=8,color=SEEN,weight='bold');chain(.12,.48,'AB')
    ax.text(0,.32,'Test: SDUA',fontsize=8,color=CORE,weight='bold');chain(.12,.19,'ADC')
    ax.text(0,.005,'A, D, C seen; A–D–C absent from train + validation.',fontsize=6.7)
    title(fig,.55,.98,'b','Exact-architecture overlap')
    bx=fig.add_axes([.59,.64,.375,.25]);ov=read('overlap.csv').set_index('split')
    for y,split,label,col in [(1,'ordinary','Ordinary',MUTED),(0,'low_identity','Low identity',CORE)]:
        r=ov.loc[split];v=r.rate*100;bx.barh(y,v,height=.35,color=col)
        bx.text(0,y+.26,label,fontsize=8,va='center')
        bx.text(98,y,f'{int(r.numerator_architecture_seen_train):,}/{int(r.denominator_label_eligible_multidomain_test):,}\n({v:.2f}%)',ha='right',va='center',fontsize=7)
    bx.set(xlim=(0,100),ylim=(-.6,1.6),yticks=[],xlabel='Test units with train-seen architecture (%)');bx.xaxis.label.set_fontsize(7)
    bx.set_xticks([0,50,100]);clean(bx)
    fig.text(.59,.55,'Separate split-specific populations',fontsize=7,color=MUTED)
    title(fig,.025,.505,'c','Final evaluation cohorts')
    cx=fig.add_axes([.03,.055,.46,.39]);cx.set(xlim=(0,1),ylim=(0,1));cx.axis('off')
    steps=[('9,400','All components seen'),('419','GO eligible'),('408','Validation-unseen'),('406','Non-fragment SDUA')]
    for i,(n,txt) in enumerate(steps):
        y=.79-i*.20
        rounded(cx,.02,y,.54,.15,n+'  '+txt,CORE if i==3 else PALE,7.1,i==3)
        if i<3:cx.annotate('',xy=(.29,y-.045),xytext=(.29,y),arrowprops={'arrowstyle':'->','color':MUTED,'lw':.8})
    rounded(cx,.65,.39,.32,.27,'Seen\n466 proteins\n146 architectures',SEEN,7.7,True)
    cx.text(.29,.035,'235 architectures\n404 positive-weight units',ha='center',va='top',fontsize=7,color=CORE)
    cx.text(.81,.29,'Same low-ID\ntest pool',ha='center',fontsize=7,color=MUTED)
    title(fig,.55,.505,'d','Novelty among 406 SDUA units')
    dx=fig.add_axes([.61,.12,.32,.28]);nov=read('novelty.csv').set_index('category')['n']
    keys=['new_family_combination','same_unordered_family_set_multiplicity_difference','multiset_seen_order_only']
    for y,k,label,c in zip([2,1,0],keys,['Domain-identity combination','Multiplicity-associated','Order-only'],[CORE,'#B58941','#875F94']):
        n=int(nov[k]);dx.barh(y,n,height=.30,color=c);dx.text(0,y+.25,label,fontsize=7.1)
        dx.text(n+5,y,f'{n} ({n/406:.1%})',va='center',fontsize=7)
    dx.set(xlim=(0,450),ylim=(-.55,2.6),yticks=[],xlabel='SDUA proteins');dx.set_xticks([0,200,400]);clean(dx)
    save(fig,'Figure1')

BAL_LABELS=['Log length','Nearest-train identity*','Query coverage*','Target coverage*','No qualifying train hit',
 'Log minimum family support','Log minimum context diversity','Log GO-label count','Log minimum GO support',
 'Log median GO support','Log train-species frequency']
def balance_labels(d):
    return BAL_LABELS+[s.replace('stratum=','').replace('|',' domains · ') for s in d.covariate.iloc[11:]]

def figure2():
    d=read('balance.csv');pop=read('population.csv');fig=plt.figure(figsize=(W,6.2))
    title(fig,.025,.985,'a','Balance across all measured covariates')
    ax=fig.add_axes([.40,.285,.55,.635]);ys=np.arange(len(d))[::-1]
    ax.scatter(d.raw_smd_all_406_466.abs(),ys,s=19,facecolors='white',edgecolors=MUTED,label='Raw',zorder=3)
    ax.scatter(d.overlap_weighted_smd.abs(),ys,s=18,color=CORE,label='Overlap weighted',zorder=3)
    for y,r in zip(ys,d.itertuples()):
        if np.isfinite(r.overlap_weighted_smd):ax.plot([abs(r.raw_smd_all_406_466),abs(r.overlap_weighted_smd)],[y,y],color=GRID,lw=.8,zorder=1)
        else:ax.text(.61,y,'NA',fontsize=6.8,va='center',color=MUTED)
    ax.set_yticks(ys,balance_labels(d),fontsize=7);ax.set_ylim(-.8,len(d)-.2);ax.set_xlim(-.015,.67)
    ax.set_xlabel('Absolute standardized mean difference');ax.set_xticks([0,.2,.4,.6]);ax.axhline(13.5,color=GRID,lw=1)
    clean(ax);ax.legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1.0),fontsize=7)
    title(fig,.025,.185,'b','Population size and effective sample size')
    bx=fig.add_axes([.08,.045,.86,.105]);bx.axis('off')
    cells=[[('SDUA' if r.group=='core_sdua' else 'Seen'),str(r.n),str(r.positive_weight_n),f'{r.ESS:.1f}'] for r in pop.itertuples()]
    t=bx.table(cellText=cells,colLabels=['Group','Cohort n','Positive-weight n','ESS'],loc='center',cellLoc='center',colWidths=[.25,.23,.29,.23]);t.auto_set_font_size(False);t.set_fontsize(8);t.scale(1,1.25)
    for (r,c),cell in t.get_celld().items():cell.set_edgecolor('white');cell.set_facecolor(PALE if r==0 else 'white')
    save(fig,'Figure2')

def exposure_axes(fig,rect,models,counts=True):
    d=read('exposure_results.csv');conds=d.condition.drop_duplicates().tolist();n=len(models)
    # Rect is full panel area; first 48% is condition and sample information.
    x,y,w,h=rect;left=w*.49 if counts else w*.27;gap=w*.027;pw=(w-left-gap*(n-1))/n
    for j,m in enumerate(models):
        ax=fig.add_axes([x+left+j*(pw+gap),y,pw,h]);sub=d[d.model==m].set_index('condition')
        for i,c in enumerate(conds):
            r=sub.loc[c];err(ax,r.weighted_seen_minus_core_gap,5-i,r.ci95_lower,r.ci95_upper,color=INK)
        ax.set(xlim=(-.12,.38),ylim=(-.55,5.55),yticks=[]);ax.set_xticks([0,.2]);clean(ax,True)
        ax.axhline(1.5,color=GRID,lw=1);ax.set_title(NAMES[m],fontsize=8,pad=8)
        if j==0:
            for i,c in enumerate(conds):
                yy=y+h*((5-i+.55)/6.1)
                fig.text(x,yy,LABELS[i],fontsize=7,va='center')
                if counts:
                    r=sub.loc[c]
                    fig.text(x+w*.265,yy,f'{r.core_proteins}/{r.seen_proteins}',fontsize=6.8,va='center',ha='center')
                    fig.text(x+w*.40,yy,f'{r.core_ESS:.1f}/{r.seen_ESS:.1f}',fontsize=6.8,va='center',ha='center')
    if counts:
        fig.text(x+w*.265,y+h+.04,'n',fontsize=7,ha='center')
        fig.text(x+w*.40,y+h+.04,'ESS',fontsize=7,ha='center')
        fig.text(x+w*.33,y+h+.017,'SDUA / seen',fontsize=6.6,color=MUTED,ha='center')
    fig.text(x+left+(w-left)/2,y-.06,'Seen − SDUA AP gap (95% CI)',ha='center',fontsize=8)

def figure4():
    fig=plt.figure(figsize=(W,6.0));title(fig,.025,.98,'a','Single-architecture influence: deletion ranges, not CIs')
    d=read('influence_ranges.csv');ax=fig.add_axes([.29,.66,.65,.24])
    keys=['M1_Pfam_bag','M2_Pfam_bag_order','M3_ESM2_8M'];labs=['Pfam bag','Pfam + ordered features','ESM2-8M']
    for y,k in zip([2,1,0],keys):
        for offset,g,col in [(.13,'core_sdua',CORE),(-.13,'seen_reference',SEEN)]:
            r=d[(d.model==k)&(d.group_removed==g)].iloc[0]
            ax.plot([r.lo,r.hi],[y+offset,y+offset],lw=3,color=col,solid_capstyle='butt')
            ax.plot(r.gap,y+offset,'|',ms=9,color=INK)
    ax.set(yticks=[2,1,0],yticklabels=labs,xlim=(.05,.17),ylim=(-.5,2.6),xlabel='Weighted seen − SDUA AP gap');ax.set_yticklabels(labs,fontsize=7)
    ax.set_xticks([.06,.09,.12,.15]);clean(ax)
    handles=[Line2D([],[],color=CORE,lw=3,label='Delete SDUA architecture'),Line2D([],[],color=SEEN,lw=3,label='Delete seen architecture')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.98,.945),frameon=False,ncol=2,fontsize=6.8)
    title(fig,.025,.50,'b','Component-exposure sensitivity (post-outcome exploratory)')
    exposure_axes(fig,[.025,.10,.95,.30],['M1','M2','M3'])
    save(fig,'Figure4')

def figure5():
    fig=plt.figure(figsize=(W,5.6));title(fig,.025,.98,'a','From Pfam cohorts to the ECOD-concordant intersection')
    ax=fig.add_axes([.03,.735,.94,.18]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    for yy,group,nums,c in [(.63,'SDUA',[406,387,229],CORE),(.17,'Seen',[466,447,309],SEEN)]:
        ax.text(0,yy+.07,group,fontsize=8,weight='bold',color=c)
        for x,n in zip([.22,.52,.82],nums):rounded(ax,x-.08,yy-.045,.16,.23,str(n),c,9,True)
        for x1,x2 in [(.31,.43),(.61,.73)]:ax.annotate('',xy=(x2,yy+.07),xytext=(x1,yy+.07),arrowprops={'arrowstyle':'->','color':MUTED,'lw':.8})
    for x,s in zip([.22,.52,.82],['Pfam cohort','Valid H-group architecture','Selected intersection']):ax.text(x,1.04,s,fontsize=7,ha='center')
    fig.text(.13,.69,'Selected intersection: 227/309 positive-weight units; ESS 184.6/235.1 (SDUA/seen)',fontsize=7)
    title(fig,.025,.615,'b','Performance on the same selected proteins')
    ec=read('ecod_results.csv');mp=read('matched_pfam_results.csv');primary=read('primary_results.csv').set_index('model')
    records=[]
    for label,key in [('Pfam bag (M1)','M1_Pfam_bag'),('Pfam + ordered (M2)','M2_Pfam_bag_order')]:
        r=mp[(mp.model==key)&(mp.group=='contrast')].iloc[0];records.append((label,r.weighted_seen_minus_core_gap,r.ci95_lower,r.ci95_upper,'o'))
    contrasts=ec[ec.group=='contrast']
    for r in contrasts.itertuples():
        label={'E1_ECOD_H_bag':'ECOD bag (E1)','E2_ECOD_H_bag_order':'ECOD + ordered (E2)','M3_ESM2_8M_REUSED':'ESM2-8M (reused)'}[r.model]
        records.append((label,r.weighted_seen_minus_sdua_gap,r.ci95_lower,r.ci95_upper,'D'))
    bx=fig.add_axes([.34,.12,.62,.43]);y=list(range(7))[::-1]
    for yy,rec in zip(y,records):
        label,g,lo,hi,m=rec;err(bx,g,yy,lo,hi,marker=m)
    for yy,m in [(1,'M1'),(0,'M2')]:
        r=primary.loc[m];err(bx,r.gap,yy,r.lo,r.hi,color=MUTED,open_=True)
    labels=[r[0] for r in records]+['M1: full 406/466','M2: full 406/466']
    bx.set(yticks=y,yticklabels=labels,ylim=(-.55,6.55),xlim=(-.015,.34),xlabel='Seen − SDUA AP gap (95% CI)');bx.set_yticklabels(labels,fontsize=7.3)
    bx.set_xticks([0,.1,.2,.3]);clean(bx,True);bx.axhline(1.5,color=GRID,lw=1)
    fig.text(.025,.025,'Filled: selected 229/309 population. Open: full-cohort context. See caption for analysis roles.',fontsize=7,color=MUTED)
    save(fig,'Figure5')

def figures1s():
    d=read('attrition_source.csv').set_index('stage');stages=[
      ('Reviewed Swiss-Prot','total reviewed Swiss-Prot proteins'),
      ('Pfam / QC valid','Pfam-mapped / QC-valid architecture proteins'),
      ('Clean multidomain','clean multidomain proteins, all domain counts'),
      ('Clean 2–6-domain subset','clean multidomain proteins with 2-6 domains')]
    fig,ax=plt.subplots(figsize=(W,3.0));fig.subplots_adjust(left=.32,right=.96,bottom=.20,top=.88)
    for y,(lab,key) in enumerate(stages):
        n=int(d.loc[key,'proteins']);ax.barh(3-y,n,height=.48,color=CORE if y==3 else '#91A9BB')
        ax.text(n+8000,3-y,f'{n:,}',fontsize=8,va='center')
    ax.set(yticks=[3,2,1,0],yticklabels=[a for a,b in stages],xlabel='Accession records',xlim=(0,700000));ax.set_xticks([0,200000,400000,600000],['0','200,000','400,000','600,000']);clean(ax)
    title(fig,.025,.98,'','Upstream population census');save(fig,'FigureS1')

def figures2s():
    d=read('balance.csv');fig=plt.figure(figsize=(W,6.1));title(fig,.025,.985,'','Signed balance and nearest-hit missingness')
    ax=fig.add_axes([.40,.13,.43,.74]);ys=np.arange(len(d))[::-1]
    ax.scatter(d.raw_smd_all_406_466,ys+.16,s=14,facecolors='white',edgecolors=MUTED,label='Raw')
    shared=d.shared_strata_unweighted_smd.copy();shared[d.overlap_weighted_smd.isna()]=np.nan
    ax.scatter(shared,ys,s=13,marker='s',color='#BE9141',label='Shared, unweighted')
    ax.scatter(d.overlap_weighted_smd,ys-.16,s=13,color=CORE,label='Overlap weighted')
    ax.set(yticks=ys,ylim=(-.7,len(d)-.3),xlim=(-.66,.55),xlabel='Signed SMD (SDUA − seen)');ax.set_yticklabels(balance_labels(d),fontsize=7)
    clean(ax,True);ax.axhline(13.5,color=GRID,lw=1)
    for y,r in zip(ys,d.itertuples()):
        fig.text(.92,.13+.74*(y+.7)/(len(d)+.4),f'{r.core_missing_n}/{r.seen_missing_n}',ha='center',va='center',fontsize=6.7)
        if pd.isna(r.overlap_weighted_smd):ax.text(.39,y,'NA†',fontsize=6.5,va='center',color=MUTED)
    fig.text(.92,.90,'Missing\nSDUA/seen',ha='center',fontsize=7)
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.965),ncol=3,frameon=False,fontsize=6.8)
    fig.text(.025,.035,'* Hit-conditioned raw values use observed cases; weighted values use frozen imputation.\n† Nonshared weighted contrasts excluded; degenerate shared zeros are not plotted as balance.',fontsize=7,color=MUTED)
    save(fig,'FigureS2')

def figures3s():
    d=read('architecture_influence.csv');fig,axs=plt.subplots(4,2,figsize=(W,6.5),sharex='col',sharey=True)
    fig.subplots_adjust(left=.14,right=.97,bottom=.10,top=.90,hspace=.28,wspace=.17)
    keys=['P0_label_prior','M1_Pfam_bag','M2_Pfam_bag_order','M3_ESM2_8M']
    for i,(key,label) in enumerate(zip(keys,['M0 prior','M1 bag','M2 ordered','ESM2-8M'])):
        for j,(g,col) in enumerate([('core_sdua',CORE),('seen_reference',SEEN)]):
            ax=axs[i,j];s=d[(d.model==key)&(d.group_removed==g)].sort_values('primary_gap_change_after_deletion')
            ax.scatter(np.arange(1,len(s)+1),s.primary_gap_change_after_deletion,s=5,color=col,linewidths=0)
            ax.axhline(0,color=MUTED,lw=.6);ax.grid(axis='y',color=GRID,lw=.5)
            ax.set_ylim(-.018,.018);ax.set_yticks([-.015,0,.015]);ax.tick_params(labelsize=7)
            if j==0:ax.set_ylabel(label+'\nΔ weighted gap',fontsize=7)
            if i==0:ax.set_title('Delete SDUA architecture' if j==0 else 'Delete seen architecture',fontsize=8)
            if i==3:ax.set_xlabel('Architecture rank by signed change',fontsize=7)
    title(fig,.025,.99,'','Complete leave-one-architecture-out effects (not confidence intervals)');save(fig,'FigureS3')

def figures4s():
    d=read('exposure_concentration.csv');conds=d.condition.drop_duplicates().tolist()
    fig,axs=plt.subplots(2,2,figsize=(W,5.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.32,right=.97,bottom=.13,top=.86,hspace=.37,wspace=.12)
    for ax,col,title_ in zip(axs.flat,['architecture_largest_share','architecture_top10_share','component_largest_share','component_top10_share'],
                           ['Largest architecture','Top 10 architectures','Largest sequence component','Top 10 sequence components']):
        for g,colour,offset,marker in [('core_sdua',CORE,.10,'o'),('seen_reference',SEEN,-.10,'s')]:
            s=d[d.group==g].set_index('condition');ax.scatter([s.loc[c,col]*100 for c in conds],np.arange(6)[::-1]+offset,color=colour,s=18,marker=marker)
        ax.set(yticks=np.arange(6)[::-1],ylim=(-.5,5.6),xlim=(0,100));ax.set_yticklabels(LABELS,fontsize=7);ax.set_xticks([0,25,50,75,100]);ax.set_title(title_,fontsize=8);clean(ax)
    for ax in axs[1]:ax.set_xlabel('Share of retained proteins (%)',fontsize=7)
    title(fig,.025,.985,'','Concentration across exposure subsets (post-outcome exploratory)')
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=CORE,label='SDUA'),Line2D([],[],ls='',marker='s',color=SEEN,label='Seen')],loc='upper center',bbox_to_anchor=(.65,.945),ncol=2,frameon=False,fontsize=7)
    save(fig,'FigureS4')

def figures5s():
    d=read('exposure_results.csv');conds=d.condition.drop_duplicates().tolist();fig,axs=plt.subplots(2,2,figsize=(W,5.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.32,right=.97,bottom=.12,top=.88,hspace=.32,wspace=.15)
    for ax,m in zip(axs.flat,['M0','M1','M2','M3']):
        s=d[d.model==m].set_index('condition')
        for y,c in zip(range(5,-1,-1),conds):
            r=s.loc[c];err(ax,r.weighted_seen_minus_core_gap,y,r.ci95_lower,r.ci95_upper)
        ax.set(yticks=np.arange(6)[::-1],ylim=(-.55,5.55),xlim=(-.22,.38));ax.set_yticklabels(LABELS,fontsize=7);ax.set_xticks([-.1,0,.1,.2,.3]);ax.set_title(NAMES[m],fontsize=8);clean(ax,True)
        ax.axhline(1.5,color=GRID,lw=.8)
    fig.text(.65,.035,'Seen − SDUA AP gap (95% two-way CI)',ha='center',fontsize=8)
    title(fig,.025,.98,'','Full exposure results (post-outcome exploratory)');save(fig,'FigureS5')

def figures6s():
    d=read('ecod_coverage.csv').set_index('split_group');groups=['train','validation','core_sdua','seen_reference']
    fig,ax=plt.subplots(figsize=(W,3.2));fig.subplots_adjust(left=.25,right=.97,bottom=.20,top=.86)
    for y,g in zip([3,2,1,0],groups):
        r=d.loc[g];ax.barh(y,100*r.valid_architecture_coverage,height=.48,color=CORE if g=='core_sdua' else SEEN if g=='seen_reference' else '#91A9BB')
        ax.text(3,y,f'{int(r.with_valid_h_architecture):,} / {int(r.frozen_units):,}',fontsize=8,color='white',weight='bold',va='center')
        ax.text(101,y,f'{r.valid_architecture_coverage:.1%}',fontsize=8,va='center')
    ax.set(yticks=[3,2,1,0],yticklabels=['Supervised train','Validation','SDUA','Seen'],xlim=(0,114),xlabel='Valid H-group architecture coverage (%)');ax.set_xticks([0,25,50,75,100]);clean(ax)
    title(fig,.025,.98,'','ECOD coverage in the fixed groups');save(fig,'FigureS6')

def figures7s():
    d=read('component_sizes.csv').sequence_representatives.sort_values(ascending=False).to_numpy()
    fig=plt.figure(figsize=(W,3.3));title(fig,.025,.98,'a','All saved components');title(fig,.55,.98,'b','Ten largest components')
    ax=fig.add_axes([.12,.22,.34,.62]);ax.plot(np.arange(1,len(d)+1),d,color=INK,lw=1);ax.set(xscale='log',yscale='log',xlabel='Component rank',ylabel='Sequence units');ax.set_xlim(.9,45000);ax.set_ylim(.8,10000);ax.set_xticks([1,100,10000]);ax.set_yticks([1,10,100,1000,10000]);ax.grid(color=GRID,lw=.5)
    bx=fig.add_axes([.60,.22,.36,.62]);bx.barh(np.arange(10)[::-1],d[:10],color='#91A9BB',height=.65)
    bx.set(yticks=np.arange(10)[::-1],yticklabels=[str(i) for i in range(1,11)],xlabel='Sequence units',ylabel='Rank',xlim=(0,9000));bx.set_xticks([0,4000,8000]);clean(bx)
    for yy,n in zip(np.arange(10)[::-1],d[:10]):bx.text(n+120,yy,f'{n:,}',va='center',fontsize=6.5)
    fig.text(.50,.045,f'{len(d):,} components; {d.sum():,} units; largest = {d[0]:,} ({d[0]/d.sum():.2%})',ha='center',fontsize=8)
    save(fig,'FigureS7')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--only',default='all');args=parser.parse_args()
    funcs={'Figure3':figure3,'Figure1':figure1,'Figure2':figure2,'Figure4':figure4,'Figure5':figure5,
           'FigureS1':figures1s,'FigureS2':figures2s,'FigureS3':figures3s,'FigureS4':figures4s,
           'FigureS5':figures5s,'FigureS6':figures6s,'FigureS7':figures7s}
    for name,func in funcs.items():
        if args.only in ['all',name]:func()
