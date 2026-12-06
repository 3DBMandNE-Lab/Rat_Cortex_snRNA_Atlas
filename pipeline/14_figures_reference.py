"""Robustness figures for the rat adult cortex snRNA reference (static PNG+PDF, light mode)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import warnings,numpy as np,pandas as pd,anndata as ad,matplotlib as mpl,matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings('ignore')
R=ROOT; F=f'{R}/figures'
# ---- palette (reference instance; validated: 3 class slots pass all-pairs)
INK,INK2,GRID,AXIS='#191919','#666666','#e7e7e7','#c2c2c2'
CLASS_COL={'Glutamatergic':'#257de0','GABAergic':'#f47230','Non-neuronal':'#00b894'}
SEQ=LinearSegmentedColormap.from_list('blue',['#ffffff','#cce3fd','#9dc8f7','#6aabf1','#338ced','#2370cd','#1757ac','#0e3d7e'])
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica Neue','Helvetica','Arial','DejaVu Sans'],'font.size':8,
 'axes.edgecolor':AXIS,'axes.linewidth':0.6,'axes.labelcolor':INK2,'xtick.color':INK2,'ytick.color':INK2,'text.color':INK,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':300,'savefig.bbox':'tight','pdf.fonttype':42})
def save(fig,name): fig.savefig(f'{F}/{name}.png'); fig.savefig(f'{F}/{name}.pdf'); plt.close(fig)
c=ad.read_h5ad(f'{R}/reference/FINAL_rat_cortex_adult_sn_reference.h5ad')
o=c.obs; U=c.obsm['X_umap']; Z=c.obsm['X_scANVI']
ORDER=['L2/3 IT','L4/5 IT','L5 IT','L6 IT','L6 IT Car3','L2/3 IT ENTl','L5 ET','L5/6 NP','L6 CT','L6b',
       'Pvalb','Sst','Sst Chodl','Vip/Sncg','Lamp5','Astro','Oligo','OPC','Microglia/PVM','Endo','SMC-Peri','VLMC']
ORDER=[s for s in ORDER if s in set(o.subclass.astype(str))]+[s for s in sorted(set(o.subclass.astype(str))) if s not in ORDER]
STUDY_INFO={'GSE213978':'motor ctx','GSE253358':'OFC','GSE268359':'OFC','GSE253672':'cortex','GSE262970':'auditory ctx','GSE267559':'PFC','GSE292745':'visual ctx','GSE303115':'cortex','GSE346845':'PFC'}
studies=sorted(o.study.unique())
rng=np.random.default_rng(0); perm=rng.permutation(len(o))
# ---- Fig A: UMAP, class colour + direct subclass labels
fig,ax=plt.subplots(figsize=(6.2,5.6))
cols=o['class'].map(CLASS_COL).values
ax.scatter(U[perm,0],U[perm,1],s=0.4,c=cols[perm],linewidths=0,rasterized=True)
for s in ORDER:
    m=(o.subclass.astype(str)==s).values; x,y=np.median(U[m],0)
    ax.text(x,y,s,fontsize=6.5,ha='center',va='center',color=INK,bbox=dict(boxstyle='round,pad=0.15',fc='white',ec='none',alpha=0.75))
ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('UMAP 1');ax.set_ylabel('UMAP 2')
h=[plt.Line2D([],[],marker='o',ls='',ms=5,color=v,label=f'{k} ({(o["class"]==k).sum():,})') for k,v in CLASS_COL.items()]
ax.legend(handles=h,frameon=False,loc='upper left',bbox_to_anchor=(1,1),labelcolor=INK2)
ax.set_title(f'Rat adult cortex snRNA reference — {len(o):,} nuclei, {o["sample"].nunique()} libraries, {len(studies)} studies',loc='left',fontsize=9)
save(fig,'A_umap_subclass')
# ---- Fig B: per-study highlight small multiples
n=len(studies); nc=3; nr=int(np.ceil(n/nc))
fig,axs=plt.subplots(nr,nc,figsize=(7.2,2.4*nr))
for ax,st in zip(axs.flat,studies):
    m=(o.study==st).values
    ax.scatter(U[:,0],U[:,1],s=0.2,c='#e7e7e7',linewidths=0,rasterized=True)
    ax.scatter(U[m,0],U[m,1],s=0.3,c='#257de0',linewidths=0,rasterized=True)
    ax.set_title(f'{st} · {STUDY_INFO.get(st,"")}\n{m.sum():,} nuclei · {o.loc[m,"sample"].nunique()} libraries',fontsize=7,loc='left',color=INK)
    ax.set_xticks([]);ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
for ax in list(axs.flat)[n:]: ax.axis('off')
fig.suptitle('Each study spans the shared cell-type space (study in blue, all nuclei in gray)',x=0.02,ha='left',fontsize=9)
fig.tight_layout(); save(fig,'B_umap_by_study')
# ---- Fig C: subclass x study heatmap (nuclei counts, log scale) + n studies supporting
ct=pd.crosstab(o.subclass.astype(str),o.study).reindex(ORDER)
ct.to_csv(f'{F}/C_subclass_by_study_counts.csv')
nsup=(ct>=20).sum(1)
fig,ax=plt.subplots(figsize=(6.4,6.2))
im=ax.imshow(np.log10(ct.values+1),cmap=SEQ,aspect='auto',vmin=0,vmax=np.log10(ct.values.max()+1))
ax.set_xticks(range(len(ct.columns)));ax.set_xticklabels([f'{s}\n{STUDY_INFO.get(s,"")}' for s in ct.columns],rotation=60,ha='right',fontsize=6.5)
ax.set_yticks(range(len(ct)));ax.set_yticklabels(ct.index,fontsize=7)
for i,v in enumerate(nsup.values): ax.text(len(ct.columns)-0.3,i,f'{v}/{len(ct.columns)}',va='center',fontsize=6.5,color=INK2)
ax.text(len(ct.columns)-0.3,-1,'studies\n≥20 nuclei',fontsize=6.5,color=INK2,va='bottom')
for sp in ax.spines.values(): sp.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.03,pad=0.12); cb.set_label('nuclei (log10)',color=INK2); cb.outline.set_visible(False)
ax.set_title('Every subclass is supported by multiple independent studies',loc='left',fontsize=9)
save(fig,'C_subclass_by_study')
# ---- Fig D: integration — study mixing (normalized entropy) & label purity per subclass
k=30; nn=NearestNeighbors(n_neighbors=k+1).fit(Z); _,I=nn.kneighbors(Z); I=I[:,1:]
st=o.study.astype(str).values; lab=o.subclass.astype(str).values
purity=(lab[I]==lab[:,None]).mean(1)
codes,uniq=pd.factorize(st); P=np.zeros((len(o),len(uniq)))
for j in range(k): P[np.arange(len(o)),codes[I[:,j]]]+=1/k
H=-(np.where(P>0,P*np.log(P),0)).sum(1)
exp={}
for s in ORDER:
    m=lab==s; q=pd.Series(st[m]).value_counts(normalize=True).values; exp[s]=-(q*np.log(q)).sum()
mix=pd.Series(H/np.maximum(pd.Series(lab).map(exp).values,1e-9),index=o.index)
D=pd.DataFrame({'mixing':mix.groupby(lab).median(),'purity':pd.Series(purity).groupby(lab).median(),'n':pd.Series(lab).value_counts()}).reindex(ORDER)
D.to_csv(f'{F}/D_integration_metrics.csv')
fig,axs=plt.subplots(1,2,figsize=(7.2,5.2),sharey=True)
y=np.arange(len(D))[::-1]
for ax,col,title,xl in [(axs[0],'mixing','Study mixing within subclass','observed / expected neighbor-study entropy'),(axs[1],'purity','Label coherence','fraction of 30 neighbors with same label')]:
    ax.barh(y,D[col].values,height=0.62,color='#257de0')
    ax.set_xlim(0,1.05); ax.xaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title,loc='left',fontsize=8.5); ax.set_xlabel(xl,fontsize=7)
    ax.axvline(1,color=AXIS,lw=0.8)
axs[0].set_yticks(y);axs[0].set_yticklabels(D.index,fontsize=7)
lo=D.mixing.idxmin(); axs[0].text(D.mixing[lo]+0.02,y[list(D.index).index(lo)],f'{D.mixing[lo]:.2f}',va='center',fontsize=6.5,color=INK2)
fig.suptitle('Studies mix within cell types; cell types stay separate',x=0.02,ha='left',fontsize=9)
fig.tight_layout(); save(fig,'D_integration_metrics')
# ---- Fig E: independent validation vs GSE267559 author labels
au=pd.read_csv(f'{R}/reference/GSE267559_author_labels.tsv',sep='\t',index_col=0)
j=o.join(au,how='inner'); t=pd.crosstab(j.author_cell_type,j.subclass.astype(str))
t=t.reindex(columns=[s for s in ORDER if s in t.columns]); t=t.loc[[r for r in ['Pyr II/III','Pyr IV','Pyr V','Pyr VI.1','Pyr VI.2','Int Vip-','Int Vip+','Astro','Oligo','OPC','Micro','Endo','Stromal','Mixed.1','Mixed.2'] if r in t.index]]
tn=t.div(t.sum(1),axis=0); tn.to_csv(f'{F}/E_author_vs_reference_rownorm.csv'); t.to_csv(f'{F}/E_author_vs_reference_counts.csv')
fig,ax=plt.subplots(figsize=(7.0,4.6))
im=ax.imshow(tn.values,cmap=SEQ,vmin=0,vmax=1,aspect='auto')
ax.set_xticks(range(tn.shape[1]));ax.set_xticklabels(tn.columns,rotation=60,ha='right',fontsize=6.5)
ax.set_yticks(range(tn.shape[0]));ax.set_yticklabels([f'{r} (n={t.loc[r].sum():,})' for r in tn.index],fontsize=6.5)
for i in range(tn.shape[0]):
    jx=int(np.argmax(tn.values[i])); v=tn.values[i,jx]
    ax.text(jx,i,f'{v:.0%}',ha='center',va='center',fontsize=5.5,color='white' if v>0.5 else INK)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlabel('reference subclass (transferred from Allen mouse taxonomy)'); ax.set_ylabel('GSE267559 author annotation (independent)')
cb=fig.colorbar(im,ax=ax,fraction=0.03,pad=0.02); cb.set_label('fraction of author cluster',color=INK2); cb.outline.set_visible(False)
ax.set_title('Agreement with an independent rat annotation (top cell per row labelled)',loc='left',fontsize=9)
save(fig,'E_author_label_agreement')
# ---- Fig F: marker dot plot
MK=['Slc17a7','Cux2','Rorb','Rspo1','Deptor','Osr1','Car3','Bcl11b','Pou3f1','Tshz2','Foxp2','Syt6','Nxph4','Ccn2','Gad1','Pvalb','Sst','Chodl','Nos1','Vip','Lamp5','Ndnf',
    'Aqp4','Gfap','Mog','Mobp','Pdgfra','P2ry12','Cx3cr1','Flt1','Vtn','Kcnj8','Dcn','Slc6a13']
gn=pd.Series(c.var.gene_name.values,index=c.var_names)
mk=[g for g in MK if (gn==g).any()]; miss=[g for g in MK if g not in mk]
X=c.layers['counts'].tocsr(); tot=np.asarray(X.sum(1)).ravel()
E={};Pf={}
for g in mk:
    v=np.asarray(X[:,c.var_names.get_loc(gn.index[gn==g][0])].todense()).ravel()
    ln=np.log1p(v/tot*1e4); E[g]=pd.Series(ln).groupby(lab).mean(); Pf[g]=pd.Series(v>0).groupby(lab).mean()
E=pd.DataFrame(E).reindex(ORDER); Pf=pd.DataFrame(Pf).reindex(ORDER); Es=E/E.max()
fig,ax=plt.subplots(figsize=(8.6,5.6))
yy,xx=np.meshgrid(np.arange(len(ORDER)),np.arange(len(mk)),indexing='ij')
sc_=ax.scatter(xx.ravel(),yy.ravel(),s=(Pf.values.ravel()*60),c=Es.values.ravel(),cmap=SEQ,vmin=0,vmax=1,edgecolors='none')
ax.set_xticks(range(len(mk)));ax.set_xticklabels(mk,rotation=60,ha='right',fontsize=6.5,style='italic')
ax.set_yticks(range(len(ORDER)));ax.set_yticklabels(ORDER,fontsize=7); ax.invert_yaxis()
ax.set_xlim(-0.6,len(mk)-0.4); ax.grid(True,color=GRID,lw=0.4); ax.set_axisbelow(True)
for sp in ax.spines.values(): sp.set_visible(False)
cb=fig.colorbar(sc_,ax=ax,fraction=0.025,pad=0.01); cb.set_label('mean expression (scaled per gene)',color=INK2); cb.outline.set_visible(False)
for f_ in [0.25,0.5,1.0]: ax.scatter([],[],s=f_*60,c='#9c9c9c',label=f'{int(f_*100)}%')
ax.legend(title='% nuclei detected',frameon=False,loc='upper left',bbox_to_anchor=(1.08,0.35),fontsize=6.5,title_fontsize=6.5,labelcolor=INK2)
ax.set_title('Canonical rat marker genes confirm the transferred labels',loc='left',fontsize=9)
save(fig,'F_marker_dotplot')
E.round(3).to_csv(f'{F}/F_marker_mean_log_expr.csv'); Pf.round(3).to_csv(f'{F}/F_marker_frac_detected.csv')
print('markers missing from reference gene set:',miss)
print(D.round(3).to_string())
print('author agreement (top cell per row):'); print(tn.max(1).round(2).to_string())
