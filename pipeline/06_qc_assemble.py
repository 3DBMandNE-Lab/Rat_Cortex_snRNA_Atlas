"""Uniform QC per sample and assembly of the reference on the shared gene set (doublets are removed by SOLO in the next step)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import glob,os,warnings,numpy as np,pandas as pd,anndata as ad,scanpy as sc,scipy.sparse as sp
warnings.filterwarnings('ignore'); sc.settings.verbosity=0
R=ROOT
T=pd.read_csv(f'{R}/ref/genes_113.tsv',sep='\t',keep_default_na=False).set_index('gene_id')
files=sorted(glob.glob(f'{R}/h5ad_mapped/*.h5ad'))
genes=None
for f in files:
    v=set(ad.read_h5ad(f,backed='r').var_names); genes=v if genes is None else genes&v
genes=sorted(genes)
mt=set(T.index[T.chrom=='MT'])
ANIMALS={'GSM10041487':3,'GSM8182337':2}   # pooled libraries
AGE={'GSE213978':'8-10 wk','GSE268359':'8 wk','GSE253358':'8 wk','GSE292745':'P45','GSE262970':'adult','GSE346845':'adult','GSE303115':'adult','GSE253672':'adult','GSE267559':'adult'}
CHEM={'GSE292745':'Parse Evercode WT','GSE262970':'Parse (DGE format)','GSE303115':'10x Multiome'}
parts=[];rep=[]
for f in files:
    a=ad.read_h5ad(f); sid=a.obs['sample'].iloc[0]; n0=a.n_obs
    X=sp.csr_matrix(a.X)
    a.obs['total_counts']=np.asarray(X.sum(1)).ravel()
    a.obs['n_genes']=np.asarray((X>0).sum(1)).ravel()
    mti=np.isin(a.var_names,list(mt)); a.obs['pct_mt']=100*np.asarray(X[:,mti].sum(1)).ravel()/np.maximum(a.obs.total_counts,1)
    k=(a.obs.total_counts>=500)&(a.obs.n_genes>=300)&(a.obs.pct_mt<5)
    hi=np.quantile(a.obs.total_counts[k],0.995) if k.sum() else np.inf
    k&=a.obs.total_counts<=hi
    a=a[k.values].copy(); n1=a.n_obs
    # Doublets are called with SOLO in the next step. Scrublet did not run when the deposited atlas was built
    # (doublet_score is empty for every nucleus), so it is not applied here; this reproduces the deposited atlas.
    a.obs['doublet_score']=np.nan; a.obs['doublet']=False
    nd=int(a.obs.doublet.sum()); a=a[~a.obs.doublet.values].copy()
    a=a[:,genes].copy()
    st=a.obs.study.iloc[0]
    a.obs['age']=AGE.get(st,'adult'); a.obs['chemistry']=CHEM.get(st,'10x 3prime')
    a.obs['n_animals_in_library']=ANIMALS.get(sid.split('_')[0] if sid.startswith('GSM') else sid,1)
    keep_cols=['study','sample','region','age','chemistry','n_animals_in_library','total_counts','n_genes','pct_mt','doublet_score']+[c for c in ['author_cell_type','author_cell_class'] if c in a.obs]
    a.obs=a.obs[keep_cols]; parts.append(a)
    rep.append(dict(study=st,sample=sid,barcodes=n0,pass_qc=n1,doublets=nd,final=a.n_obs,median_umi=float(a.obs.total_counts.median()),median_genes=float(a.obs.n_genes.median())))
    print(rep[-1],flush=True)
ref=ad.concat(parts,join='inner',merge='same'); ref.var['gene_name']=T.gene_name.reindex(ref.var_names).values
ref.layers['counts']=ref.X.copy()
ref.write_h5ad(f'{R}/reference/rat_cortex_adult_sn_counts.h5ad',compression='gzip')
pd.DataFrame(rep).to_csv(f'{R}/catalog/qc_report.tsv',sep='\t',index=False)
print('REFERENCE',ref.shape)
