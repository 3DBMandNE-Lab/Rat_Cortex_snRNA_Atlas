import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import warnings,numpy as np,pandas as pd,anndata as ad,scanpy as sc,scvi,torch
warnings.filterwarnings('ignore'); scvi.settings.seed=0
R=ROOT+'/reference'
a=ad.read_h5ad(f'{R}/rat_cortex_adult_sn_counts.h5ad'); a.X=a.layers['counts'].copy()
sc.pp.highly_variable_genes(a,n_top_genes=4000,flavor='seurat_v3',batch_key='sample',layer='counts',subset=False)
h=a[:,a.var.highly_variable].copy()
def fit(h,tag):
    scvi.model.SCVI.setup_anndata(h,layer='counts',batch_key='sample')
    m=scvi.model.SCVI(h,n_latent=30,n_layers=2,gene_likelihood='nb')
    m.train(max_epochs=int(min(400,max(50,20000*400/h.n_obs))),accelerator='mps' if torch.backends.mps.is_available() else 'cpu',early_stopping=True,batch_size=1024,plan_kwargs={'lr':2e-3})
    m.save(f'{R}/scvi_{tag}',overwrite=True); return m
m=fit(h,'pass1')
print('pass1 done',flush=True)
# SOLO per sample
dbl=pd.Series(False,index=h.obs_names); score=pd.Series(np.nan,index=h.obs_names)
for s in h.obs['sample'].unique():
    solo=scvi.external.SOLO.from_scvi_model(m,restrict_to_batch=s)
    solo.train(max_epochs=200,accelerator='cpu',early_stopping=True)
    p=solo.predict(soft=True); lab=solo.predict(soft=False)
    idx=h.obs_names[h.obs['sample']==s]
    p.index=idx if len(p)==len(idx) else p.index
    lab=pd.Series(np.asarray(lab),index=p.index)
    dbl.loc[p.index]=(lab=='doublet').values; score.loc[p.index]=p['doublet'].values
    print('SOLO',s,'doublets',int((lab=='doublet').sum()),'of',len(idx),flush=True)
a.obs['solo_doublet_score']=score.reindex(a.obs_names).values; a.obs['solo_doublet']=dbl.reindex(a.obs_names).values
a.write_h5ad(f'{R}/rat_cortex_adult_sn_counts_solo.h5ad',compression='gzip')
c=a[~a.obs.solo_doublet.values].copy(); hc=c[:,a.var.highly_variable].copy()
m2=fit(hc,'final')
c.obsm['X_scVI']=m2.get_latent_representation(hc)
sc.pp.neighbors(c,use_rep='X_scVI',n_neighbors=30); sc.tl.umap(c); sc.tl.leiden(c,resolution=1.0,key_added='leiden_1',flavor='igraph',n_iterations=2)
c.write_h5ad(f'{R}/rat_cortex_adult_sn_scvi.h5ad',compression='gzip')
print('FINAL',c.shape,'clusters',c.obs.leiden_1.nunique(),flush=True)
