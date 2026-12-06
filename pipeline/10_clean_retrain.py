"""Drop non-cortical / low-quality clusters, retrain scVI on the clean reference."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import warnings,numpy as np,pandas as pd,anndata as ad,scanpy as sc,scvi,torch
warnings.filterwarnings('ignore'); scvi.settings.seed=0
R=ROOT+'/reference'
c=ad.read_h5ad(f'{R}/rat_cortex_adult_sn_scvi.h5ad')
DROP={'14':'striatal MSN contamination','30':'hippocampal-like contamination','5':'low-quality nuclei (median 900 UMI)','22':'mixed Astro/Oligo'}
c.obs['removed_reason']=c.obs.leiden_1.astype(str).map(DROP)
c.obs[['study','sample','leiden_1','removed_reason']].to_csv(f'{R}/cluster_removal_log.tsv.gz',sep='\t')
print('removing',c.obs.removed_reason.notna().sum(),'nuclei',c.obs.removed_reason.value_counts().to_dict(),flush=True)
k=c[c.obs.removed_reason.isna().values].copy()
k.obs['leiden_v1']=k.obs.leiden_1.astype(str); k.obs['flag']=np.where(k.obs.leiden_v1=='7','unresolved_cluster7','')
for col in ['leiden_1','leiden_p1','removed_reason']: 
    if col in k.obs: del k.obs[col]
for kk in list(k.obsm.keys()): del k.obsm[kk]
k.uns={}; k.obsp={} if hasattr(k,'obsp') else None
amb=pd.read_csv(f'{R}/ambient_fracs.tsv.gz',sep='\t',index_col=0); k.obs['ambient_oligo_frac']=amb.oligo_frac.reindex(k.obs_names).values
k.X=k.layers['counts'].copy()
sc.pp.highly_variable_genes(k,n_top_genes=4000,flavor='seurat_v3',batch_key='sample',layer='counts')
h=k[:,k.var.highly_variable].copy()
scvi.model.SCVI.setup_anndata(h,layer='counts',batch_key='sample')
m=scvi.model.SCVI(h,n_latent=30,n_layers=2,gene_likelihood='nb')
m.train(max_epochs=60,accelerator='mps' if torch.backends.mps.is_available() else 'cpu',early_stopping=True,batch_size=1024,plan_kwargs={'lr':2e-3})
m.save(f'{R}/scvi_clean',overwrite=True,save_anndata=False)
k.obsm['X_scVI']=m.get_latent_representation(h)
sc.pp.neighbors(k,use_rep='X_scVI',n_neighbors=30); sc.tl.umap(k)
for r in [0.5,1.0,2.0]: sc.tl.leiden(k,resolution=r,key_added=f'leiden_r{r}',flavor='igraph',n_iterations=2)
k.write_h5ad(f'{R}/rat_cortex_adult_sn_clean.h5ad',compression='gzip')
print('CLEAN',k.shape,{r:k.obs[f'leiden_r{r}'].nunique() for r in [0.5,1.0,2.0]},flush=True)
print(k.obs.groupby('study').size().to_string())
