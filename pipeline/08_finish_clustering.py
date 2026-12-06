import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import warnings,numpy as np,pandas as pd,anndata as ad,scanpy as sc,scvi
warnings.filterwarnings('ignore')
R=ROOT+'/reference'
a=ad.read_h5ad(f'{R}/rat_cortex_adult_sn_counts_solo.h5ad')
# --- doublet check on all nuclei (pass1 latent)
sc.pp.highly_variable_genes(a,n_top_genes=4000,flavor='seurat_v3',batch_key='sample',layer='counts')
h=a[:,a.var.highly_variable].copy()
m1=scvi.model.SCVI.load(f'{R}/scvi_pass1',adata=h)
a.obsm['X_pass1']=m1.get_latent_representation(h)
sc.pp.neighbors(a,use_rep='X_pass1',n_neighbors=30,key_added='p1'); sc.tl.leiden(a,resolution=1.0,key_added='leiden_p1',flavor='igraph',n_iterations=2,neighbors_key='p1')
g=a.obs.groupby('leiden_p1').agg(n=('solo_doublet','size'),dbl_frac=('solo_doublet','mean'),med_umi=('total_counts','median'),med_score=('solo_doublet_score','median'))
# marker summary per cluster
gn=pd.Series(a.var.gene_name.values,index=a.var_names)
M=['Slc17a7','Gad1','Gad2','Cux2','Rorb','Fezf2','Bcl11b','Tle4','Syt6','Pvalb','Sst','Vip','Lamp5','Aqp4','Mbp','Plp1','Pdgfra','Cx3cr1','Flt1','Vtn','Dcn']
Mi=[gn.index[gn==x][0] for x in M if (gn==x).any()]
import scipy.sparse as sp
X=a.layers['counts']; tot=np.asarray(X.sum(1)).ravel()
for gid,name in zip(Mi,[gn[i] for i in Mi]):
    v=np.asarray(X[:,a.var_names.get_loc(gid)].todense()).ravel()/tot*1e4
    g[name]=pd.Series(v,index=a.obs_names).groupby(a.obs.leiden_p1).mean().round(1)
g['top_markers']=g[[gn[i] for i in Mi]].apply(lambda r:','.join(r.sort_values(ascending=False).index[:3]),axis=1)
g[['n','dbl_frac','med_umi','med_score','top_markers']].round(3).sort_values('dbl_frac',ascending=False).to_csv(f'{R}/doublet_by_cluster.tsv',sep='\t')
print(g[['n','dbl_frac','med_umi','top_markers']].round(3).sort_values('dbl_frac',ascending=False).to_string(),flush=True)
a.obs[['leiden_p1']].to_csv(f'{R}/leiden_pass1.tsv.gz',sep='\t')
# --- final clustering on doublet-free nuclei
c=a[~a.obs.solo_doublet.values].copy(); hc=c[:,a.var.highly_variable].copy()
m2=scvi.model.SCVI.load(f'{R}/scvi_final',adata=hc)
c.obsm['X_scVI']=m2.get_latent_representation(hc)
sc.pp.neighbors(c,use_rep='X_scVI',n_neighbors=30); sc.tl.umap(c); sc.tl.leiden(c,resolution=1.0,key_added='leiden_1',flavor='igraph',n_iterations=2)
c.write_h5ad(f'{R}/rat_cortex_adult_sn_scvi.h5ad',compression='gzip')
print('FINAL',c.shape,'clusters',c.obs.leiden_1.nunique(),flush=True)
