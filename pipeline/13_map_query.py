"""Map query snRNA-seq (rat cortex) onto the FINAL reference with scArches (scANVI surgery).
Usage: python map_query.py <query.h5ad (raw counts, any rat Ensembl build)> <out_prefix> <batch_col>"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import sys,re,warnings,numpy as np,pandas as pd,anndata as ad,scanpy as sc,scvi,torch,scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings('ignore'); scvi.settings.seed=0
R=ROOT; REF=f'{R}/reference/FINAL_scanvi_rat_cortex'
qpath,out,bcol=sys.argv[1:4]
q=ad.read_h5ad(qpath)
# ---- gene harmonization to mRatBN7.2 (Ens113) ids
T=pd.read_csv(f'{R}/ref/genes_113.tsv',sep='\t',keep_default_na=False); ids=set(T.gene_id)
cnt=T.gene_name[T.gene_name!=''].value_counts(); uniq={n:i for n,i in zip(T.gene_name,T.gene_id) if n and cnt[n]==1}
cw=pd.concat([pd.read_csv(f'{R}/ref/crosswalk_Ens{r}_to_Ens113.tsv',sep='\t',keep_default_na=False) for r in (104,116)])
cw=cw[cw['mRatBN7.2_id']!=''].drop_duplicates('source_id').set_index('source_id')['mRatBN7.2_id'].to_dict()
def m(x): return x if x in ids else (cw.get(x) or uniq.get(x))
tgt=pd.Series([m(x) for x in q.var_names],index=q.var_names)
keep=tgt.notna().values; print('query genes mapped',keep.sum(),'/',len(tgt),flush=True)
X=sp.csr_matrix(q.X)[:,keep]; t=tgt[keep].values; u,inv=np.unique(t,return_inverse=True)
M=sp.csr_matrix((np.ones(len(t)),(np.arange(len(t)),inv)),shape=(len(t),len(u)))
q=ad.AnnData((X@M).astype(np.float32),obs=q.obs.copy(),var=pd.DataFrame(index=u))
# ---- QC (same thresholds as reference)
T2=T.set_index('gene_id'); mt=np.isin(q.var_names,T2.index[T2.chrom=='MT'])
tot=np.asarray(q.X.sum(1)).ravel(); ng=np.asarray((q.X>0).sum(1)).ravel(); pmt=100*np.asarray(q.X[:,mt].sum(1)).ravel()/np.maximum(tot,1)
q.obs['total_counts']=tot; q.obs['n_genes']=ng; q.obs['pct_mt']=pmt
qc=(tot>=500)&(ng>=300)&(pmt<5)
q.obs['pass_qc']=qc
q.obs.groupby(bcol).pass_qc.agg(['size','sum']).rename(columns={'size':'n','sum':'pass'}).to_csv(f'{out}_qc_by_batch.tsv',sep='\t')
print('QC pass',int(qc.sum()),'/',len(qc),flush=True)
q=q[qc].copy(); q.layers['counts']=q.X.copy(); q.obs['sample']=q.obs[bcol].astype(str)
q.obs['subclass']='Unknown'
# ---- scArches surgery
ref=ad.read_h5ad(f'{REF}/adata.h5ad')
qq=q[:,[g for g in ref.var_names if g in q.var_names]].copy()
scvi.model.SCANVI.prepare_query_anndata(qq,REF)
mdl=scvi.model.SCANVI.load_query_data(qq,REF)
acc='mps' if torch.backends.mps.is_available() else 'cpu'
mdl.train(max_epochs=100,plan_kwargs={'weight_decay':0.0},accelerator=acc,batch_size=1024,check_val_every_n_epoch=10)
mdl.save(f'{out}_scanvi_query_model',overwrite=True)
q.obsm['X_scANVI']=mdl.get_latent_representation(qq)
p=mdl.predict(qq,soft=True); q.obs['pred_subclass']=p.idxmax(1).values; q.obs['pred_prob']=p.max(1).values
# ---- kNN agreement + distance-based novelty against reference latent
rl=ad.read_h5ad(f'{R}/reference/FINAL_rat_cortex_adult_sn_reference.h5ad',backed='r')
Zr=np.asarray(rl.obsm['X_scANVI']); rlab=rl.obs.subclass.astype(str).values
nn=NearestNeighbors(n_neighbors=30).fit(Zr)
dq,iq=nn.kneighbors(q.obsm['X_scANVI']); q.obs['knn_label']=pd.DataFrame(rlab[iq]).mode(1)[0].values
q.obs['knn_agree']=(rlab[iq]==q.obs.pred_subclass.values[:,None]).mean(1)
rng=np.random.default_rng(0); sidx=rng.choice(len(Zr),min(30000,len(Zr)),replace=False)
dr,_=nn.kneighbors(Zr[sidx],n_neighbors=31); dr=dr[:,1:].mean(1)
ref_d=pd.Series(dr).groupby(rlab[sidx]).quantile(0.95)
qd=dq.mean(1); thr=q.obs.pred_subclass.map(ref_d).fillna(ref_d.max()).values
q.obs['novelty']=qd/thr; q.obs['novel']=q.obs.novelty>1
# ---- de novo query clustering + injury markers
sc.pp.neighbors(q,use_rep='X_scANVI',n_neighbors=30); sc.tl.leiden(q,resolution=1.0,key_added='q_leiden',flavor='igraph',n_iterations=2); sc.tl.umap(q)
gn=T2.gene_name
MK=['Ptprc','Cd3e','Cd74','Ccr2','Lyz2','S100a8','S100a9','Spp1','Gpnmb','Lgals3','Cd68','Mki67','Top2a','Col1a1','Col3a1','Gfap','Vim','Serpina3n','Cd44','P2ry12','Tmem119','Pdgfra','Mbp','Snap25','Gad1','Slc17a7']
tot=np.asarray(q.layers['counts'].sum(1)).ravel(); mk={}
for g in MK:
    gid=[i for i in gn.index[gn==g] if i in q.var_names]
    if gid: mk[g]=np.asarray(q.layers['counts'][:,q.var_names.get_loc(gid[0])].todense()).ravel()/tot*1e4
mk=pd.DataFrame(mk,index=q.obs_names)
cl=q.obs.groupby('q_leiden').agg(n=('pred_subclass','size'),top_label=('pred_subclass',lambda x:x.value_counts().index[0]),
    top_frac=('pred_subclass',lambda x:round(x.value_counts(normalize=True).iloc[0],2)),median_novelty=('novelty','median'),frac_novel=('novel','mean'))
cl=cl.join(mk.groupby(q.obs.q_leiden).mean().round(1))
cl.to_csv(f'{out}_query_clusters.tsv',sep='\t')
q.write_h5ad(f'{out}_mapped.h5ad',compression='gzip')
pd.set_option('display.width',300); print(cl.round(2).to_string(),flush=True)
