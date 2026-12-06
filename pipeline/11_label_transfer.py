"""Cross-species label transfer v2: Allen mouse CTX+HPF 10x taxonomy (Yao 2021) -> clean rat reference.
Confidence = agreement among the 30 nearest mouse cells in the joint scANVI latent space."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import sys,warnings,numpy as np,pandas as pd,anndata as ad,scanpy as sc,scvi,torch,scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings('ignore'); scvi.settings.seed=0
R=ROOT
SUB_COL,CLASS_COL,DONOR_COL=sys.argv[1],sys.argv[2],sys.argv[3]
CAP=8000
rat=ad.read_h5ad(f'{R}/reference/rat_cortex_adult_sn_clean.h5ad')
orth=pd.read_csv(f'{R}/ref/rat_mouse_1to1.tsv',sep='\t'); r2m=dict(zip(orth.rat_symbol,orth.mouse_symbol))
mo=ad.read_h5ad(f'{R}/ref/mouse_CTXHPF/Yao2021_CTX_HPF_10x.h5ad',backed='r')
ob=mo.obs[[SUB_COL,CLASS_COL,DONOR_COL]].astype(str)
rng=np.random.default_rng(0)
idx=np.concatenate([rng.choice(np.where(ob[SUB_COL].values==s)[0],min(CAP,(ob[SUB_COL]==s).sum()),replace=False) for s in ob[SUB_COL].unique()])
idx=np.sort(idx); print('mouse cells sampled',len(idx),'subclasses',ob[SUB_COL].nunique(),flush=True)
mm=mo[idx].to_memory(); mm=ad.AnnData(mm.raw.X if mm.raw is not None else mm.X,obs=mm.obs,var=(mm.raw.var if mm.raw is not None else mm.var))
mm.var_names=mm.var['feature_name'].astype(str).values; mm.var_names_make_unique()
rv=pd.DataFrame({'rat_id':rat.var_names,'rat_sym':rat.var.gene_name.values}); rv['mouse_sym']=rv.rat_sym.map(r2m)
rv=rv[rv.mouse_sym.notna()&rv.mouse_sym.isin(set(mm.var_names))].drop_duplicates('mouse_sym')
print('shared 1:1 ortholog genes',len(rv),flush=True)
r=ad.AnnData(sp.csr_matrix(rat.layers['counts'][:,rat.var_names.get_indexer(rv.rat_id)]),obs=pd.DataFrame({'sample':rat.obs['sample'].astype(str).values,'species':'rat','label':'Unknown'},index=rat.obs_names))
m=ad.AnnData(sp.csr_matrix(mm[:,rv.mouse_sym.values].X),obs=pd.DataFrame({'sample':'mouse_'+mm.obs[DONOR_COL].astype(str).values,'species':'mouse','label':mm.obs[SUB_COL].astype(str).values,'mclass':mm.obs[CLASS_COL].astype(str).values},index='m_'+mm.obs_names.astype(str)))
r.var_names=m.var_names=rv.mouse_sym.values
j=ad.concat([m,r]); j.layers['counts']=j.X.copy()
sc.pp.highly_variable_genes(j,n_top_genes=4000,flavor='seurat_v3',batch_key='species',layer='counts',subset=True)
scvi.model.SCVI.setup_anndata(j,layer='counts',batch_key='sample',categorical_covariate_keys=['species'],labels_key='label')
acc='mps' if torch.backends.mps.is_available() else 'cpu'
v=scvi.model.SCVI(j,n_latent=30,n_layers=2,gene_likelihood='nb'); v.train(max_epochs=60,accelerator=acc,early_stopping=True,batch_size=1024)
s=scvi.model.SCANVI.from_scvi_model(v,unlabeled_category='Unknown'); s.train(max_epochs=20,n_samples_per_label=200,accelerator=acc,batch_size=1024)
s.save(f'{R}/reference/scanvi_transfer_v2',overwrite=True,save_anndata=False)
Z=s.get_latent_representation(); j.obs['pred']=s.predict()
ism=(j.obs.species=='mouse').values; isr=~ism
nn=NearestNeighbors(n_neighbors=30).fit(Z[ism]); _,ii=nn.kneighbors(Z[isr])
ml=j.obs.label.values[ism][ii]; pr=j.obs.pred.values[isr]
conf=(ml==pr[:,None]).mean(1); knn_vote=pd.DataFrame(ml).mode(axis=1)[0].values
cls_map=m.obs.groupby('label').mclass.agg(lambda x:x.value_counts().index[0])
rat.obs['subclass_pred']=pr; rat.obs['subclass_knn_conf']=conf; rat.obs['subclass_knn_vote']=knn_vote
rat.obs['class_pred']=pd.Series(pr).map(cls_map).values
rat.obsm['X_joint']=Z[isr]
for res in ['leiden_r1.0','leiden_r2.0']:
    ct=pd.crosstab(rat.obs[res],rat.obs.subclass_pred); f=ct.div(ct.sum(1),axis=0)
    cons=pd.DataFrame({'top':f.idxmax(1),'top_frac':f.max(1).round(2),'second':f.apply(lambda x:x.sort_values().index[-2],axis=1),
        'second_frac':f.apply(lambda x:x.sort_values().iloc[-2],axis=1).round(2),'n':ct.sum(1),
        'median_knn_conf':rat.obs.groupby(res).subclass_knn_conf.median().round(2)})
    cons.to_csv(f'{R}/reference/cluster_consensus_v2_{res}.tsv',sep='\t')
rat.write_h5ad(f'{R}/reference/rat_cortex_adult_sn_clean_labeled_v2.h5ad',compression='gzip')
print(pd.read_csv(f'{R}/reference/cluster_consensus_v2_leiden_r1.0.tsv',sep='\t',index_col=0).sort_values('top').to_string(),flush=True)
au=pd.read_csv(f'{R}/reference/GSE267559_author_labels.tsv',sep='\t',index_col=0)
jj=rat.obs.join(au,how='inner'); t=pd.crosstab(jj.author_cell_type,jj.subclass_pred); t=t.loc[:,t.sum()>30]
print((t.div(t.sum(1),axis=0)*100).round(0).astype(int).to_string(),flush=True)
