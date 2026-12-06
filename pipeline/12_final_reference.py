"""Final rat adult cortex snRNA reference: cluster-consensus labels + rat-only scANVI model."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import warnings,numpy as np,pandas as pd,anndata as ad,scanpy as sc,scvi,torch
warnings.filterwarnings('ignore'); scvi.settings.seed=0
R=ROOT+'/reference'
c=ad.read_h5ad(f'{R}/rat_cortex_adult_sn_clean_labeled_v2.h5ad')
cons=pd.read_csv(f'{R}/cluster_consensus_v2_leiden_r1.0.tsv',sep='\t',index_col=0); cons.index=cons.index.astype(str)
lab=c.obs['leiden_r1.0'].astype(str).map(cons.top)
OVR={'1':'OPC','12':'Vip/Sncg'}
for k,v in OVR.items(): lab[c.obs['leiden_r1.0'].astype(str)==k]=v
RENAME={'L5 PT CTX':'L5 ET','L2/3 IT CTX':'L2/3 IT','L4/5 IT CTX':'L4/5 IT','L5 IT CTX':'L5 IT','L6 IT CTX':'L6 IT','L6 CT CTX':'L6 CT','L5/6 NP CTX':'L5/6 NP','L6b CTX':'L6b','Car3':'L6 IT Car3','Micro-PVM':'Microglia/PVM'}
lab=lab.replace(RENAME)
CLASS={'L2/3 IT':'Glutamatergic','L4/5 IT':'Glutamatergic','L5 IT':'Glutamatergic','L6 IT':'Glutamatergic','L6 IT Car3':'Glutamatergic','L5 ET':'Glutamatergic','L5/6 NP':'Glutamatergic','L6 CT':'Glutamatergic','L6b':'Glutamatergic','L2/3 IT ENTl':'Glutamatergic',
 'Pvalb':'GABAergic','Sst':'GABAergic','Sst Chodl':'GABAergic','Vip/Sncg':'GABAergic','Lamp5':'GABAergic',
 'Astro':'Non-neuronal','Oligo':'Non-neuronal','OPC':'Non-neuronal','Microglia/PVM':'Non-neuronal','Endo':'Non-neuronal','SMC-Peri':'Non-neuronal','VLMC':'Non-neuronal'}
c.obs['subclass']=pd.Categorical(lab.values); c.obs['class']=c.obs.subclass.map(CLASS).astype(str)
assert c.obs['class'].ne('nan').all(), set(c.obs.subclass[c.obs['class']=='nan'])
print(c.obs.subclass.value_counts().to_string(),flush=True)
h=c[:,c.var.highly_variable].copy()
scvi.model.SCVI.setup_anndata(h,layer='counts',batch_key='sample',labels_key='subclass')
acc='mps' if torch.backends.mps.is_available() else 'cpu'
v=scvi.model.SCVI(h,n_latent=30,n_layers=2,gene_likelihood='nb',encode_covariates=True,dropout_rate=0.2,use_layer_norm='both',use_batch_norm='none')
v.train(max_epochs=60,accelerator=acc,early_stopping=True,batch_size=1024)
s=scvi.model.SCANVI.from_scvi_model(v,unlabeled_category='Unknown'); s.train(max_epochs=20,n_samples_per_label=200,accelerator=acc,batch_size=1024)
s.save(f'{R}/FINAL_scanvi_rat_cortex',overwrite=True,save_anndata=True)
c.obsm['X_scANVI']=s.get_latent_representation(h)
sc.pp.neighbors(c,use_rep='X_scANVI',n_neighbors=30); sc.tl.umap(c)
c.obs['scanvi_selfpred']=s.predict(h)
print('self-consistency',round((c.obs.scanvi_selfpred.astype(str)==c.obs.subclass.astype(str)).mean(),4),flush=True)
for k in ['X_joint','X_scVI']:
    if k in c.obsm: del c.obsm[k]
c.write_h5ad(f'{R}/FINAL_rat_cortex_adult_sn_reference.h5ad',compression='gzip')
print('FINAL',c.shape,flush=True)
