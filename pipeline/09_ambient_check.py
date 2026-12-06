import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import warnings,numpy as np,pandas as pd,anndata as ad
warnings.filterwarnings('ignore')
R=ROOT+'/reference'
c=ad.read_h5ad(f'{R}/rat_cortex_adult_sn_scvi.h5ad')
gn=pd.Series(c.var.gene_name.values,index=c.var_names)
X=c.layers['counts'].tocsr(); tot=np.asarray(X.sum(1)).ravel()
def frac(genes):
    idx=[c.var_names.get_loc(i) for i in gn.index[gn.isin(genes)]]
    return np.asarray(X[:,idx].sum(1)).ravel()/np.maximum(tot,1)
OLIGO=['Plp1','Mbp','Mobp','Mag','Mog','Cldn11','St18','Trf','Mal','Ermn']
NEUR=['Snap25','Syt1','Rbfox3','Slc17a7','Gad1','Gad2']
c.obs['oligo_frac']=frac(OLIGO); c.obs['neur_frac']=frac(NEUR)
cl=c.obs.groupby('leiden_1')[['oligo_frac','neur_frac']].median()
cl['n']=c.obs.leiden_1.value_counts()
cl['type']=np.where(cl.oligo_frac>0.02,'oligo-like',np.where(cl.neur_frac>0.004,'neuron','other'))
print(cl.sort_values('oligo_frac',ascending=False).round(4).to_string())
neu=c.obs.leiden_1.isin(cl.index[cl.type=='neuron'])
s=c.obs[neu].groupby(['study','sample']).oligo_frac.agg(['median','mean',lambda x:(x>0.01).mean()]).rename(columns={'<lambda_0>':'frac_nuclei_gt1pct'})
s['n_neurons']=c.obs[neu].groupby(['study','sample']).size()
print('\nOligo-gene share of counts in NEURONAL nuclei, per sample (%):')
s[['median','mean']]*=100; s['frac_nuclei_gt1pct']*=100
print(s.round(2).sort_values('median',ascending=False).to_string())
# share of each oligo gene in neuron ambient
idx=[(g,c.var_names.get_loc(i)) for g in OLIGO for i in gn.index[gn==g]]
amb=pd.Series({g:float(X[np.where(neu)[0]][:,j].sum()) for g,j in idx}); print('\nambient composition in neurons (%):'); print((100*amb/amb.sum()).round(1).sort_values(ascending=False).to_string())
c.obs[['oligo_frac','neur_frac']].to_csv(f'{R}/ambient_fracs.tsv.gz',sep='\t')
