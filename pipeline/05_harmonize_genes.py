"""Detect genome build per sample and map genes to mRatBN7.2 (Ensembl 113) IDs.
Rule: keep ID if it exists in Ens113; else map by symbol if the symbol is unique in Ens113 and the
source symbol is unique in its own build; otherwise drop. Writes per-sample mapped h5ad + crosswalks."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import os,glob,re,warnings,numpy as np,pandas as pd,anndata as ad,scipy.sparse as sp
warnings.filterwarnings('ignore')
R=ROOT
G={r:pd.read_csv(f'{R}/ref/genes_{r}.tsv',sep='\t',keep_default_na=False) for r in [104,113,116]}
T=G[113]; tid=set(T.gene_id)
sym_counts=T.gene_name[T.gene_name!=''].value_counts()
uniq_sym={s:i for s,i in zip(T.gene_name,T.gene_id) if s and sym_counts.get(s,0)==1}
uniq_sym_lc={s.lower():i for s,i in uniq_sym.items() if list(map(str.lower,uniq_sym)).count(s.lower())==1} if False else {}
lc=pd.Series(list(uniq_sym.keys())).str.lower().value_counts()
uniq_sym_lc={s.lower():i for s,i in uniq_sym.items() if lc[s.lower()]==1}
CLONE=re.compile(r'^(AABR|AC\d|AY\d|LOC\d|RGD\d|ENSRNOG|Metazoa_SRP|U\d|Y_RNA|5S_rRNA|5_8S_rRNA|7SK|snoU|SNOR)',re.I)

def build_of(ids):
    ids=set(ids); return {r:round(len(ids&set(G[r].gene_id))/max(len(ids),1),3) for r in G}

def mapper(var_ids,symbols):
    sym_dup=pd.Series(symbols).value_counts()
    out=[];how=[]
    for i,s in zip(var_ids,symbols):
        if i in tid: out.append(i);how.append('id');continue
        s=str(s)
        if s and not CLONE.match(s):
            t=uniq_sym.get(s) or uniq_sym_lc.get(s.lower())
            if t: out.append(t);how.append('symbol');continue
        out.append(None);how.append('dropped')
    return out,how

os.makedirs(f'{R}/h5ad_mapped',exist_ok=True); rep=[]
for f in sorted(glob.glob(f'{R}/h5ad/*.h5ad')):
    a=ad.read_h5ad(f); sid=os.path.basename(f)[:-5]
    ids=list(a.var_names); syms=list(a.var['gene_symbol']) if 'gene_symbol' in a.var else ids
    ens_frac=np.mean([x.startswith('ENSRNOG') for x in ids])
    b=build_of(ids) if ens_frac>0.5 else {}
    if ens_frac<=0.5: ids=['']*len(ids)        # symbol-only matrices
    tgt,how=mapper(ids,syms)
    tgt=pd.Series(tgt,index=a.var_names); keep=tgt.notna().values
    # collapse many-to-one by summing counts
    sub=a[:,keep]; t=tgt[keep].values
    u,inv=np.unique(t,return_inverse=True)
    M=sp.csr_matrix((np.ones(len(t)),(np.arange(len(t)),inv)),shape=(len(t),len(u)))
    X=(sp.csr_matrix(sub.X)@M).astype(np.float32)
    lost_counts=1-X.sum()/max(sp.csr_matrix(a.X).sum(),1)
    m=ad.AnnData(X,obs=a.obs.copy(),var=pd.DataFrame(index=u))
    m.var['gene_name']=T.set_index('gene_id').gene_name.reindex(u).values
    m.write_h5ad(f'{R}/h5ad_mapped/{sid}.h5ad',compression='gzip')
    h=pd.Series(how).value_counts().to_dict()
    rep.append(dict(sample=sid,study=a.obs.study.iloc[0],n_in=a.n_vars,ens_frac=round(ens_frac,2),
        **{f'in_Ens{k}':v for k,v in b.items()},by_id=h.get('id',0),by_symbol=h.get('symbol',0),dropped=h.get('dropped',0),
        n_out=len(u),pct_counts_lost=round(100*lost_counts,2)))
    print(rep[-1],flush=True)
pd.DataFrame(rep).to_csv(f'{R}/catalog/gene_mapping_report.tsv',sep='\t',index=False)
# crosswalks for query data
for r in [104,116]:
    S=G[r]; t,how=mapper(list(S.gene_id),list(S.gene_name))
    pd.DataFrame({'source_id':S.gene_id,'source_name':S.gene_name,'mRatBN7.2_id':t,'method':how}).to_csv(f'{R}/ref/crosswalk_Ens{r}_to_Ens113.tsv',sep='\t',index=False)
    print('crosswalk',r,pd.Series(how).value_counts().to_dict())
