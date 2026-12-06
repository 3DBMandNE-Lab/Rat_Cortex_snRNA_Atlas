"""Convert downloaded control samples to per-sample raw-count AnnData files."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import os,glob,gzip,io,tarfile,warnings,sys
import numpy as np,pandas as pd,scipy.sparse as sp,scanpy as sc,anndata as ad,scipy.io as sio
warnings.filterwarnings('ignore')
D=ROOT+'/data'; O=ROOT+'/h5ad'
ADULT_SN={'GSE267559','GSE213978','GSE268359','GSE253358','GSE253672','GSE292745','GSE303115','GSE262970','GSE346845'}
man=pd.read_csv(ROOT+'/catalog/control_samples.tsv',sep='\t')

def read_mtx_trio(mtx,bc,feat):
    X=sio.mmread(mtx).tocsr()
    b=pd.read_csv(bc,sep='\t',header=None)[0].astype(str).values
    f=pd.read_csv(feat,sep='\t',header=None)
    if X.shape[0]==len(f) and X.shape[1]==len(b): X=X.T.tocsr()
    var=pd.DataFrame(index=f[0].astype(str).values)
    var['gene_symbol']=f[1].astype(str).values if f.shape[1]>1 else f[0].astype(str).values
    if f.shape[1]>2: var['feature_type']=f[2].astype(str).values
    a=ad.AnnData(X.astype(np.float32),obs=pd.DataFrame(index=b),var=var); return a

def find(d,pat):
    r=sorted(glob.glob(os.path.join(d,'**',pat),recursive=True)); return r[0] if r else None

def generic(gse,gsm):
    d=os.path.join(D,gse,gsm)
    h5=find(d,'*.h5')
    if h5:
        a=sc.read_10x_h5(h5,gex_only=True); a.var['gene_symbol']=a.var_names; a.var_names=a.var['gene_ids'].astype(str).values; return a
    mtx=find(d,'*matrix.mtx*'); bc=find(d,'*barcodes.tsv*'); feat=find(d,'*features.tsv*') or find(d,'*genes.tsv*')
    if feat is None and gse=='GSE273044': feat=os.path.join(D,gse,'GSE273044_genes.tsv.gz')
    return read_mtx_trio(mtx,bc,feat)

rows=pd.read_csv(ROOT+'/catalog/h5ad_audit.tsv',sep='\t').to_dict('records') if os.path.exists(ROOT+'/catalog/h5ad_audit.tsv') else []
def finish(gse,sid,r,a):
    a.var_names_make_unique()
    if 'feature_type' in a.var: a=a[:,a.var['feature_type'].str.contains('Gene',na=True)].copy()
    X=a.X; data=X.data if sp.issparse(X) else np.asarray(X).ravel()
    is_int=bool(np.all(np.mod(data[:200000],1)==0)) if data.size else True
    tot=np.asarray(a.X.sum(1)).ravel()
    sym=a.var['gene_symbol'].astype(str).str.lower() if 'gene_symbol' in a.var else pd.Series(a.var_names.str.lower(),index=a.var_names)
    mt=np.asarray(a[:,sym.str.startswith('mt-').values].X.sum(1)).ravel()/np.maximum(tot,1)
    ml=np.asarray(a[:,(sym=='malat1').values].X.sum(1)).ravel()/np.maximum(tot,1)
    cells=tot>=500
    ens=np.mean(pd.Index(a.var_names).str.startswith('ENSRNOG'))
    a.obs_names=[f'{sid}:{x}' for x in a.obs_names]
    for k,v in dict(study=gse,sample=sid,tier=r.tier,region=r.region,note=str(r.note),characteristics=str(r.characteristics)).items(): a.obs[k]=v
    a.write_h5ad(os.path.join(O,f'{sid}.h5ad'),compression='gzip')
    rows.append(dict(study=gse,sample=sid,tier=r.tier,region=r.region,n_barcodes=a.n_obs,n_genes=a.n_vars,frac_ensembl=round(ens,2),
                     integer=is_int,median_counts=float(np.median(tot)),n_ge500=int((tot>=500).sum()),pct_mt_median=round(float(np.median(mt[cells])*100),2) if cells.any() else None,pct_malat1_median=round(float(np.median(ml[cells])*100),2) if cells.any() else None,author_labels='author_cell_type' in a.obs))
    print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(ROOT+'/catalog/h5ad_audit.tsv',sep='\t',index=False)

out=[]
for _,r in man.iterrows():
    gse,gsm=r.GSE,r.GSM
    if gse not in ADULT_SN: continue
    if gsm!='SERIES' and os.path.exists(os.path.join(O,f'{gsm}.h5ad')): continue
    try:
        if gsm=='SERIES' and gse=='GSE267559':
            m=pd.read_excel(os.path.join(D,gse,'SERIES/GSE267559_Srd5a2_metadata.xlsx'))
            f=os.path.join(D,gse,'SERIES/GSE267559_Srd5a2_counts_matrix.csv.gz')
            with gzip.open(f,'rt') as fh:
                hdr=fh.readline().rstrip('\n').split(',')
                hdr=[h.strip('"') for h in hdr]
                if hdr[0]=='' : hdr=hdr[1:]
                assert len(hdr)==len(m),(len(hdr),len(m))
                # metadata orig.ident must agree with barcode prefixes
                assert all(h.split('_')[0]==o for h,o in zip(hdr,m['orig.ident'].astype(str))), 'order mismatch'
                m.index=hdr
                keep_pos=np.where((m['group']=='control').values)[0]; keep=m.index[keep_pos]
                cols=keep_pos+1   # +1 for gene name field in data rows
                genes=[];rows_=[]
                for n,line in enumerate(fh):
                    p=line.rstrip('\n').split(',')
                    assert len(p)==len(hdr)+1
                    genes.append(p[0].strip('"'))
                    v=np.asarray(p,dtype=object)[cols].astype(np.float32)
                    rows_.append(sp.csr_matrix(v))
                    if n%5000==0: print('  gene',n,flush=True)
            X=sp.vstack(rows_).T.tocsr()
            a=ad.AnnData(X,obs=m.loc[keep].copy(),var=pd.DataFrame(index=pd.Index(genes).astype(str)))
            a.var['gene_symbol']=a.var_names
            a.obs['author_cell_type']=a.obs['Cell_type'].astype(str); a.obs['author_cell_class']=a.obs['cell_id'].astype(str)
            for s,aa in a.obs.groupby('orig.ident'):
                b=a[aa.index].copy(); b.obs=b.obs[['author_cell_type','author_cell_class']].copy(); finish(gse,f'{gse}_{s}',r,b)
            continue
        if gsm=='SERIES' and gse=='GSE292745':
            u=os.path.join(D,gse,'SERIES/untar')
            m=pd.read_csv(glob.glob(u+'/*cell_metadata*')[0]); g=pd.read_csv(glob.glob(u+'/*all_genes*')[0])
            X=sio.mmread(glob.glob(u+'/*count_matrix*')[0]).tocsr()
            if X.shape[0]!=len(m): X=X.T.tocsr()
            a=ad.AnnData(X.astype(np.float32),obs=m.set_index('bc_wells'),var=pd.DataFrame({'gene_symbol':g['gene_name'].values},index=g['gene_id'].astype(str).values))
            for s in ['CTL_1','CTL_2']:
                b=a[a.obs['sample']==s].copy(); b.obs=pd.DataFrame(index=b.obs_names); finish(gse,f'{gse}_{s}',r,b)
            continue
        if gse=='GSE262970':
            d=os.path.join(D,gse,gsm); g=pd.read_csv(find(d,'*all_genes*')); m=pd.read_csv(find(d,'*cell_metadata*'))
            X=sio.mmread(find(d,'*DGE.mtx*')).tocsr()
            if X.shape[0]!=len(m): X=X.T.tocsr()
            a=ad.AnnData(X.astype(np.float32),obs=pd.DataFrame(index=m.iloc[:,0].astype(str).values),var=pd.DataFrame({'gene_symbol':g['gene_name'].values},index=g['gene_id'].astype(str).values))
        elif gse=='GSE56638':
            d=os.path.join(D,gse,gsm); f=find(d,'*.cnts.txt*'); c=pd.read_csv(f,sep='\t',header=None,index_col=0)
            c=c[~c.index.str.startswith('__')]
            a=ad.AnnData(sp.csr_matrix(c.values.T.astype(np.float32)),obs=pd.DataFrame(index=[gsm]),var=pd.DataFrame(index=c.index.astype(str)))
            a.var['gene_symbol']=a.var_names
        else:
            a=generic(gse,gsm)
        finish(gse,gsm,r,a)
    except Exception as e:
        print('FAIL',gse,gsm,repr(e)[:200],flush=True)

