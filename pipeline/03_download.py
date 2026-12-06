import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import csv,os,urllib.request,concurrent.futures as cf,sys
root=ROOT+'/data'
rows=list(csv.reader(open(ROOT+'/catalog/download_urls.tsv'),delimiter='\t'))
def dl(r):
    tier,g,gsm,u=r; d=os.path.join(root,g,gsm); os.makedirs(d,exist_ok=True)
    out=os.path.join(d,u.split('/')[-1])
    for k in range(5):
        try:
            if os.path.exists(out): return 'skip',out
            urllib.request.urlretrieve(u,out+'.part'); os.rename(out+'.part',out); return 'ok',out
        except Exception as e: err=str(e)
    return 'FAIL '+err,u
with cf.ThreadPoolExecutor(4) as ex:
    for s,o in ex.map(dl,rows): print(s,o,flush=True)
