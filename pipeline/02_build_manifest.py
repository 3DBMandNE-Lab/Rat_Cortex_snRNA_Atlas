import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import ROOT  # data root, see config.py
import sys,re,json,csv;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parse_soft import parse
# (GSE, tier, region, selection rule on sample title+characteristics, note)
SEL=[
 ('GSE253358','A','orbitofrontal cortex',r'treatment: saline',''),
 ('GSE268359','A','orbitofrontal cortex',r'treatment: saline',''),
 ('GSE253672','A','cortex',r'tissue: cortex.*treatment: Sham','sham-operated (no stimulation)'),
 ('GSE262970','A','auditory cortex',r'.','naive adult'),
 ('GSE213978','A','motor cortex',r'time point: sham','sham surgery (laminectomy, no SCI)'),
 ('GSE331164','A','S1 cortex (developing)',r'genotype: WT','WT littermates of Fmr1 KO'),
 ('GSE287210','A','embryonic cerebral cortex E14/E16/E18',r'.','untreated developmental'),
 ('GSE346845','A','prefrontal cortex',r'^control','pooled 3 rats; non-stressed control (\"sham\" group = CRS, excluded)'),
 ('GSE303115','A','cortex',r'Rattus','multiome; take RNA only'),
 ('GSE185538','A*','cortex+hippocampus P7',r'regular air.*\|.*transcriptomic','air-exposed dams; cortex & hippocampus pooled'),
 ('GSE250245','B','brain (hemisphere)',r'^Sham','sham MCAO surgery'),
 ('GSE262987','B','cerebral hemisphere',r'Negative control',''),
 ('GSE199558','B','right hemisphere',r'untreated',''),
 ('GSE281830','B','brain',r'treatment: none',''),
 ('GSE273044','B','brain (neonatal)',r'treatment: sham','sham HIE at 3h/2d/7d'),
 ('GSE345807','B','brain',r'treatment: Sham',''),
 ('GSE302024','B','brain (neonatal)',r'treatment: Control','IVH study controls'),
 ('GSE236114','B','whole brain',r'Saline',''),
 ('GSE137869','B','brain',r'Brain-[MF]-[YO]\b','ad-libitum Young & Old; CR excluded'),
 ('GSE152126','B','forebrain P0',r'WT rat',''),
 ('GSE56638','C','E18 cortex pyramidal neurons (Smart-seq, 8 cells)',r'Rn_CTX','possibly cultured neurons — verify'),
]
SERIES_LEVEL=[ # combined matrices; controls must be subset after download
 ('GSE267559','A','prefrontal cortex','wild type; treatment: control (4 rats)'),
 ('GSE272895','A','frontal cortex','CON (5 rats)'),
 ('GSE324451','A','cortex','sham (2 rats), RNA only'),
 ('GSE269902','A','E18 cortex','rat matrix contains E18 cortex + striatum'),
 ('GSE292745','A?','visual cortex','Parse pool of CTL_1,CTL_2 + LPS; needs barcode->sample split'),
 ('GSE280559','A?','P7 prefrontal cortex','Paired-Tag; control vs e-cig labels must come from h5ad'),
]
rows=[];urls=[]
for g,tier,reg,pat,note in SEL:
    e=parse(f'geo_soft/{g}.txt')
    for x in e:
        if x['type']!='SAMPLE': continue
        f=x['f']
        if 'Rattus' not in f.get('Sample_organism_ch1',[''])[0]: continue
        s=f['Sample_title'][0]+' | '+'; '.join(f.get('Sample_characteristics_ch1',[]))+' | '+f.get('Sample_library_source',[''])[0]+' | Rattus'
        if g=='GSE303115' and 'snATAC' in f['Sample_title'][0]: continue
        if not re.search(pat,s): continue
        sup=[u for k in sorted(f) if k.startswith('Sample_supplementary_file') for u in f[k] if u!='NONE']
        rows.append([tier,g,x['acc'],f['Sample_title'][0],reg,'; '.join(f.get('Sample_characteristics_ch1',[])),note,len(sup)])
        for u in sup: urls.append((tier,g,x['acc'],u.replace('ftp://','https://')))
for g,tier,reg,note in SERIES_LEVEL:
    e=parse(f'geo_soft/{g}.txt'); s=[x for x in e if x['type']=='SERIES'][0]['f']
    rows.append([tier,g,'SERIES',s['Series_title'][0][:80],reg,'',note,len(s.get('Series_supplementary_file',[]))])
    for u in s.get('Series_supplementary_file',[]):
        fn=u.split('/')[-1]
        if g=='GSE269902' and '_rat_' not in fn: continue
        if g=='GSE280559' and 'DNA' in fn: continue
        if g=='GSE324451' and 'ATAC' in fn: continue
        urls.append((tier,g,'SERIES',u.replace('ftp://','https://')))
w=csv.writer(open('control_samples.tsv','w'),delimiter='\t')
w.writerow(['tier','GSE','GSM','title','region','characteristics','note','n_files']);w.writerows(rows)
csv.writer(open('download_urls.tsv','w'),delimiter='\t').writerows(urls)
print(len(rows),'rows',len(urls),'urls')
for r in rows: print(r[0],r[1],r[2],r[3][:40],'|',r[6][:60],'|',r[7])
