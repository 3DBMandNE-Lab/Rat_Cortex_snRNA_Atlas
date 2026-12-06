import json,sys,urllib.request,urllib.parse,csv,io,time
terms=sys.argv[1:-1]; out=sys.argv[-1]
ids=set()
for t in terms:
    q=urllib.parse.urlencode({'db':'sra','term':t,'retmax':10000,'retmode':'json'})
    ids|=set(json.load(urllib.request.urlopen('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?'+q))['esearchresult']['idlist'])
ids=sorted(ids); rows=[]; hdr=None
for i in range(0,len(ids),300):
    data=urllib.parse.urlencode({'db':'sra','id':','.join(ids[i:i+300]),'rettype':'runinfo','retmode':'text'}).encode()
    txt=urllib.request.urlopen('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi',data).read().decode()
    r=list(csv.reader(io.StringIO(txt)))
    for row in r:
        if not row: continue
        if row[0]=='Run': hdr=row; continue
        rows.append(row)
    time.sleep(0.4)
w=csv.writer(open(out,'w')); w.writerow(hdr); w.writerows(rows); print(len(ids),len(rows))
