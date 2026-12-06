import sys,re,json,os
def parse(path):
    ents=[];cur=None
    for line in open(path,errors='replace'):
        line=line.rstrip('\n')
        if line.startswith('^'):
            k,v=line[1:].split(' = ',1); cur={'type':k,'acc':v,'f':{}}; ents.append(cur)
        elif line.startswith('!') and cur is not None and ' = ' in line:
            k,v=line[1:].split(' = ',1); cur['f'].setdefault(k,[]).append(v)
    return ents
if __name__=='__main__':
    for p in sys.argv[1:]:
        e=parse(p)
        for x in e:
            f=x['f']
            if x['type']=='SERIES':
                print('=== ',x['acc'],f.get('Series_title',[''])[0][:120])
            if x['type']=='SAMPLE':
                ch='; '.join(f.get('Sample_characteristics_ch1',[]))
                sup=[s.split('/')[-1] for s in f.get('Sample_supplementary_file_1',[])+f.get('Sample_supplementary_file_2',[])+f.get('Sample_supplementary_file_3',[]) if s!='NONE']
                print(' ',x['acc'],'|',f.get('Sample_title',[''])[0][:60],'|',f.get('Sample_source_name_ch1',[''])[0][:30],'|',ch[:160],'|',f.get('Sample_library_source',[''])[0],'|',len(sup),'supp')
        ser=[x for x in e if x['type']=='SERIES']
        if ser:
            ss=[s.split('/')[-1] for s in ser[0]['f'].get('Series_supplementary_file',[])]
            print('   series supp:',ss)
