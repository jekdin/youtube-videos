import sys,json,numpy as np
from check_lib import load,hear
for n in sys.argv[1:]:
    M=json.load(open(f'eps/{n}/meta.json')); a=load(f'eps/{n}/mix.wav'); print('=====',n)
    for k,v in M.items():
        if isinstance(v,list) and len(v)==3 and isinstance(v[2],list):
            print(f'{k:5} {hear(a[max(0,int((v[0]-.06)*16000)):int((v[1]+.1)*16000)])!r}',flush=True)
