import json,sys,base64,subprocess,numpy as np,soundfile as sf,os
from playwright.sync_api import sync_playwright
n=sys.argv[1]; d=f'eps/{n}'
M=json.load(open(d+'/meta.json')); a,sr=sf.read(d+'/mix.wav')
e=np.nan_to_num(np.array([float(np.sqrt((a[int(i/30*sr):int((i+1)/30*sr)]**2).mean())) for i in range(int(M['total']*30))])); e=(e/np.percentile(e,95)).tolist()
with sync_playwright() as p:
    b=p.chromium.launch(args=['--allow-file-access-from-files']); pg=b.new_page(); errs=[]
    pg.on('pageerror',lambda x:errs.append(str(x))); pg.goto('file://'+os.path.abspath('film2.html')); pg.evaluate('([m,e])=>init(m,e)',[M,e])
    shot=lambda t:base64.b64decode(pg.evaluate('t=>frame(t)',t).split(',')[1])
    if len(sys.argv)>2:   # contact sheet frames
        keys=['name','s1','s2','s3','s4','s5','s6','s7','s8','g','s9','s10','s11','end']
        ts=[1.0]+[ (M[k][0]+M[k][1])/2 for k in keys if k in M]+[M['scare']+.3]
        ts.sort()
        for i,t in enumerate(ts): open(f'{d}/k{i:02d}.jpg','wb').write(shot(t))
        print(n,len(ts),'errors:',errs[:3])
    else:
        title=f'{d}/out.mp4'
        ff=subprocess.Popen(f'ffmpeg -v error -y -f image2pipe -framerate 30 -c:v mjpeg -i - -i {d}/mix.wav -filter_complex "[0:v]setpts=PTS/1.12,fps=30[v];[1:a]atempo=1.12,loudnorm=I=-14:TP=-1.5:LRA=11[a]" -map "[v]" -map "[a]" -c:v libx264 -preset veryfast -crf 21 -pix_fmt yuv420p -c:a aac -b:a 160k -ar 48000 -movflags +faststart {d}/tmp.mp4',shell=True,stdin=subprocess.PIPE)
        for i in range(int(M['total']*30)): ff.stdin.write(shot(i/30))
        ff.stdin.close(); assert ff.wait()==0 and not errs, errs[:3]; os.rename(f'{d}/tmp.mp4',title); print('done',n,flush=True)
