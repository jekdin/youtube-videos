import sys,os
from eps import EPS
from kokoro_onnx import Kokoro
import numpy as np, pyworld as pw, soundfile as sf, json
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly
SR=24000
k=Kokoro('kokoro-v1.0.onnx','voices-v1.0.bin')
voice=k.get_voice_style('am_michael')*0.55+k.get_voice_style('am_onyx')*0.45
def tts(t,speed=1.0):
    a,sr=k.create(t,voice=voice,speed=speed,lang='en-us',is_phonemes='ˈ' in t); a=a.astype(np.float64)
    nz=np.where(np.abs(a)>.012)[0]; return a[max(0,nz[0]-200):nz[-1]+900]
def world(a):
    f0,t=pw.harvest(a,SR,f0_floor=60,f0_ceil=350)
    return f0,pw.cheaptrick(a,f0,t,SR),pw.d4c(a,f0,t,SR)
def stretch(m,n):
    i=np.linspace(0,len(m)-1,n); lo=np.floor(i).astype(int); hi=np.minimum(lo+1,len(m)-1); w=i-lo
    return m[lo]*(1-w)[:,None]+m[hi]*w[:,None] if m.ndim==2 else m[lo]*(1-w)+m[hi]*w
def whisper(a,slow=1.0):
    f0,sp,ap=world(a); n=int(len(f0)*slow)
    sp=stretch(sp,n)
    y=pw.synthesize(np.zeros(n),np.ascontiguousarray(sp),np.ones_like(sp),SR)
    y=sosfilt(butter(2,250,'hp',fs=SR,output='sos'),y)
    return y/np.abs(y).max()*.75
def norm(a,db=-17):
    g=10**(db/20)/np.sqrt((a[np.abs(a)>.01]**2).mean()); a=a*g
    return np.tanh(a*1.1)/1.1
rng=np.random.default_rng(4)
def reverb(a,sec=1.3,wet=.3):
    n=int(SR*sec); ir=rng.standard_normal(n)*np.exp(-np.arange(n)/SR*5.5/sec)
    ir=sosfilt(butter(2,3500,'lp',fs=SR,output='sos'),ir); ir/=np.sqrt((ir**2).sum())
    w=fftconvolve(a,ir)*wet; out=np.zeros(len(w)); out[:len(a)]+=a; return out+w

# soften word and phrase endings
def soften(a):
    hop=int(.01*SR); env=np.array([np.sqrt((a[i:i+2*hop]**2).mean()) for i in range(0,len(a),hop)])
    env=np.convolve(env,np.ones(3)/3,'same'); pk=np.percentile(env,95); w=np.zeros(len(env))
    for i in range(3,len(env)-3):
        if env[i]==env[i-3:i+4].min() and env[i]<.38*pk and env[max(0,i-12):i].max()>2*env[i]:
            for j in range(max(0,i-11),min(len(env),i+3)):
                r=(j-(i-11))/11 if j<=i else 1-(j-i)/3
                w[j]=max(w[j],max(0,r))
    W=np.interp(np.arange(len(a)),np.arange(len(env))*hop,w); W=0.5-0.5*np.cos(np.pi*W)
    dark=sosfilt(butter(1,2800,'lp',fs=SR,output='sos'),a)
    y=(a*(1-.35*W)+dark*.35*W)*(1-.1*W)
    n=int(.03*SR); y[-n:]*=np.cos(np.linspace(0,np.pi/2,n))
    y[:200]*=np.linspace(0,1,200)
    return y

# full word, never trimmed or faded early
def tts(t,speed=1.0):
    a,sr=k.create(t,voice=voice,speed=speed,lang='en-us',is_phonemes='ˈ' in t); a=a.astype(np.float64)
    nz=np.where(np.abs(a)>.004)[0]; a=a[max(0,nz[0]-300):nz[-1]+int(.16*SR)]
    return np.concatenate([a,np.zeros(int(.05*SR))])
def silly(txt,speed,stretch_,contour,breath,wob):
    a=tts(txt,speed); f0,sp,ap=world(a)
    E=np.sqrt(sp.mean(axis=1)); v=(f0>0)&(E>.3*E.max())
    wt=np.where(v,stretch_,1.0); wt[:int(len(f0)*.15)]=1.0
    cum=np.concatenate([[0],np.cumsum(wt)]); n=int(cum[-1])
    idx=np.clip(np.interp(np.linspace(0,cum[-1],n),cum,np.arange(len(cum))),0,len(f0)-1)
    lo=np.floor(idx).astype(int); hi=np.minimum(lo+1,len(f0)-1); q=(idx-lo)[:,None]
    S=np.ascontiguousarray(sp[lo]*(1-q)+sp[hi]*q); A=np.ascontiguousarray(np.clip(ap[lo]*(1-q)+ap[hi]*q+breath,0,1))
    x=np.linspace(0,1,n); V=(f0>0)[lo]
    # keep the natural tune of the word, bend it on top
    F=f0[lo]*(1+contour*np.interp(x,[0,.2,.45,.7,1],[-.1,0,1,.25,-.15]))*(1+wob*np.sin(2*np.pi*6*x*n*.005))
    y=pw.synthesize(np.where(V,F,0),S,A,SR)
    y=norm(y,-15); m=int(.04*SR); y[-m:]*=np.linspace(1,0,m)
    return y

ep=EPS[int(sys.argv[1])]; d_=f'eps/{sys.argv[1]}'; os.makedirs(d_,exist_ok=True)
t=0; clips=[]; meta={'ep':int(sys.argv[1]),'mon':ep['mon']}; rms={}
for id,txt,gap,caps in ep['lines']:
    t+=gap
    if id=='name': a=silly(ep.get('say',txt),*ep.get('np',(.85,ep.get('ns',2.4),.6 if ep.get('ns',2.4)>2 else .4,.06,.02)))
    elif id=='g': a=silly(ep.get('gsay',txt),.85,ep['gs'],.5,.04,.025); caps=[ep['goofy'][1]]
    elif id=='end': a=whisper(tts(txt,0.8),1.15)*.55
    else: a=soften(norm(tts(txt)))
    d=len(a)/SR; rms[id]=round(float(np.sqrt((a**2).mean())),3); cap=[]
    if caps:
        w=np.array([len(c.replace('"',''))+2 for c in caps],float); edges=np.concatenate([[0],np.cumsum(w)/w.sum()])*d
        env=np.array([np.sqrt((a[i:i+480]**2).mean()) for i in range(0,len(a),240)])
        for j in range(1,len(edges)-1):
            lo,hi=int(max(0,edges[j]-.16)*100),int(min(d,edges[j]+.16)*100)
            if hi>lo: edges[j]=(lo+np.argmin(env[lo:hi]))/100
        cap=[[round(t+edges[j],3),round(t+edges[j+1],3),c] for j,c in enumerate(caps)]
    meta[id]=[round(t,3),round(t+d,3),cap]; clips.append((id,t,a)); t+=d
total=round(t+1.27,2); meta['total']=total; N=int(total*SR)
def put(buf,a,at,g=1.0):
    i=max(0,int(at*SR)); n=min(len(a),N-i)
    if n>0: buf[i:i+n]+=a[:n]*g
V=np.zeros(N); X=np.zeros(N)
for id,at,a in clips:
    if id=='name': put(V,reverb(a,.9,.16),at)
    elif id=='g': put(V,reverb(a,.5,.08),at,1.1)
    elif id=='end': put(V,reverb(a,1.1,.25),at,1.25)
    else: put(V,reverb(a,.6,.11),at)
def T(d): return np.arange(int(d*SR))/SR
def lp(a,f): return sosfilt(butter(2,f,'lp',fs=SR,output='sos'),a)
def bp(a,l,h): return sosfilt(butter(2,[l,h],'bp',fs=SR,output='sos'),a)
def bell(f=440,d=2.2):
    x=T(d); return sum(a*np.sin(2*np.pi*f*r*x)*np.exp(-x*dc) for r,a,dc in [(1,.5,2),(2.0,.25,2.6),(2.76,.3,3.2),(5.4,.12,5)])
def boom():
    x=T(1.8); return np.sin(2*np.pi*np.cumsum(38+60*np.exp(-x*9))/SR)*np.exp(-x*2.4)+lp(rng.standard_normal(len(x)),500)*np.exp(-x*6)*1.5
def riser(d):
    x=T(d); return bp(rng.standard_normal(len(x)),600,5000)*(x/d)**2.5
def tick():
    x=T(.05); return bp(rng.standard_normal(len(x)),1800,5000)*np.exp(-x*140)
def knock():
    x=T(.25); return bp(rng.standard_normal(len(x)),700,3000)*np.exp(-x*55)*1.4+np.sin(2*np.pi*850*x)*np.exp(-x*38)*.7

def wail():
    x=T(1.6); f=np.interp(x,[0,.4,.9,1.6],[420,760,640,380])*(1+.025*np.sin(2*np.pi*6*x)); ph=2*np.pi*np.cumsum(f)/SR
    return reverb((np.sin(ph)+.3*np.sin(2*ph)+bp(rng.standard_normal(len(x)),500,1500)*.5)*np.sin(np.pi*x/1.6)**1.5,1.6,.6)
def creak():
    x=T(.7); f=np.interp(x,[0,.3,.7],[180,320,210]); return lp(np.sign(np.sin(2*np.pi*np.cumsum(f)/SR))*(np.sin(2*np.pi*23*x)>0),1800)*np.sin(np.pi*x/.7)
def blip(f0,f1,d):
    x=T(d); return np.sin(2*np.pi*np.cumsum(np.linspace(f0,f1,len(x)))/SR)*np.sin(np.pi*x/d)
def many(fn,n,span):
    out=np.zeros(int((span+.6)*SR))
    for j in range(n):
        y=fn(); i=int(rng.uniform(0,span)*SR); out[i:i+len(y)]+=y[:len(out)-i]
    return out
def motor():
    x=T(1.7); f=np.interp(x,[0,.8,1.7],[70,110,85]); return lp(np.sign(np.sin(2*np.pi*np.cumsum(f)/SR)),700)*np.sin(np.pi*x/1.7)*.6
def chime():
    out=np.zeros(int(2.5*SR))
    for j,f in enumerate([660,880,1175,1568]): b=bell(f,1.8); i=int(j*.09*SR); out[i:i+len(b)]+=b
    return out
SFX={'wail':(wail,.16),'boil':(lambda:many(lambda:blip(200,500,.07),18,1.2),.18),'creak':(creak,.14),'boom':(boom,.4),
 'knock2':(lambda:np.concatenate([knock(),knock()]),.55),'bang':(lambda:knock()+np.pad(boom()[:int(.25*SR)],0),.7),
 'chew':(lambda:many(tick,10,1.1),.4),'bubble':(lambda:many(lambda:blip(300,900,.06),12,.7),.22),
 'splash':(lambda:bp(rng.standard_normal(int(.8*SR)),800,6000)*np.exp(-T(.8)*6),.35),'motor':(motor,.12),'chime':(chime,.2)}
nm0=meta['name'][0]; s1=meta['s1'][0]; boomAt=nm0-.1; spin_end=boomAt-.3
x=T(total)
drone=(np.sin(2*np.pi*55*x)+.6*np.sin(2*np.pi*82.6*x)+.35*np.sin(2*np.pi*110.7*x))*(1+.3*np.sin(2*np.pi*.13*x))
air=lp(rng.standard_normal(N),900); bed=drone*.022+air*.02
cut=np.ones(N); cut[int(spin_end*SR):int((s1-.3)*SR)]=0; cut[int(meta['end'][0]*SR-.6*SR):]=.15
X+=bed*cut
put(X,bell(392),0,.35)
tt=0.0
while tt<spin_end: put(X,tick(),tt,.22); tt+=.11+.30*(tt/spin_end)**3
put(X,riser(.8),boomAt-.8,.25); put(X,boom(),boomAt,.55); put(X,bell(196,3),boomAt,.3); put(X,riser(.45),s1-.55,.18)
end0=meta['end'][0]-.6
if ep['amb']=='crickets':
    ch=np.zeros(int(.35*SR))
    for j in range(4):
        y=np.sin(2*np.pi*4300*T(.03))*np.hanning(int(.03*SR)); i=int(j*.05*SR); ch[i:i+len(y)]+=y
    tt=s1
    while tt<end0: put(X,ch,tt,.022); tt+=rng.uniform(.6,1.1)
else:
    n=int((end0-s1)*SR); y=rng.standard_normal(n); xs=np.arange(n)/SR
    y=bp(y,1500,7000)*.035 if ep['amb']=='rain' else bp(y,200,900)*(.6+.4*np.sin(2*np.pi*.23*xs))*.11
    f=int(.5*SR); y[:f]*=np.linspace(0,1,f); y[-f:]*=np.linspace(1,0,f); put(X,y,s1)
for kind,line,edge,off in ep['sfx']:
    fn,g=SFX[kind]; put(X,fn(),meta[line][0 if edge=='start' else 1]+off,g)
def thump():
    y=T(.2); return np.sin(2*np.pi*58*y)*np.exp(-y*22)
tt=meta[ep['heart'][0]][0]
while tt<meta[ep['heart'][1]][1]: put(X,thump(),tt,.35); put(X,thump(),tt+.22,.22); tt+=.9
meta['spin_end']=round(spin_end,3); meta['boom']=round(boomAt,3); meta['sfx']={f'{l}_{e}':meta[l][0 if e=='start' else 1]+o for _,l,e,o in ep['sfx']}
sc=meta['end'][1]+.25; meta['scare']=round(sc,3); X[int(meta['end'][1]*SR):]*=.15
x2=T(.75); fr=np.interp(x2,[0,.08,.3,.75],[500,1500,1150,600])*(1+.06*np.sin(2*np.pi*31*x2))
ph=2*np.pi*np.cumsum(fr)/SR; scr=(np.sin(ph)+.5*np.sin(2.03*ph)+.35*np.sin(3.1*ph)+bp(rng.standard_normal(len(x2)),900,5000)*1.2)
scr*=np.interp(x2,[0,.015,.45,.75],[0,1,.7,0]); put(X,scr/np.abs(scr).max(),sc,.62); put(X,boom(),sc,.6)
g0,g1=meta['g'][0]-.05,meta['g'][1]+.05
X*=np.interp(np.arange(N)/SR,[g0-.12,g0,g1,g1+.2],[1,.15,.15,1])
mix=V+X; mix=np.tanh(mix*1.05); mix*=.95/np.abs(mix).max()
sf.write(d_+'/mix.wav',mix,SR); json.dump(meta,open(d_+'/meta.json','w'))
print(sys.argv[1],total,'quietest line:',min(rms,key=rms.get),min(rms.values()))
