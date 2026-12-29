from kokoro_onnx import Kokoro
import numpy as np, pyworld as pw, soundfile as sf, json
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly
SR=24000
k=Kokoro('kokoro-v1.0.onnx','voices-v1.0.bin')
voice=k.get_voice_style('am_michael')*0.55+k.get_voice_style('am_onyx')*0.45
def tts(t,speed=1.0):
    a,sr=k.create(t,voice=voice,speed=speed,lang='en-us'); a=a.astype(np.float64)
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
    y=(a*(1-.6*W)+dark*.6*W)*(1-.28*W)
    n=int(.13*SR); y[-n:]*=np.cos(np.linspace(0,np.pi/2,n))**1.5
    y[:200]*=np.linspace(0,1,200)
    return y

# the name: a silly, breathy ghost moan
def name_line():
    a=tts("The Mothman.",0.82); f0,sp,ap=world(a)
    E=np.sqrt(sp.mean(axis=1)); voiced=(f0>0)&(E>.25*E.max())
    wt=np.where(voiced,3.2,1.0); wt[:int(len(f0)*.17)]=.8      # stretch vowels, keep "the" short
    cum=np.concatenate([[0],np.cumsum(wt)]); n=int(2.15/0.005)
    idx=np.interp(np.linspace(0,cum[-1],n),cum,np.arange(len(cum)))
    idx=np.clip(idx,0,len(f0)-1); lo=np.floor(idx).astype(int); hi=np.minimum(lo+1,len(f0)-1); q=(idx-lo)[:,None]
    S=np.ascontiguousarray(sp[lo]*(1-q)+sp[hi]*q); A=ap[lo]*(1-q)+ap[hi]*q
    V=(f0>0)[lo]; x=np.linspace(0,1,n)
    F=np.interp(x,[0,.14,.22,.40,.52,.62,.76,.88,1],[105,110,150,265,205,160,235,150,92])
    F=F*(1+np.where(x>.3,.045,0)*np.sin(2*np.pi*6.2*x*2.15))   # wobble
    A=np.ascontiguousarray(np.clip(A+.22,0,1))
    y=pw.synthesize(np.where(V,F,0),S,A,SR)
    wh=pw.synthesize(np.zeros(n),S,np.ones_like(S),SR)
    wh=sosfilt(butter(2,300,'hp',fs=SR,output='sos'),wh)
    m=min(len(y),len(wh)); y=y[:m]; wh=wh[:m]
    y=norm(y,-16); wh=wh/np.abs(wh).max()*.5
    swell=np.interp(np.linspace(0,1,m),[0,.2,.42,.55,.75,1],[.75,.8,1.15,.85,1.05,.45])
    out=(y*.62+wh*.75)*swell
    k=int(.45*SR); base=S[int(n*.8)]                            # little sigh at the end
    sn=int(.45/0.005); sg=pw.synthesize(np.zeros(sn),np.ascontiguousarray(np.tile(base,(sn,1))),np.ones((sn,S.shape[1])),SR)[:k]
    sg=sg/np.abs(sg).max()*.16*np.sin(np.linspace(0,np.pi,len(sg)))**2
    over=int(.12*SR); full=np.zeros(m+len(sg)-over); full[:m]+=out; full[m-over:]+=sg
    n2=int(.1*SR); full[-n2:]*=np.linspace(1,0,n2)
    return full

# one goofy word: "Twice", a swooping half-moan
def goofy_line():
    a=tts("Twice.",0.85); f0,sp,ap=world(a)
    E=np.sqrt(sp.mean(axis=1)); v=(f0>0)&(E>.3*E.max())
    cum=np.concatenate([[0],np.cumsum(np.where(v,3.5,1.0))]); n=int(1.5/0.005)
    idx=np.clip(np.interp(np.linspace(0,cum[-1],n),cum,np.arange(len(cum))),0,len(f0)-1)
    lo=np.floor(idx).astype(int); hi=np.minimum(lo+1,len(f0)-1); q=(idx-lo)[:,None]
    S=np.ascontiguousarray(sp[lo]*(1-q)+sp[hi]*q); A=np.ascontiguousarray(np.clip(ap[lo]*(1-q)+ap[hi]*q+.12,0,1))
    x=np.linspace(0,1,n)
    # dopey cartoon oaf: low, flat, lazy
    F=np.interp(x,[0,.18,.4,.6,.8,1],[105,125,118,130,110,90])
    A=np.ascontiguousarray(np.clip(ap[lo]*(1-q)+ap[hi]*q,0,1))
    bins=np.arange(S.shape[1]); S=np.ascontiguousarray(np.array([np.interp(bins/0.9,bins,r) for r in S]))
    y=norm(pw.synthesize(np.where((f0>0)[lo],F,0),S,A,SR),-14)
    k=int(.55*SR); y[-k:]*=np.cos(np.linspace(0,np.pi/2,k))**2
    return y

lines=[ # id, text, start gap before, captions, kind
 ('i1',"Every night, the lantern picks one.",0.05,["EVERY NIGHT,","THE LANTERN","PICKS ONE."]),
 ('i2',"Whoever it stops on, gets out.",0.20,["WHOEVER IT","STOPS ON,","GETS OUT."]),
 ('i3',"Tonight, don't look away.",0.25,["TONIGHT,","DON'T LOOK","AWAY."]),
 ('name',None,0.95,[]),
 ('s1',"Point Pleasant, West Virginia.",1.05,["POINT PLEASANT,","WEST VIRGINIA."]),
 ('s2',"A little white house by the river.",0.22,["A LITTLE","WHITE HOUSE","BY THE RIVER."]),
 ('s3',"On Danny's window, there are two red smudges.",0.3,["ON DANNY'S","WINDOW,","THERE ARE TWO","RED SMUDGES."]),
 ('s4',"Side by side.",0.3,["SIDE BY SIDE."]),
 ('s5',"Those weren't there yesterday, says Mom.",0.45,["\"THOSE WEREN'T","THERE","YESTERDAY,\"","SAYS MOM."]),
 ('s6',"If something taps the glass, don't look for a face.",0.4,["\"IF SOMETHING","TAPS THE GLASS,","DON'T LOOK","FOR A FACE."]),
 ('s7',"Look for the eyes.",0.3,["LOOK FOR","THE EYES.\""]),
 ('s8',"Danny laughs, and leaves his lamp on.",0.5,["DANNY LAUGHS,","AND LEAVES","HIS LAMP ON."]),
 ('s9',"At three oh seven, something taps.",0.6,["AT 3:07,","SOMETHING","TAPS."]),
 ('s10',"Twice.",0.75,["TWIIICE."]),
 ('s11',"He shuts his eyes and counts to a hundred.",0.55,["HE SHUTS","HIS EYES","AND COUNTS","TO A HUNDRED."]),
 ('s12',"When he opens them, the window is empty.",0.6,["WHEN HE","OPENS THEM,","THE WINDOW","IS EMPTY."]),
 ('s13',"And the lamp is off.",0.6,["AND THE LAMP","IS OFF."]),
 ('s14',"Then something taps again.",1.1,["THEN SOMETHING","TAPS AGAIN."]),
 ('end',None,1.1,["FROM INSIDE."]),
]
V1=json.load(open('meta_v1.json'))
t=0; clips=[]; meta={}
for id,txt,gap,caps in lines:
    t=max(t+min(gap,.18),V1[id][0])
    if id=='name': a=name_line(); d=len(a)/SR
    elif id=='s10': a=goofy_line(); d=len(a)/SR
    elif id=='end': a=whisper(tts("From inside.",0.8),1.15)*.55; d=len(a)/SR
    else: a=soften(norm(tts(txt))); d=len(a)/SR
    cap=[]
    if caps:
        w=np.array([len(c.replace('"',''))+2 for c in caps],float); edges=np.concatenate([[0],np.cumsum(w)/w.sum()])*d
        hop=240; env=np.array([np.sqrt((a[i:i+480]**2).mean()) for i in range(0,len(a),hop)])
        for j in range(1,len(edges)-1):  # snap each caption break to a nearby dip
            lo,hi=int(max(0,edges[j]-.16)*100),int(min(d,edges[j]+.16)*100)
            if hi>lo: edges[j]=(lo+np.argmin(env[lo:hi]))/100
        cap=[[round(t+edges[j],3),round(t+edges[j+1],3),c] for j,c in enumerate(caps)]
    meta[id]=[round(t,3),round(t+d,3),cap]
    clips.append((id,t,a)); t+=d
total=round(t+1.27,2); meta['total']=total
N=int(total*SR)
def put(buf,a,at,g=1.0):
    i=int(at*SR); n=min(len(a),N-i)
    if n>0: buf[i:i+n]+=a[:n]*g
V=np.zeros(N); X=np.zeros(N)
for id,at,a in clips:
    if id=='name': put(V,reverb(a,1.6,.32),at)
    elif id=='s10': put(V,reverb(a,.5,.08),at,1.1)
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
nm0,nm1=meta['name'][:2]; s1=meta['s1'][0]
# drones
x=T(total)
drone=(np.sin(2*np.pi*55*x)+.6*np.sin(2*np.pi*82.6*x)+.35*np.sin(2*np.pi*110.7*x))*(1+.3*np.sin(2*np.pi*.13*x))
air=lp(rng.standard_normal(N),900)
bed=drone*.022+air*.02
cut=np.ones(N)
def ramp(a,b,va,vb): 
    i,j=int(a*SR),min(N,int(b*SR)); cut[i:j]=np.linspace(va,vb,j-i)
boomAt=nm0-.6
ramp(boomAt-.35,boomAt,1,0); cut[int(boomAt*SR):int((s1-.4)*SR)]=0; ramp(s1-.4,s1,0,1)
cut[int(meta['s13'][0]*SR-.3*SR):]=.15
X+=bed*cut
put(X,bell(392),0,.35)
spin_end=boomAt-.35
tt=0.0; step=.11
while tt<spin_end: put(X,tick(),tt,.22); step=.11+.30*(tt/spin_end)**3; tt+=step
meta['spin_end']=round(spin_end,3); meta['boom']=round(boomAt,3)
put(X,riser(.8),boomAt-.8,.25); put(X,boom(),boomAt,.55); put(X,bell(196,3),boomAt,.3); put(X,bell(392),boomAt+.02,.18)
put(X,riser(.45),s1-.55,.18)
# night crickets in the house scenes
ch=np.zeros(int(.35*SR))
for j in range(4):
    y=np.sin(2*np.pi*4300*T(.03))*np.hanning(int(.03*SR)); i=int(j*.05*SR); ch[i:i+len(y)]+=y
tt=s1
while tt<meta['s13'][0]-.6: put(X,ch,tt,.022); tt+=rng.uniform(.6,1.1)
tap1=meta['s9'][1]-.28; meta['tap1']=round(tap1,3); put(X,knock(),tap1,.5)
tw=meta['s10'][0]-.55; meta['tap2']=[round(tw,3),round(tw+.24,3)]
for q in meta['tap2']: put(X,knock(),q,.55)
# heartbeat while counting
def thump(): 
    y=T(.2); return np.sin(2*np.pi*58*y)*np.exp(-y*22)
tt=meta['s11'][0]
while tt<meta['s12'][1]: put(X,thump(),tt,.35); put(X,thump(),tt+.22,.22); tt+=.9
off=meta['s13'][0]-.25; meta['lampoff']=round(off,3); put(X,knock(),off,.14); put(X,boom(),off,.18)
tg=meta['s14'][1]+.2; meta['tap3']=[round(tg,3),round(tg+.3,3)]
for q in meta['tap3']: put(X,knock(),q,.6)
sc=meta['end'][1]+.25; meta['scare']=round(sc,3); X[int(meta['end'][1]*SR):]*=.15
x2=T(.75); fr=np.interp(x2,[0,.08,.3,.75],[500,1500,1150,600])*(1+.06*np.sin(2*np.pi*31*x2))
ph=2*np.pi*np.cumsum(fr)/SR; scr=(np.sin(ph)+.5*np.sin(2.03*ph)+.35*np.sin(3.1*ph)+bp(rng.standard_normal(len(x2)),900,5000)*1.2)
scr*=np.interp(x2,[0,.015,.45,.75],[0,1,.7,0]); put(X,scr/np.abs(scr).max(),sc,.62); put(X,boom(),sc,.6)
g0,g1=meta['s10'][0]-.08,meta['s10'][1]+.08
duck=np.interp(np.arange(N)/SR,[g0-.12,g0,g1,g1+.2],[1,.08,.08,1]); X*=duck
mix=V+X; mix=np.tanh(mix*1.05); mix*=.95/np.abs(mix).max()
sf.write('mix.wav',mix,SR); json.dump(meta,open('meta.json','w'))
print(total); print({i:meta[i][:2] for i,_,_ in clips})
