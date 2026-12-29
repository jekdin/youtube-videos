import sys,json,subprocess,numpy as np,sherpa_onnx
D='/home/claude/asr/sherpa-onnx-whisper-small.en/small.en-'
R=sherpa_onnx.OfflineRecognizer.from_whisper(encoder=D+'encoder.int8.onnx',decoder=D+'decoder.int8.onnx',tokens=D+'tokens.txt',num_threads=2)
def load(f):
    return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-f','f32le','-ac','1','-ar','16000','-'],capture_output=True,check=True).stdout,np.float32)
def hear(a):
    s=R.create_stream(); s.accept_waveform(16000,np.concatenate([np.zeros(4800,np.float32),a,np.zeros(8000,np.float32)])); R.decode_stream(s); return s.result.text.strip()
def run(f,meta,label):
    M=json.load(open(meta)); a=load(f); print('=====',label)
    for k,v in M.items():
        if isinstance(v,list) and len(v)==3 and isinstance(v[2],list):
            x=a[max(0,int((v[0]/1.12-.06)*16000)):int((v[1]/1.12+.12)*16000)]
            print(f'{k:5} said: {hear(x)!r}',flush=True)
for n in sys.argv[1:]:
    if n=='1': run('Last Lantern Ep 1 The Mothman.mp4','meta.json','ep1 (live)')
    else: run(f'eps/{n}/out.mp4',f'eps/{n}/meta.json',f'ep{n}')
