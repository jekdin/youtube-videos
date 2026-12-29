import sys,json,subprocess,numpy as np,sherpa_onnx
D='/home/claude/asr/sherpa-onnx-whisper-small.en/small.en-'
R=sherpa_onnx.OfflineRecognizer.from_whisper(encoder=D+'encoder.int8.onnx',decoder=D+'decoder.int8.onnx',tokens=D+'tokens.txt',num_threads=2)
def load(f):
    return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-f','f32le','-ac','1','-ar','16000','-'],capture_output=True,check=True).stdout,np.float32)
def hear(a):
    s=R.create_stream(); s.accept_waveform(16000,np.concatenate([np.zeros(4800,np.float32),a,np.zeros(8000,np.float32)])); R.decode_stream(s); return s.result.text.strip()
