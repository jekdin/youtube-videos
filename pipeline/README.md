# Last Lantern video pipeline

Run from a working folder holding these files.

Needs: python packages kokoro-onnx, soundfile, pyworld, scipy, numpy, playwright, sherpa-onnx; ffmpeg.
Downloads (not stored here): kokoro-v1.0.onnx and voices-v1.0.bin (github.com/thewh1teagle/kokoro-onnx releases),
sherpa-onnx-whisper-small.en (github.com/k2-fsa/sherpa-onnx releases; path is set at the top of check_lib.py).

1. Add the episode to EPS in eps.py and its scenes to film2.html.
2. python3 audio2.py N        -> eps/N/mix.wav, meta.json
3. python3 checkmix.py N      -> transcribes every line; every word must come through
4. python3 render2.py N sheet -> preview frames; look at them
5. python3 render2.py N       -> eps/N/out.mp4
6. python3 check.py N         -> final word check on the finished video
