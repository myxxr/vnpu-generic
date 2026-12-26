#!/usr/bin/env python3
"""Silero-VAD streaming voice activity detection on Allwinner A733 NPU.

Usage:
  python3 examples/vad_stream.py --wav your_audio.wav
  python3 examples/vad_stream.py            # runs a built-in synthetic modulation demo
  # record 5s from mic on the board:
  # arecord -d 5 -r 16000 -c 1 -f S16_LE /tmp/mic.wav && python3 examples/vad_stream.py --wav /tmp/mic.wav
"""
import argparse
import wave

import numpy as np

from _common import ROOT, load_engine


def load_wav_mono16k(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"expect 16-bit PCM wav, got sampwidth={sw}")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n16 = int(len(pcm) * 16000 / sr)
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n16), np.arange(len(pcm)), pcm).astype(np.float32)
    return pcm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / "models/vad"))
    ap.add_argument("--wav", default=None)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--lib", default=None)
    args = ap.parse_args()

    if args.wav:
        pcm = load_wav_mono16k(args.wav)
        src = args.wav
    else:
        # synthetic test signal with varying envelopes (FP32 parity reference demo)
        t = np.arange(16000 * 6, dtype=np.float32) / 16000.0
        pcm = (0.04 * np.random.default_rng(7).standard_normal(len(t))).astype(np.float32)
        for (a, b) in [(0.5, 1.5), (2.0, 3.5), (4.2, 5.2)]:
            sl = slice(int(a * 16000), int(b * 16000))
            tt = t[sl] - a
            pcm[sl] += (0.35 * np.sin(2 * np.pi * (180 + 90 * np.sin(2 * np.pi * 2 * tt)) * tt)).astype(np.float32)
        src = "built-in synthetic demo"

    eng = load_engine(args.model, args.lib)
    import time
    # warmup with zero state
    state = np.zeros((2, 1, 128), dtype=np.float32)
    eng.run({"input": np.zeros((1, 512), dtype=np.float32), "state": state})

    in_names = [m["name"] for m in eng.manifest["model_inputs"]]
    out_names = eng.manifest["model_output_names"]
    state_key_in = "state" if "state" in in_names else in_names[1]
    sig_key_in = "input" if "input" in in_names else in_names[0]

    state = np.zeros((2, 1, 128), dtype=np.float32)
    probs, times = [], []
    for i in range(0, len(pcm) - 511, 512):
        chunk = pcm[i:i + 512][None].astype(np.float32)
        t0 = time.perf_counter()
        r = eng.run({sig_key_in: chunk, state_key_in: state})
        times.append((time.perf_counter() - t0) * 1000.0)
        p_arr = [v for k, v in r.items() if np.asarray(v).size == 1][0]
        s_arr = [v for k, v in r.items() if np.asarray(v).size == 256][0]
        probs.append(float(np.asarray(p_arr).reshape(-1)[0]))
        state = np.asarray(s_arr).reshape(2, 1, 128)

    print(f"VAD source={src}, duration={len(probs)*0.032:.2f}s, chunks={len(probs)}")
    print(f"NPU mean infer={np.mean(times):.3f}ms per 32ms audio frame ({32.0/np.mean(times):.1f}x real-time headroom), prob range=[{min(probs):.4f}, {max(probs):.4f}]")
    segs, ins, st = [], False, 0.0
    for i, p in enumerate(probs):
        if p > args.threshold and not ins:
            st, ins = i * 0.032, True
        if p <= args.threshold and ins:
            segs.append((round(st, 2), round(i * 0.032, 2))); ins = False
    if ins:
        segs.append((round(st, 2), round(len(probs) * 0.032, 2)))
    print(f"Speech segments (p > {args.threshold}): {segs}")


if __name__ == "__main__":
    main()
