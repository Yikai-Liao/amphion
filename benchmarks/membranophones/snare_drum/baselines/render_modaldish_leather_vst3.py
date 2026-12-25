#!/usr/bin/env python3
"""
Thin MIDI/event adapter executing UNMODIFIED upstream odoare/ModalDish v0.2.2
(ModalDish Instrument.vst3) loaded with Olivier Doare's official factory preset
`Source/Presets/[PERC] 2-Leather.xml` (FEM+Berry circular leather drumhead tuned
to concert snare batter fundamental f1 = 205 Hz) via Spotify pedalboard.
Note honestly: `[PERC] 2-Leather.xml` models a leather drum membrane with zero
snare wire bed — evaluated candidly alongside dedicated snare baselines.
"""
import pathlib, re, struct, time
import numpy as np, soundfile as sf, mido, pedalboard

VST3 = "/home/lyk/code/amphion/benchmarks/_upstream/ModalDish/release/ModalDish Instrument.vst3"
PRESET = pathlib.Path("/home/lyk/code/amphion/benchmarks/_upstream/ModalDish/Source/Presets/[PERC] 2-Leather.xml")
SDIR = pathlib.Path("/home/lyk/code/amphion/benchmarks/membranophones/snare_drum")
DUR = 19.15
JUCE_B64 = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"

def juce_b64_decode(s: str) -> bytes:
    size_str, data = s.split(".", 1)
    size = int(size_str); out = bytearray(size)
    inv = {c: i for i, c in enumerate(JUCE_B64)}
    pos = 0
    for i in range(0, len(data), 4):
        v = 0
        for j, ch in enumerate(data[i:i+4]): v |= (inv[ch] & 63) << (j * 6)
        for b in range(3):
            if pos < size: out[pos] = (v >> (b * 8)) & 0xFF; pos += 1
    return bytes(out)

def juce_b64_encode(b: bytes) -> str:
    n = len(b); out = [f"{n}."]
    for i in range(0, n, 3):
        v = b[i] | ((b[i+1] << 8) if i+1 < n else 0) | ((b[i+2] << 16) if i+2 < n else 0)
        out.extend([JUCE_B64[v & 63], JUCE_B64[(v>>6)&63], JUCE_B64[(v>>12)&63], JUCE_B64[(v>>18)&63]])
    return "".join(out)

p = pedalboard.load_plugin(VST3)
orig_xml = p.raw_state[8:].decode("utf-8")
ic = juce_b64_decode(re.search(r"<IComponent>(.*?)</IComponent>", orig_xml, re.S).group(1))
inner = ic[8:8 + struct.unpack("<I", ic[4:8])[0]].decode("utf-8")
ver = (re.search(r'version="(\d+)"', inner) or [None, "1"])[1]
body = re.sub(r"<\?xml[^>]+\?>\s*", "", PRESET.read_text(encoding="utf-8"), count=1)
new_inner = f'<?xml version="1.0" encoding="UTF-8"?>\n\n<ModalDishState version="{ver}">\n{body}\n</ModalDishState>\n'.encode("utf-8")
new_ic_b64 = juce_b64_encode(b"VC2!" + struct.pack("<I", len(new_inner)) + new_inner)
new_outer = re.sub(r"<IComponent>.*?</IComponent>", f"<IComponent>{new_ic_b64}</IComponent>", orig_xml, flags=re.S).encode("utf-8")
p.raw_state = b"VC2!" + struct.pack("<I", len(new_outer)) + new_outer
time.sleep(0.35)
p.unmapped_hit = True
p.base_freq_hz = 205.0

msgs = []
for line in (SDIR / "events.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"): continue
    o, du, n, v = line.split()
    msgs.append((mido.Message("note_on", channel=0, note=25, velocity=int(v)).bytes(), float(o)))
    msgs.append((mido.Message("note_off", channel=0, note=25, velocity=0).bytes(), float(o) + 0.06))

t0 = time.perf_counter()
au = np.asarray(p(msgs, duration=DUR, sample_rate=48000, num_channels=2, buffer_size=256), dtype=np.float64).T
wall = time.perf_counter() - t0
mono = au.mean(axis=1)
pk = float(np.max(np.abs(mono)))
sf.write(str(SDIR / "renders/oss_modaldish_leather_vst3.wav"), np.clip(mono * ((10**(-1/20))/max(pk, 1e-12)), -1, 1), 48000, subtype="PCM_16")
print(f"ModalDish v0.2.2 [PERC] 2-Leather rendered {DUR}s in {wall:.3f}s (RTF={wall/DUR:.4f}), pk={pk:.5f}")
