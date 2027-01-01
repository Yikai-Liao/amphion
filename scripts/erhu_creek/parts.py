"""Compile the original 24-bar score and two independent instrument parts."""

import json
import math
from pathlib import Path

import accompaniment
import mido
import phrasing


def piano_events(midi):
    # Match the native renderer's time integration and positive f64 rounding.
    ppq = midi.ticks_per_beat
    time, tempo = 0.0, 500000
    rows = []
    for msg in midi.tracks[0]:
        if msg.is_meta and msg.type != "set_tempo":
            if msg.time and msg.type != "end_of_track":
                raise ValueError("unexpected timed metadata")
            continue
        time += msg.time * tempo / (ppq * 1e6)
        frame = math.floor(time * 48000 + 0.5)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type in ("note_on", "note_off"):
            rows.append(
                [
                    frame,
                    int(msg.type == "note_on" and msg.velocity > 0),
                    msg.note,
                    msg.velocity,
                ]
            )
        elif msg.type == "control_change" and msg.control == 64:
            rows.append([frame, 2, 64, msg.value])
        else:
            raise ValueError(f"unexpected piano event {msg}")
    return rows


def write(folder: Path):
    folder.mkdir(exist_ok=True, parents=True)
    erhu = mido.MidiFile(phrasing.midi(folder))
    piano = mido.MidiFile(accompaniment.write(folder))
    rows = piano_events(piano)
    (folder / "piano-events.json").write_text(json.dumps(rows), encoding="utf-8")
    duo = mido.MidiFile(type=1, ticks_per_beat=erhu.ticks_per_beat)
    if erhu.ticks_per_beat != piano.ticks_per_beat:
        raise ValueError("the two parts need a common clock")
    duo.tracks.append(erhu.tracks[0])
    track = mido.MidiTrack()
    delay = 0
    for event in piano.tracks[0]:
        if event.type in ("set_tempo", "key_signature", "time_signature"):
            delay += event.time
        else:
            track.append(event.copy(time=event.time + delay))
            delay = 0
    duo.tracks.append(track)
    duo.save(folder / "Creek-Duo.mid")
    write_midi_controls(erhu, folder / "erhu-events.txt")


def write_midi_controls(seq, dest):
    """Preserve only the information the historical native driver could see."""
    t = 0.0
    bend = 2
    with dest.open("w", encoding="utf-8", newline="\n") as f:

        def event(op, n, v):
            print(round(48000 * t), op, n, format(v, ".16g"), file=f)

        for m in seq:
            t += m.time
            if m.type == "note_on" and m.velocity:
                event(0, m.note, m.velocity / 127)
            elif m.type in ("note_on", "note_off"):
                event(1, m.note, 0.0)
            elif m.type == "pitchwheel":
                event(2, 0, bend * m.pitch / 8192)
            elif m.type == "control_change" and m.control == 11:
                event(3, 0, m.value / 127)
            elif m.type == "control_change" and m.control == 6:
                bend = m.value
        t += 2
        event(4, 0, 0)
