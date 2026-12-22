#!/usr/bin/env python3
"""Build a labelled test set from text-to-speech, mixed with babble noise.

On macOS this uses `say`. On Linux it uses an installed synthesizer such as
espeak-ng. The voices differ by platform, so do not expect the same transcript
or the same scores as a Mac run.

For each sentence: one clean clip, plus copies mixed with "babble" (several other
voices talking at once) at each SNR. Writes <out>/<condition>/<id>.wav and the
matching <id>.txt reference transcript, the layout tools/eval_confidence.py reads.

This is a stand-in for hand-transcribed real footage: TTS voices are cleaner and
more regular than real speakers, so treat the results as a lower bound on how
badly the raw confidence misbehaves, not as the final calibration.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from faster_whisper.audio import decode_audio

SR = 16000

# Harvard sentences (IEEE 1969, public domain). Number words avoided, since
# Whisper may write them as digits and they would be scored as errors.
SENTENCES = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It's easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
    "The juice of lemons makes fine punch.",
    "The box was thrown beside the parked truck.",
    "The hogs were fed chopped corn and garbage.",
    "The ship was torn apart on the sharp reef.",
    "A large size in stockings is hard to sell.",
    "The boy was there when the sun rose.",
    "A rod is used to catch pink salmon.",
    "The source of the huge river is the clear spring.",
    "Kick the ball straight and follow through.",
    "Help the woman get back to her feet.",
    "A pot of tea helps to pass the evening.",
    "Smoky fires lack flame and heat.",
    "The soft cushion broke the man's fall.",
    "The salt breeze came across from the sea.",
    "The dune rose from the edge of the water.",
    "The small pup gnawed a hole in the sock.",
    "The fish twisted and turned on the bent hook.",
    "Press the pants and sew a button on the vest.",
    "The swan dive was far short of perfect.",
    "The beauty of the view stunned the young boy.",
    "Her purse was full of useless trash.",
    "The colt reared and threw the tall rider.",
    "It snowed, rained, and hailed the same morning.",
    "Read verse out loud for pleasure.",
    "Hoist the load to your left shoulder.",
    "Take the winding path to reach the lake.",
    "Note closely the size of the gas tank.",
    "Wipe the grease off his dirty face.",
    "Mend the coat before you go out.",
    "The wrist was badly strained and hung limp.",
    "The stray cat gave birth to kittens.",
    "The young girl gave no clear response.",
    "The meal was cooked before the bell rang.",
    "What joy there is in living.",
    "A king ruled the state in the early days.",
]

# macOS `say` voices. Linux uses the espeak-ng names below.
MAC_TARGET_VOICES = ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa"]
MAC_BABBLE_VOICES = ["Fred", "Reed (English (US))", "Shelley (English (UK))", "Albert",
                     "Flo (English (US))", "Eddy (English (UK))"]
# Distinct espeak-ng English voices so babble is several talkers, not one voice.
LINUX_TARGET_VOICES = ["en-us+f2", "en-gb", "en-gb-scotland", "en-us+f3", "en-us", "en-gb-x-rp"]
LINUX_BABBLE_VOICES = ["en-us+m3", "en-us+m4", "en-gb+f3", "en-us+m5", "en-gb+f4", "en-gb-x-gbclan"]

if sys.platform == "darwin":
    TARGET_VOICES = MAC_TARGET_VOICES
    BABBLE_VOICES = MAC_BABBLE_VOICES
else:
    TARGET_VOICES = LINUX_TARGET_VOICES
    BABBLE_VOICES = LINUX_BABBLE_VOICES


def _linux_synth() -> str:
    for name in ("espeak-ng", "espeak", "espeak-ng.exe", "espeak.exe"):
        if shutil.which(name):
            return name
    raise SystemExit("no speech synthesizer found: install espeak-ng, or use macOS say")


def tts(text: str, voice: str, tmp: Path) -> np.ndarray:
    if sys.platform == "darwin":
        aiff = tmp / "tts.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        return decode_audio(str(aiff), sampling_rate=SR)
    wav = tmp / "tts.wav"
    subprocess.run([_linux_synth(), "-v", voice, "-w", str(wav), text], check=True)
    return decode_audio(str(wav), sampling_rate=SR)


def write_wav(path: Path, x: np.ndarray) -> None:
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def power(x: np.ndarray) -> float:
    return float(np.mean(x ** 2)) + 1e-12


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--snrs", default="10,5,0,-5", help="babble SNRs in dB (a clean copy is always made)")
    ap.add_argument("--babble-talkers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    snrs = [float(s) for s in args.snrs.split(",")]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Babble source material: every sentence in every babble voice, concatenated per voice.
        print("rendering babble voices...")
        babble_tracks = []
        for v in BABBLE_VOICES:
            babble_tracks.append(np.concatenate([tts(s, v, tmp) for s in SENTENCES]))

        for i, sentence in enumerate(SENTENCES):
            sid = f"s{i:03d}"
            voice = TARGET_VOICES[i % len(TARGET_VOICES)]
            pad = np.zeros(int(0.4 * SR), dtype=np.float32)
            clean = np.concatenate([pad, tts(sentence, voice, tmp), pad])
            clean = 0.5 * clean / (np.max(np.abs(clean)) + 1e-9)

            conditions = {"clean": clean}
            for snr in snrs:
                babble = np.zeros_like(clean)
                for t in rng.choice(len(babble_tracks), args.babble_talkers, replace=False):
                    track = babble_tracks[t]
                    start = rng.integers(0, len(track) - len(clean))
                    babble += track[start:start + len(clean)]
                scale = np.sqrt(power(clean) / (power(babble) * 10 ** (snr / 10)))
                mix = clean + scale * babble
                conditions[f"babble_{snr:+.0f}dB"] = 0.9 * mix / (np.max(np.abs(mix)) + 1e-9)

            for cond, audio in conditions.items():
                d = args.out / cond
                d.mkdir(parents=True, exist_ok=True)
                write_wav(d / f"{sid}.wav", audio)
                (d / f"{sid}.txt").write_text(sentence + "\n")
            print(f"{sid} ({voice}): {sentence}")


if __name__ == "__main__":
    main()
