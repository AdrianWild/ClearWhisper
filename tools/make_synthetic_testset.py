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

SAMPLE_RATE = 16000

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

# macOS uses the say voices. Other systems use the espeak-ng voices.
if sys.platform == "darwin":
    TARGET_VOICES = MAC_TARGET_VOICES
    BABBLE_VOICES = MAC_BABBLE_VOICES
else:
    TARGET_VOICES = LINUX_TARGET_VOICES
    BABBLE_VOICES = LINUX_BABBLE_VOICES


def linux_synthesizer() -> str:
    """Return the installed speech synthesizer on this machine."""
    # Prefer espeak-ng, then the older espeak names.
    for name in ("espeak-ng", "espeak", "espeak-ng.exe", "espeak.exe"):
        if shutil.which(name):
            return name
    raise SystemExit("no speech synthesizer found: install espeak-ng, or use macOS say")


def tts(text: str, voice: str, temporary: Path) -> np.ndarray:
    """Return the spoken text as 16 kHz samples."""
    # macOS speaks with say. Other systems speak with the installed synthesizer.
    if sys.platform == "darwin":
        aiff = temporary / "tts.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        return decode_audio(str(aiff), sampling_rate=SAMPLE_RATE)
    wav = temporary / "tts.wav"
    subprocess.run([linux_synthesizer(), "-v", voice, "-w", str(wav), text], check=True)
    return decode_audio(str(wav), sampling_rate=SAMPLE_RATE)


def write_wav(path: Path, samples: np.ndarray) -> None:
    """Write mono 16-bit samples at the test-set sample rate."""
    samples = np.clip(samples, -1, 1)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes((samples * 32767).astype("<i2").tobytes())


def power(samples: np.ndarray) -> float:
    """Return the mean square of the samples, with a small floor."""
    return float(np.mean(samples ** 2)) + 1e-12


def main() -> None:
    """Write a clean clip and babble mixes for each sentence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--snrs", default="10,5,0,-5", help="babble SNRs in dB (a clean copy is always made)")
    parser.add_argument("--babble-talkers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    noise_levels = [float(level) for level in args.snrs.split(",")]

    with tempfile.TemporaryDirectory() as temporary_name:
        temporary = Path(temporary_name)
        # Babble source material: every sentence in every babble voice, concatenated per voice.
        print("rendering babble voices...")
        babble_tracks = []
        # Each babble voice speaks every sentence, joined into one track.
        for voice in BABBLE_VOICES:
            babble_tracks.append(np.concatenate([tts(sentence, voice, temporary) for sentence in SENTENCES]))

        # Each sentence is spoken by one target voice, then mixed at each noise level.
        for sentence_index, sentence in enumerate(SENTENCES):
            clip_id = f"s{sentence_index:03d}"
            voice = TARGET_VOICES[sentence_index % len(TARGET_VOICES)]
            pad = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
            clean = np.concatenate([pad, tts(sentence, voice, temporary), pad])
            clean = 0.5 * clean / (np.max(np.abs(clean)) + 1e-9)

            conditions = {"clean": clean}
            # Each noise level mixes several babble tracks under the clean sentence.
            for level in noise_levels:
                babble = np.zeros_like(clean)
                # Pick the requested number of babble tracks and cut each one to the clip length.
                for track_index in rng.choice(len(babble_tracks), args.babble_talkers, replace=False):
                    track = babble_tracks[track_index]
                    start = rng.integers(0, len(track) - len(clean))
                    babble += track[start:start + len(clean)]
                scale = np.sqrt(power(clean) / (power(babble) * 10 ** (level / 10)))
                mix = clean + scale * babble
                conditions[f"babble_{level:+.0f}dB"] = 0.9 * mix / (np.max(np.abs(mix)) + 1e-9)

            # Write the clean clip and each mix, with the same reference sentence.
            for condition, audio in conditions.items():
                folder = args.out / condition
                folder.mkdir(parents=True, exist_ok=True)
                write_wav(folder / f"{clip_id}.wav", audio)
                (folder / f"{clip_id}.txt").write_text(sentence + "\n")
            print(f"{clip_id} ({voice}): {sentence}")


if __name__ == "__main__":
    main()
