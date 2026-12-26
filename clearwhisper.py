#!/usr/bin/env python3
"""ClearWhisper: video (or audio) file -> transcript + per-word timing/confidence stream.

Uses the sound when it is usable, reads lips when it isn't (or isn't there), and
combines the two word by word.

Outputs (next to the input, or in --out-dir), chosen with --formats:
  <name>.txt            transcript, one line per pause-separated phrase
  <name>.words.jsonl    one JSON object per word:
      word, start, end    seconds from the start of the file
      confidence          estimated chance (%) the word is right (calibrated)
      confidence_audio / confidence_lips   each source's own estimate, when used
      confidence_raw      the recogniser's raw probability (%)
      source              "audio", "lips" or "both"
      speaker             S1, S2, ... (with --speakers)
      face_track          on-screen face the word was lip-read from / linked to
      aligned             word time refined by forced alignment (audio, English)
  <name>.quality.jsonl  stretches labelled audio_good / audio_poor / no_speech /
                        no_audio, plus "mismatch" records where sound and lips
                        confidently disagree (possible dubbing / lip-sync fake)
  <name>.vtt / .srt     subtitles (WebVTT with per-word timing tags)
  <name>.ctm            NIST CTM with confidence column

Exit codes: 0 ok, 1 bad input, 3 nothing usable (no sound and no readable face).

ClearWhisper's own code is free for non-commercial use. Commercial use needs
a paid licence from the copyright holder. See LICENSE.

Lip reading uses Auto-AVSR weights whose training data is research-only; see
docs/DATA_SOURCES.md. A paid ClearWhisper licence does not clear those terms.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Offline by default: models come from the local cache (fill it once with
# tools/setup_models.py). Must be set before Hugging Face libraries are imported.
# --online lets missing models download.
if "--online" not in sys.argv:
    for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE"):
        os.environ.setdefault(_k, "1")

from cwlib.asr import has_audio_stream  # noqa: E402
from cwlib.outputs import WRITERS, write_all  # noqa: E402
from cwlib.pipeline import Models, audio_path, has_video_stream, lip_path, video_duration  # noqa: E402

# re-exported for older tools
from cwlib.asr import load_audio, load_model, transcribe, transcribe_words  # noqa: E402,F401
import math  # noqa: E402

LIP_MODEL = ROOT / "models" / "auto_avsr" / "vsr_trlrs2lrs3vox2avsp_base.pth"
POOR_SECONDS_FOR_LIPS = 2.0


def apply_calibration(p: float, cal: dict) -> float:
    """Platt scaling on the logit of the raw probability (used by tools/eval_confidence.py)."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 1 / (1 + math.exp(-(cal["a"] * math.log(p / (1 - p)) + cal["b"])))


def log(msg: str, quiet: bool):
    """Write a progress line to stderr unless --quiet was given."""
    if not quiet:
        print(msg, file=sys.stderr)


def main() -> int:
    """Read one file and write the requested transcript files. Returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default="small",
                        help="Whisper size: small, large-v3-turbo, or large-v3 (default small). "
                             "tiny, base, and medium still load.")
    parser.add_argument("--av", nargs="?", const="auto_avsr", default="off",
                        choices=["off", "auto_avsr", "usr2_huge", "avhubert"],
                        help="read English lips with an audio-visual reader: auto_avsr, usr2_huge, or avhubert. "
                             "--av alone keeps the default audio-visual reader. Off by default.")
    parser.add_argument("--lip-reader", choices=["auto_avsr", "usr2_huge"], default="auto_avsr",
                        help="English visual lip reader. auto_avsr is the default. usr2_huge is USR 2.0 Huge.")
    parser.add_argument("--language", default=None, help="e.g. en; default auto-detect (lip reading is English and Chinese)")
    parser.add_argument("--device", default="cpu", help="Whisper device: cpu (default) or cuda")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--lips", choices=["auto", "on", "off"], default="auto",
                   help="auto: lip-read when there is no sound or >2 s of poor sound (default); "
                        "on: always (also enables sound/lips mismatch checks); off: never")
    parser.add_argument("--speakers", action="store_true", help="label who said each word (S1, S2, ...)")
    parser.add_argument("--separate", action="store_true",
                   help="keep the on-screen face's voice and reduce other sound before transcribing "
                        "(VisualVoice; off by default)")
    parser.add_argument("--reference", type=Path, default=None,
                   help="song, playback capture, or same-time background or atmosphere noise to cancel out of the sound")
    parser.add_argument("--reference-kind", choices=["music", "noise"], default=None,
                   help="music for a song or playback capture; noise for background or atmosphere noise")
    parser.add_argument("--no-align", action="store_true", help="skip forced alignment of word times")
    parser.add_argument("--no-translate", action="store_true",
                        help="keep the transcript in the spoken language and skip the English line")
    parser.add_argument("--formats", default="txt,jsonl,quality",
                   help=f"comma list from: {','.join(WRITERS)} (default txt,jsonl,quality)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--online", action="store_true",
                   help="allow downloading missing models (default: offline, local models only)")
    args = parser.parse_args()

    src: Path = args.video
    if not src.is_file():
        print(f"error: {src} not found", file=sys.stderr)
        return 1
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in WRITERS]
    if bad:
        print(f"error: unknown format(s) {bad}; choose from {list(WRITERS)}", file=sys.stderr)
        return 1
    out_dir = args.out_dir or src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    models = Models(whisper_size=args.model, device=args.device, compute_type=args.compute_type,
                    lip_model=args.lip_reader, av_model=args.av)

    has_audio, has_video = has_audio_stream(src), has_video_stream(src)
    audio_words, regions, audio = [], [], None
    tracked = None

    def tracked_faces():
        """Find faces once. Separation, lip reading, and speaker links reuse this pass."""
        nonlocal tracked
        if tracked is None:
            from cwlib.face import join_broken_tracks, track_faces
            tracks, n, frames = track_faces(src)
            tracked = (join_broken_tracks(tracks), n, frames)
        return tracked

    if has_audio:
        prepared = None
        if args.separate:
            from cwlib.asr import load_audio
            from cwlib.separate import available, separate_main_face
            if not has_video or not available():
                log("note: --separate needs a picture and the VisualVoice weights; using the original sound",
                    args.quiet)
            else:
                prepared = separate_main_face(src, load_audio(src), tracked=tracked_faces())
                log("sound: separated the on-screen face's voice", args.quiet)
        if args.reference is not None:
            from cwlib.asr import load_audio
            from cwlib.reference import apply_reference
            if not args.reference.is_file():
                print(f"error: {args.reference} not found", file=sys.stderr)
                return 1
            base = prepared if prepared is not None else load_audio(src)
            try:
                prepared, ref_info = apply_reference(base, args.reference, kind=args.reference_kind)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
            log(ref_info["reason"], args.quiet)
        audio_words, regions, info, audio = audio_path(src, models, args.language, align=not args.no_align,
                                                       audio=prepared)
        log(f"sound: {len(audio_words)} words, language {info.language} ({info.language_probability:.0%})",
            args.quiet)
        if info.language != "en":
            log("note: confidence is the recognizer's own word probability; the fitted English scores are not used",
                args.quiet)
        elif args.model != "small":
            log("note: confidence for this Whisper size is the model's own word probability", args.quiet)
        extra = getattr(info, "note", "")
        if extra:
            log("note: " + extra, args.quiet)
        english = []
        if not args.no_translate and audio_words:
            from cwlib.translate import caveat, skip_note, translate_words, write_english
            why = skip_note(info.language)
            if why:
                log("note: " + why, args.quiet)
            elif info.language != "en":
                # Translate the sound transcript before lips. The saved words stay in the spoken language.
                try:
                    english = translate_words(audio_words, info.language)
                except Exception as e:  # noqa: BLE001
                    if _offline_miss(e):
                        raise
                    log("note: the English translation could not be written", args.quiet)
                    english = []
                if english:
                    extra_note = caveat(info.language)
                    if extra_note:
                        log("note: " + extra_note, args.quiet)
                    english_path = out_dir / f"{src.stem}.en.txt"
                    write_english(english_path, english)
                    log(f"wrote {english_path}", args.quiet)
    else:
        regions = [{"start": 0.0, "end": round(video_duration(src), 2), "label": "no_audio"}]
        log("sound: none (no audio track)", args.quiet)

    poor = sum(r["end"] - r["start"] for r in regions if r["label"] in ("audio_poor", "no_audio"))
    spoken = info.language if audio is not None else None
    lips_for = spoken in (None, "en", "zh")
    want_lips = has_video and lips_for and args.lips != "off" and (args.lips == "on" or poor >= POOR_SECONDS_FOR_LIPS)
    lip_words, mismatches = [], []
    from cwlib.vsr_zh import CKPT as ZH_LIP_MODEL, available as zh_lips_available
    model_ready = zh_lips_available() if spoken == "zh" else LIP_MODEL.exists()
    if want_lips and not model_ready:
        missing = ZH_LIP_MODEL if spoken == "zh" else LIP_MODEL
        log(f"note: lip-reading model not found at {missing}; skipping lips", args.quiet)
        want_lips = False
    if want_lips:
        lip_words, linfo = lip_path(src, models, language="zh" if spoken == "zh" else "en",
                                    tracked=tracked_faces(), audio=audio, words=audio_words)
        log(f"lips: {len(lip_words)} words (face found in {linfo['coverage']:.0%} of frames, "
            f"{linfo['faces']} face track(s))", args.quiet)
        if linfo.get("skipped"):
            log("note: " + linfo["skipped"], args.quiet)
        if linfo.get("note"):
            log("note: " + linfo["note"], args.quiet)

    if spoken == "zh" and audio_words:
        # Keep the sound transcript. Chinese lip words are written beside it only
        # when the caller asks for the lip stream; the combined words stay the sound.
        words = audio_words
        if lip_words:
            log("note: Chinese lip words were read; the transcript keeps the words from the sound", args.quiet)
    elif lip_words and audio_words:
        from cwlib.fusion import fuse
        words, mismatches = fuse(audio_words, lip_words, regions)
    elif lip_words:
        words = lip_words
    else:
        words = audio_words
    if lip_words and words:
        from cwlib.choose import choose
        words = choose(words, lip_words)

    if args.speakers and audio is not None and words:
        from cwlib.speakers import label_words
        audio_based = [w for w in words if w["source"] != "lips"]
        labels = label_words(audio, audio_based)
        for w, l in zip(audio_based, labels):
            w["speaker"] = l
        if has_video:
            from cwlib.speakers import link_faces
            tracks, n, frames = tracked_faces()
            links = link_faces(audio_based, labels, tracks, n, audio=audio, frames=frames)
            for w in audio_based:
                if w.get("speaker") in links and "face_track" not in w:
                    w["face_track"] = links[w["speaker"]]
        for w in words:  # lip-only words: speaker linked to their face, if any
            if w["source"] == "lips" and "speaker" not in w:
                w["speaker"] = next((s for s, t in (links if has_video else {}).items()
                                     if t == w.get("face_track")), None)

    if not words and not has_audio:
        log("error: no sound track and no readable face", args.quiet)
        write_all(out_dir, src.stem, formats, [], regions, [])
        return 3

    paths = write_all(out_dir, src.stem, formats, words, regions, mismatches)
    counts = {s: sum(w["source"] == s for w in words) for s in ("audio", "lips", "both")}
    log(f"{len(words)} words ({counts['audio']} sound, {counts['lips']} lips, {counts['both']} both), "
        f"{len(mismatches)} mismatch flag(s), {time.time() - t_start:.0f}s", args.quiet)
    for output_path in paths:
        log(f"wrote {output_path}", args.quiet)
    return 0


def _offline_miss(e: BaseException) -> bool:
    """True when the failure is a missing local model and the run was offline."""
    msg = f"{type(e).__name__}: {e}"
    return any(k in msg for k in ("LocalEntryNotFound", "offline mode", "HF_HUB_OFFLINE",
                                  "Cannot find an appropriate cached snapshot", "cached snapshot"))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        if "--online" not in sys.argv and _offline_miss(e):
            print(f"error: a model isn't in the local cache ({type(e).__name__}).\n"
                  "Run  tools/setup_models.py  with the project's Python once, with Internet access, "
                  "or rerun with --online.", file=sys.stderr)
            sys.exit(2)
        raise
