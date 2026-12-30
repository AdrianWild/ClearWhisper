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
docs/FOOTAGE.md. A paid ClearWhisper licence does not clear those terms.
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
    # Each offline flag is set only when the caller has not already set it.
    for offline_flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE"):
        os.environ.setdefault(offline_flag, "1")

from cwlib.asr import has_audio_stream  # noqa: E402
from cwlib.outputs import WRITERS, write_all  # noqa: E402
from cwlib.pipeline import Models, audio_path, has_video_stream, lip_path, video_duration  # noqa: E402

# re-exported for older tools
from cwlib.asr import load_audio, load_model, transcribe, transcribe_words  # noqa: E402,F401
import math  # noqa: E402

LIP_MODEL = ROOT / "models" / "auto_avsr" / "vsr_trlrs2lrs3vox2avsp_base.pth"
POOR_SECONDS_FOR_LIPS = 2.0


def apply_calibration(probability: float, calibration: dict) -> float:
    """Platt scaling on the logit of the raw probability (used by tools/eval_confidence.py)."""
    probability = min(max(probability, 1e-6), 1 - 1e-6)
    logit = math.log(probability / (1 - probability))
    return 1 / (1 + math.exp(-(calibration["a"] * logit + calibration["b"])))


def log(message: str, quiet: bool):
    """Write a progress line to stderr unless --quiet was given."""
    if not quiet:
        print(message, file=sys.stderr)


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
    parser.add_argument("--language", default=None, help="e.g. en; default auto-detect (lip reading is English, Spanish, French, Arabic, and Chinese)")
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

    source: Path = args.video
    # A missing input file is refused before any model is loaded.
    if not source.is_file():
        print(f"error: {source} not found", file=sys.stderr)
        return 1
    formats = [name.strip() for name in args.formats.split(",") if name.strip()]
    unknown = [name for name in formats if name not in WRITERS]
    # An unknown output format is refused, and the known formats are listed.
    if unknown:
        print(f"error: unknown format(s) {unknown}; choose from {list(WRITERS)}", file=sys.stderr)
        return 1
    out_dir = args.out_dir or source.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    models = Models(whisper_size=args.model, device=args.device, compute_type=args.compute_type,
                    lip_model=args.lip_reader, av_model=args.av)

    has_audio, has_video = has_audio_stream(source), has_video_stream(source)
    audio_words, regions, audio = [], [], None
    tracked = None

    def tracked_faces():
        """Find faces once. Separation, lip reading, and speaker links reuse this pass."""
        nonlocal tracked
        if tracked is None:
            from cwlib.face import join_broken_tracks, track_faces
            tracks, frame_count, frames = track_faces(source)
            tracked = (join_broken_tracks(tracks), frame_count, frames)
        return tracked

    if has_audio:
        prepared = None
        if args.separate:
            from cwlib.asr import load_audio
            from cwlib.separate import available, separate_main_face
            # Separation needs both a picture and the VisualVoice weights.
            if not has_video or not available():
                log("note: --separate needs a picture and the VisualVoice weights; using the original sound",
                    args.quiet)
            else:
                prepared = separate_main_face(source, load_audio(source), tracked=tracked_faces())
                log("sound: separated the on-screen face's voice", args.quiet)
        if args.reference is not None:
            from cwlib.asr import load_audio
            from cwlib.reference import apply_reference
            # A missing reference file is refused before the sound is read.
            if not args.reference.is_file():
                print(f"error: {args.reference} not found", file=sys.stderr)
                return 1
            base = prepared if prepared is not None else load_audio(source)
            try:
                prepared, reference_info = apply_reference(base, args.reference, kind=args.reference_kind)
            except ValueError as error:
                print(f"error: {error}", file=sys.stderr)
                return 1
            log(reference_info["reason"], args.quiet)
        audio_words, regions, info, audio = audio_path(source, models, args.language, align=not args.no_align,
                                                       audio=prepared)
        log(f"sound: {len(audio_words)} words, language {info.language} ({info.language_probability:.0%})",
            args.quiet)
        # A language other than English has no fitted confidence scores.
        if info.language != "en":
            log("note: confidence is the recognizer's own word probability; the fitted English scores are not used",
                args.quiet)
        elif args.model != "small":
            log("note: confidence for this Whisper size is the model's own word probability", args.quiet)
        extra = getattr(info, "note", "")
        if extra:
            log("note: " + extra, args.quiet)
        english = []
        # Translation runs unless it was turned off, and only when there are sound words.
        if not args.no_translate and audio_words:
            from cwlib.translate import caveat, skip_note, translate_words, write_english
            skip_reason = skip_note(info.language)
            # A language the translator cannot read is left in the spoken words.
            if skip_reason:
                log("note: " + skip_reason, args.quiet)
            elif info.language != "en":
                # Translate the sound transcript before lips. The saved words stay in the spoken language.
                try:
                    english = translate_words(audio_words, info.language)
                except Exception as error:  # noqa: BLE001
                    # A missing local model is raised so the offline message can name it.
                    if _offline_miss(error):
                        raise
                    log("note: the English translation could not be written", args.quiet)
                    english = []
                if english:
                    extra_note = caveat(info.language)
                    if extra_note:
                        log("note: " + extra_note, args.quiet)
                    english_path = out_dir / f"{source.stem}.en.txt"
                    write_english(english_path, english)
                    log(f"wrote {english_path}", args.quiet)
    else:
        regions = [{"start": 0.0, "end": round(video_duration(source), 2), "label": "no_audio"}]
        log("sound: none (no audio track)", args.quiet)

    poor_seconds = sum(region["end"] - region["start"] for region in regions
                       if region["label"] in ("audio_poor", "no_audio"))
    # A silent file has no detected language. The language named on the command line is the one to lip-read.
    spoken = info.language if audio is not None else args.language
    from cwlib.vsr_multi import CKPT as MULTI_LIP_MODEL, available as multi_lips_available, reads as multi_lips_reads
    from cwlib.vsr_zh import CKPT as ZH_LIP_MODEL, available as zh_lips_available
    lips_for = spoken in (None, "en", "zh", "es", "fr", "ar")
    want_lips = (has_video and lips_for and args.lips != "off"
                 and (args.lips == "on" or poor_seconds >= POOR_SECONDS_FOR_LIPS))
    lip_words, mismatches = [], []
    if multi_lips_reads(spoken) and multi_lips_available():
        model_ready, missing = True, MULTI_LIP_MODEL
    elif spoken == "zh":
        model_ready, missing = zh_lips_available(), ZH_LIP_MODEL
    else:
        model_ready, missing = LIP_MODEL.exists(), LIP_MODEL
    # Lips are skipped when the reader for this language is not installed.
    if want_lips and not model_ready:
        log(f"note: lip-reading model not found at {missing}; skipping lips", args.quiet)
        want_lips = False
    if want_lips:
        lip_language = spoken if spoken in ("zh", "es", "fr", "ar") else "en"
        lip_words, lip_info = lip_path(source, models, language=lip_language,
                                       tracked=tracked_faces(), audio=audio, words=audio_words)
        log(f"lips: {len(lip_words)} words (face found in {lip_info['coverage']:.0%} of frames, "
            f"{lip_info['faces']} face track(s))", args.quiet)
        if lip_info.get("skipped"):
            log("note: " + lip_info["skipped"], args.quiet)
        if lip_info.get("note"):
            log("note: " + lip_info["note"], args.quiet)

    # These languages keep the sound transcript. English fuses sound and lips when both exist.
    if spoken in ("zh", "es", "fr", "ar") and audio_words:
        # Keep the sound transcript. The lip words are written beside it only
        # when the caller asks for the lip stream; the combined words stay the sound.
        words = audio_words
        if lip_words:
            log("note: lip words were read; the transcript keeps the words from the sound", args.quiet)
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
        audio_based = [word for word in words if word["source"] != "lips"]
        labels = label_words(audio, audio_based)
        # Each sound word keeps the speaker label that matches it.
        for word, label in zip(audio_based, labels):
            word["speaker"] = label
        links = {}
        if has_video:
            from cwlib.speakers import link_faces
            tracks, frame_count, frames = tracked_faces()
            links = link_faces(audio_based, labels, tracks, frame_count, audio=audio, frames=frames)
            # A sound word takes the face linked to its speaker, unless it already names a face.
            for word in audio_based:
                if word.get("speaker") in links and "face_track" not in word:
                    word["face_track"] = links[word["speaker"]]
        # A lip-only word takes the speaker linked to the face it was read from.
        for word in words:
            if word["source"] == "lips" and "speaker" not in word:
                word["speaker"] = next((speaker for speaker, track_id in links.items()
                                        if track_id == word.get("face_track")), None)

    # No words and no sound means there is nothing usable to write.
    if not words and not has_audio:
        log("error: no sound track and no readable face", args.quiet)
        write_all(out_dir, source.stem, formats, [], regions, [])
        return 3

    paths = write_all(out_dir, source.stem, formats, words, regions, mismatches)
    counts = {source_name: sum(word["source"] == source_name for word in words)
              for source_name in ("audio", "lips", "both")}
    log(f"{len(words)} words ({counts['audio']} sound, {counts['lips']} lips, {counts['both']} both), "
        f"{len(mismatches)} mismatch flag(s), {time.time() - started_at:.0f}s", args.quiet)
    # Name each file that was written.
    for output_path in paths:
        log(f"wrote {output_path}", args.quiet)
    return 0


def _offline_miss(error: BaseException) -> bool:
    """True when the failure is a missing local model and the run was offline."""
    message = f"{type(error).__name__}: {error}"
    return any(marker in message for marker in (
        "LocalEntryNotFound", "offline mode", "HF_HUB_OFFLINE",
        "Cannot find an appropriate cached snapshot", "cached snapshot"))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:  # noqa: BLE001
        # An offline run that missed a local model prints how to fill the cache.
        if "--online" not in sys.argv and _offline_miss(error):
            print(f"error: a model isn't in the local cache ({type(error).__name__}).\n"
                  "Run  tools/setup_models.py  with the project's Python once, with Internet access, "
                  "or rerun with --online.", file=sys.stderr)
            sys.exit(2)
        raise
