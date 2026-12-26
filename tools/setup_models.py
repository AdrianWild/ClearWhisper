#!/usr/bin/env python3
"""Download the models ClearWhisper needs that aren't fetched automatically.

  models/mediapipe/face_landmarker.task           MediaPipe face landmarks (Apache-2.0)
  third_party/auto_avsr/                          Auto-AVSR code (Apache-2.0), pinned commit
  models/auto_avsr/vsr_trlrs2lrs3vox2avsp_base.pth  lip-reading weights (~1 GB; research-only
                                                  training data, see docs/DATA_SOURCES.md)
  third_party/cnvsrc/                             Chinese lip-reading code (non-commercial)
  models/cnvsrc/model_avg_last5_cncvs_cnvsrc-multi.pth
                                                  Chinese lip-reading weights (~1 GB)
  models/auto_avsr/20words_mean_face.npy          average face used for mouth alignment
  models/light_asd/pretrain_AVA_CVPR.model        Light-ASD active-speaker weights (MIT)
  models/yunet/face_detection_yunet_2023mar.onnx  small-face detector used before a crop (MIT)
  third_party/VisualVoice/                        VisualVoice code (CC BY-NC), pinned commit
  models/visualvoice/*.pth                        VisualVoice separation weights (CC BY-NC)

Also caches Whisper, wav2vec2 and the SpeechBrain voiceprint model from Hugging
Face. After this, clearwhisper.py runs with no Internet access (offline is its
default; copy the project folder and ~/.cache/huggingface to an air-gapped machine).

The official lip-reading weights are on Google Drive, which often refuses
automated downloads ("quota exceeded"), so a Hugging Face copy is used and
checked against the MD5 prefix published in the Auto-AVSR README (49f77).
Pass --no-lips to skip the lip-reading parts. Pass --av to also fetch the
optional audio-visual weights. --whisper large-v3-turbo caches the turbo model.
Pass --usr2 to clone USR 2.0 and use models/usr2/huge_high_resource_lrs2lrs3vox2avsp.pth.
Pass --avhubert to clone AV-HuBERT and use models/avhubert/large_noise_pt_noise_ft_433h.pt.
Those two checkpoints are placed by hand when the official download refuses an automated fetch.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                  "float16/latest/face_landmarker.task")
AUTO_AVSR_REPO = "https://github.com/mpc001/auto_avsr.git"
AUTO_AVSR_COMMIT = "182b628"
VSR_URL = "https://huggingface.co/PLB/vsr_trlrs2lrs3vox2avsp_base/resolve/main/vsr_trlrs2lrs3vox2avsp_base.pth"
VSR_MD5_PREFIX = "49f77"
AV_URL = ("https://huggingface.co/nguyenvulebinh/auto_avsr_av_trlrwlrs2lrs3vox2avsp_base/"
          "resolve/main/model.safetensors")
AV_MD5_PREFIX = "69b75"
CNVSRC_REPO = "https://github.com/DataoceanAI/CNVSRC2023Baseline.git"
CNVSRC_COMMIT = "91f85db4dcb8f7036d662e1538ce7c8a9c8a7804"
ZH_VSR_URL = ("https://huggingface.co/DataoceanAI/CNVSRC2023Baseline/resolve/main/"
              "model_avg_last5_cncvs_cnvsrc-multi.pth")
ZH_VSR_SHA256 = "2bb457b96935efb8505c2386e64f61f1f55293d70de311a61fd35210a5ecfd85"
ASD_URL = "https://github.com/Junhua-Liao/Light-ASD/raw/main/weight/pretrain_AVA_CVPR.model"
ASD_SHA256 = "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
VV_REPO = "https://github.com/facebookresearch/VisualVoice.git"
VV_COMMIT = "e57e126"
VV_BASE = "http://dl.fbaipublicfiles.com/VisualVoice/av-speech-separation-model/"
VV_WEIGHTS = {
    "facial_best.pth": "0bb7c3b6bc3d5e42e6d279e237010113039a9321c03503f79a42e6a2b41630f1",
    "lipreading_best.pth": "651299b894190a5c59592a3ccf91513878117805a3051214fbf12f4f2b6a304e",
    "unet_best.pth": "bac6d0420d53aecbac5d31ad718a2b26362b49e8a106dd73a245fc3a523be391",
}


def curl_command() -> str:
    for name in ("curl", "curl.exe"):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("error: curl is not installed. Windows 10 and later include curl.exe.")


def fetch(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}\n         -> {dest}")
    subprocess.run([curl_command(), "-fL", "-C", "-", "--retry", "20", "--retry-delay", "10", "-o", str(tmp), url],
                   check=True)
    tmp.rename(dest)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-lips", action="store_true")
    ap.add_argument("--whisper", default="small",
                    help="Whisper size to cache (default small). large-v3-turbo comes from mobiuslabsgmbh.")
    ap.add_argument("--av", action="store_true",
                    help="also download the optional audio-visual weights")
    ap.add_argument("--usr2", action="store_true",
                    help="clone USR 2.0 and check for the Huge checkpoint")
    ap.add_argument("--avhubert", action="store_true",
                    help="clone AV-HuBERT and check for the Large noise checkpoint")
    args = ap.parse_args()

    # Hugging Face models (Whisper, alignment, voiceprints) into the local cache,
    # so clearwhisper.py can run with no Internet access afterwards.
    from huggingface_hub import snapshot_download
    whisper_repo = {
        "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    }.get(args.whisper, f"Systran/faster-whisper-{args.whisper}")
    for repo in [whisper_repo, "facebook/wav2vec2-base-960h",
                 "facebook/nllb-200-distilled-600M"]:
        print(f"caching {repo}")
        snapshot_download(repo)
    sys.path.insert(0, str(ROOT))
    from speechbrain.inference.speaker import EncoderClassifier
    EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                   savedir=str(ROOT / "models/hf/spkrec-ecapa-voxceleb"),
                                   run_opts={"device": "cpu"})

    lm = ROOT / "models/mediapipe/face_landmarker.task"
    if not lm.exists():
        fetch(LANDMARKER_URL, lm)
    asd = ROOT / "models/light_asd/pretrain_AVA_CVPR.model"
    if not asd.exists():
        fetch(ASD_URL, asd)
    digest = hashlib.sha256(asd.read_bytes()).hexdigest()
    if digest != ASD_SHA256:
        asd.rename(asd.with_suffix(".bad"))
        sys.exit(f"Light-ASD weights checksum {digest} doesn't match {ASD_SHA256}; "
                 f"moved aside to {asd.with_suffix('.bad')}")
    print(f"ok: Light-ASD weights sha256 {digest}")
    yunet = ROOT / "models/yunet/face_detection_yunet_2023mar.onnx"
    if not yunet.exists():
        fetch(YUNET_URL, yunet)
    digest = hashlib.sha256(yunet.read_bytes()).hexdigest()
    if digest != YUNET_SHA256:
        yunet.rename(yunet.with_suffix(".bad"))
        sys.exit(f"YuNet weights checksum {digest} doesn't match {YUNET_SHA256}; "
                 f"moved aside to {yunet.with_suffix('.bad')}")
    print(f"ok: YuNet weights sha256 {digest}")
    vv = ROOT / "third_party/VisualVoice"
    if not vv.exists():
        subprocess.run(["git", "clone", "-q", VV_REPO, str(vv)], check=True)
        subprocess.run(["git", "-C", str(vv), "checkout", "-q", VV_COMMIT], check=True)
    for name, expect in VV_WEIGHTS.items():
        dest = ROOT / "models/visualvoice" / name
        if not dest.exists():
            fetch(VV_BASE + name, dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest != expect:
            dest.rename(dest.with_suffix(".bad"))
            sys.exit(f"VisualVoice {name} checksum {digest} doesn't match {expect}; moved aside")
    print("ok: VisualVoice weights")
    if args.no_lips:
        return

    repo = ROOT / "third_party/auto_avsr"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", AUTO_AVSR_REPO, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", AUTO_AVSR_COMMIT], check=True)
    mean_face = ROOT / "models/auto_avsr/20words_mean_face.npy"
    if not mean_face.exists():
        mean_face.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(repo / "preparation/detectors/mediapipe/20words_mean_face.npy", mean_face)
    w = ROOT / "models/auto_avsr/vsr_trlrs2lrs3vox2avsp_base.pth"
    if not w.exists():
        fetch(VSR_URL, w)
    digest = md5(w)
    if not digest.startswith(VSR_MD5_PREFIX):
        w.rename(w.with_suffix(".bad"))
        sys.exit(f"lip-reading weights checksum {digest} doesn't match published prefix {VSR_MD5_PREFIX}; "
                 f"moved aside to {w.with_suffix('.bad')}")
    print(f"ok: lip-reading weights md5 {digest}")

    if args.av:
        av = ROOT / "models/auto_avsr/auto_avsr_av.safetensors"
        if not av.exists():
            fetch(AV_URL, av)
        digest = md5(av)
        if not digest.startswith(AV_MD5_PREFIX):
            av.rename(av.with_suffix(".bad"))
            sys.exit(f"audio-visual weights checksum {digest} doesn't match {AV_MD5_PREFIX}; "
                     f"moved aside to {av.with_suffix('.bad')}")
        print(f"ok: audio-visual weights md5 {digest}")

    zh_repo = ROOT / "third_party/cnvsrc"
    if not zh_repo.exists():
        subprocess.run(["git", "clone", "-q", CNVSRC_REPO, str(zh_repo)], check=True)
        subprocess.run(["git", "-C", str(zh_repo), "checkout", "-q", CNVSRC_COMMIT], check=True)
    zh_w = ROOT / "models/cnvsrc/model_avg_last5_cncvs_cnvsrc-multi.pth"
    if not zh_w.exists():
        fetch(ZH_VSR_URL, zh_w)
    zh_digest = hashlib.sha256(zh_w.read_bytes()).hexdigest()
    if zh_digest != ZH_VSR_SHA256:
        zh_w.rename(zh_w.with_suffix(".bad"))
        sys.exit(f"Chinese lip-reading weights checksum {zh_digest} doesn't match {ZH_VSR_SHA256}; "
                 f"moved aside to {zh_w.with_suffix('.bad')}")
    print(f"ok: Chinese lip-reading weights sha256 {zh_digest}")

    if args.usr2:
        repo = ROOT / "third_party/usr2"
        if not repo.exists():
            subprocess.run(["git", "clone", "-q", "https://github.com/ahaliassos/usr2.git", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin", "e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129"], check=True)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129"], check=True)
        weights = ROOT / "models/usr2/huge_high_resource_lrs2lrs3vox2avsp.pth"
        if not weights.is_file():
            sys.exit(f"USR 2.0 Huge checkpoint is missing: {weights}")
        print(f"ok: USR 2.0 Huge weights {weights.stat().st_size} bytes")

    if args.avhubert:
        repo = ROOT / "third_party/av_hubert"
        if not repo.exists():
            subprocess.run(["git", "clone", "-q", "https://github.com/facebookresearch/av_hubert.git", str(repo)], check=True)
        weights = ROOT / "models/avhubert/large_noise_pt_noise_ft_433h.pt"
        if not weights.is_file():
            sys.exit(f"AV-HuBERT checkpoint is missing: {weights}")
        print(f"ok: AV-HuBERT weights {weights.stat().st_size} bytes")


if __name__ == "__main__":
    main()
