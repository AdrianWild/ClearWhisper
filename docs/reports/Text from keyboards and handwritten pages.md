# Text from keyboards and handwritten pages

Read on 20 December 2026. None of this is in the program. The review window still reads speech and lips. It does not read a keyboard, and it does not read a page.

The earlier ClearWhisper notes mention two keyboard channels only: Kamkar's DEF CON 32 laser microphone into Keytap3, and GAZEploit (CCS 2024), which recovers typed text from a VR avatar's gaze. Neither uses the camera and microphone this program already has. No earlier note in the repository covered handwriting.

## Worth a later version

These read text that is already visible in the picture. That is the piece that fits ClearWhisper: a slide, a sign, a typed page, or a handwritten page held up to the camera.

| Paper | What it would add | The paper's number | Why it is not in yet |
|---|---|---|---|
| Li et al., TrOCR, AAAI 2023. [arXiv 2109.10282](https://arxiv.org/abs/2109.10282) | Read one handwritten line | Case-sensitive character error on scanned IAM lines: 4.22% small, 3.42% base, 2.89% large. | Those scores are clean line crops. A page in a video frame still has to be found and cut into lines. |
| Lee, Chung, and Lee, GNHK, ICDAR 2021 | Camera photos of English handwriting | Word finding F-measure about 0.86. On already-cropped words, 86.1% character accuracy and 50.2% whole-word accuracy. | Photographed notes are much harder than a flat scan. Half the words were wrong in that baseline. |
| ICDAR 2021 Scene Video Text Spotting. [arXiv 2107.11919](https://arxiv.org/abs/2107.11919) | Find and read printed text through a clip | Finding text in a frame can exceed 0.8 F-score. Tracking and reading it through the clip mostly stays below 0.55. | A steady, large text region is the usable case. Small signs in every frame are not. |
| PaddleOCR English PP-OCRv5 mobile recogniser | Offline printed-text reader on a CPU | Listed line accuracy 85.25%, model size 7.5 MB. | Printed text only. Handwriting still needs a handwriting model. |

Pencil is a contrast problem. No peer-reviewed paper found here scores pencil separately from pen. Faint graphite is harder to see than ink. A page that is small, blurred, or written in light pencil should be marked unread.

If this is built, the words belong on their own Text row, timed to the frames where the text is visible, with their own confidence. They should not be folded into the spoken transcript.

## Left out

These recover what someone typed or wrote when the text itself is not in the recording.

| Paper | What it does | The paper's number | Why it stays out |
|---|---|---|---|
| Zhang et al., Robust keystroke transcription from the acoustic side-channel, ACSAC 2019. [doi 10.1145/3359789.3359816](https://doi.org/10.1145/3359789.3359816) | Typed text from keyboard sound | Character error 7.41% for a known typist and 15.41% for an unknown typist, on close recordings. | Needs a nearby microphone and a learned keyboard. ClearWhisper's footage is speech. |
| Yang et al., Towards a General Video-based Keystroke Inference Attack, USENIX Security 2023 | Typed text from a camera on the hands | At about 0.8 m, character error 1.1% and word error 6.0%. Across 16 people, mean character error 6.8% and word error 20.7%. | Both hands have to stay visible for a long typing session. The meeting cameras in this project are on faces. |
| Du et al., WordRecorder, IEEE INFOCOM 2018 | Words from the sound of a pen | 81% word accuracy for a trained writer and 75% for an untrained writer, with a smartwatch microphone on the writing wrist. | Ordinary room audio of a pencil is a weaker signal than the page. |
| Schrapel and Stadler, Pentelligence, CHI 2018. [doi 10.1145/3173574.3173705](https://doi.org/10.1145/3173574.3173705) | Digits from pen motion plus writing sound | 78.4% across writers, and 98.3% after retraining for one writer. | Needs a special pen with a motion sensor. |
| Kamkar, Optical Espionage, DEF CON 32, 2024 | Keystrokes from a laser microphone, then Keytap3 | No published accuracy in the talk notes already in this repository. | Needs a laser aimed at the laptop or the window. |
| Wang et al., GAZEploit, CCS 2024. [doi 10.1145/3658644.3690285](https://doi.org/10.1145/3658644.3690285) | Typed text from a VR avatar's gaze | See `docs/research_notes/security_conferences_academic.md`. | Needs a VR or mixed-reality avatar, not an ordinary camera. |
