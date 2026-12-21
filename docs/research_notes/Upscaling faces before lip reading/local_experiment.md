# Local experiment on ClearWhisper's own footage (2026-12-19)

Not from the literature: measured in this project, on one clip, by the coordinator. Treat as a single data point.

## Setup

- Clip: `data/candidates/conference_two_people/no_audio/IS1006a_R_05.mp4` (AMI corpus meeting IS1006a, side camera "R", 352x288, 25 fps, 74 s, two men seated at a table, no sound track). Reference: the AMI human transcript; speaker D (the left person) says 100 words in this clip.
- Pipeline: ClearWhisper as it stands. MediaPipe Face Landmarker (VIDEO mode, up to 4 faces, confidence thresholds 0.4) for tracking; Auto-AVSR `vsr_trlrs2lrs3vox2avsp_base` for lip reading (96x96 grey mouth crops, 25 fps).
- Enlargement: plain interpolation only (OpenCV bicubic, and Lanczos in experiment 1). **No learned super-resolution model was tested.**
- "Seen" = share of the clip's frames in which the tracker returned that face. Face width = median width of the landmark bounding box, in original-video pixels.
- WER = word error rate of the lip-read words against speaker D's reference words (edit distance / reference length). It exceeds 1.0 when the lip reader outputs more wrong words than the reference has words; the lip reader runs over the whole clip including stretches where the person is silent, so values above 1 mean "essentially unrelated text", not a precise score.

## Experiment 1: enlarge the whole frame, then track and lip-read

| Enlargement | Left face seen | Right face seen | Median face width |
|---|---|---|---|
| none (352x288) | 0% | 5% | 28-35 px |
| 2x bicubic | 0% | 5% | 32-35 px |
| 2x Lanczos | 0% | 4% | 31-34 px |
| 3x bicubic | 1% | 4% | 32-33 px |
| 3x Lanczos | 1% | 4% | 28-33 px |
| 4x bicubic | 1% | 3% | 31-33 px |
| 4x Lanczos | 1% | 2% | 30-32 px |

Enlarging the whole frame did nothing for tracking. This matches the documentation finding in `small_faces_and_practical_options.md`: MediaPipe resizes whatever image it is given down to its detector's small fixed input, so a face that is a small share of the frame stays a small share.

## Experiment 2: crop a 130x130 region around one person (head and shoulders), then enlarge, then track and lip-read

| Person | Enlargement of the crop | Face seen | Lip-read words | WER vs speaker D |
|---|---|---|---|---|
| Left (speaker D) | none (130x130) | 56% | 164 | 1.41 |
| Left | 2x bicubic | 43% | 153 | 1.39 |
| Left | 3x bicubic | 43% | 153 | 1.39 |
| Left | 4x bicubic | 44% | 153 | 1.34 |
| Right | none | 48% | 196 | (not speaker D) |
| Right | 2x bicubic | 48% | 211 | |
| Right | 3x bicubic | 49% | 197 | |
| Right | 4x bicubic | 49% | 206 | |

- **Cropping is what helps tracking**: face seen rose from 0-5% to 43-56% with no enlargement at all. Enlarging the crop afterwards changed nothing (as expected, for the same reason as experiment 1).
- **Lip reading stayed useless** at this face size (27-29 px wide) even once the face was tracked: WER 1.3-1.4, i.e. unrelated text.

## Comparison: the same person, same minute, on his close-up camera

`data/candidates/male_stubble_curly_hair/no_audio/IS1006a_Closeup4_05.mp4` (same 352x288 format, but his face is about 70 px wide): face seen 99%, 100 words lip-read, WER 0.67 against the same reference.

So on this footage: about 70 px face -> roughly one word in three right; about 28 px face -> nothing usable. The pipeline already enlarges a small mouth to 96x96 by interpolation when it makes the mouth crop, so interpolation-based enlargement was already being applied in every row above.

## Limits of this experiment

- One clip, two faces, one meeting room. No confidence intervals.
- Only interpolation was tested. Whether a learned (fidelity-oriented or generative) upscaler would move the 28 px result is untested here.
- The crop region was fixed for the whole clip (the people stay seated).
- The right-hand person turns his head down and sideways for parts of the clip, which also limits tracking.
- The tracker's 43-56% coverage after cropping is still poor; a detector built for small faces was not tried.
