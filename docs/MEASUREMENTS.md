# Measurements

The measured tables are in `docs/checks/`. The language and model scores are in `docs/ASSESSMENT_TEMPLATE.md`. This note says which check belongs to which result, and how those pieces connect.

## How a score is recorded

1. The question is whether a language or model can write words, and how wrong those words are. Video means video with sound. Video / No Audio means lip reading. Audio only means speech.
2. Country languages use the first 40 FLEURS sentences. English lip readers and speech models use GRID and AMI. A lip-reading clip is skipped when the face is visible in less than half the frames.
3. A language check writes `docs/checks/<language>_pack_check.txt`. That file is the clip list and the error count.
4. After the clip sum is checked, the result goes into Language to Model Scores in `docs/ASSESSMENT_TEMPLATE.md`. A language row becomes scored yes only when every category that is not `na` has a score. The weight matrix uses the same rule.
5. `docs/SUPPORTED_LANGUAGES.md` lists what ClearWhisper ships. That list is smaller than the languages on the assessment sheet.
6. `docs/FOOTAGE.md` says which clips and weight files were used.
7. `docs/PAPERS.md` and the two rating notes hold published paper numbers. Those numbers are not ClearWhisper scores until the model is run on these clips.
8. A downloaded weight stays until every condition it can run has a score, or a written reason it cannot run.

A paper rating, a shipped language, and a scored language are three different facts.

## Sound

| Result | Check |
|---|---|
| Raw Whisper confidence on synthetic speech | `docs/checks/confidence_check_synthetic.txt` |
| Real-meeting baseline, confidence and timing | `docs/checks/baseline_real_confidence.txt`, `docs/checks/baseline_real_timing.txt` |
| GRID confidence and timing | `docs/checks/confidence_grid_small.txt`, `docs/checks/timing_grid_small.txt` |
| Fitted sound confidence | `docs/checks/confidence_model_small.txt` |
| English word timing after alignment | `docs/checks/timing_real_aligned.txt` |
| Quality gate | `docs/checks/quality_gate_small.txt` |
| Denoising before Whisper | `docs/checks/enhancement_small.txt` |
| Equalizer and real background noise | `docs/checks/eq_noise_check.txt`, `docs/checks/eq_noise_check_0db.txt` |
| Reference cancel of music or a noise recording | `docs/checks/reference_cancel_check.txt` |

Denoising stays off for transcription. The high-pass stays out of the default path.

## Picture, lips, and speakers

| Result | Check |
|---|---|
| Face finding | `docs/checks/faces_check.txt`, `docs/checks/face_pipeline_check.txt` |
| Lip reading | `docs/checks/lipreading_check.txt`, `docs/checks/visper_lips_check.txt` |
| Sound and lips together | `docs/checks/fusion_check.txt` |
| Speaker labels | `docs/checks/speakers_check.txt` |
| Face linked to a voice | `docs/checks/asd_check.txt` |
| One voice kept from a mixture | `docs/checks/separation_check.txt` |
| Alternate words | `docs/checks/nbest_check.txt`, `docs/checks/nbest_choice.txt` |

## Languages

The seven-language shared FLEURS check is `docs/checks/language_pack_check.txt`. The first French check is `docs/checks/french_pack_check.txt`. Weights that were scored and left unused are in `docs/checks/weight_assessment.txt` and `docs/checks/new_language_assessment.txt`.

Each later language has its own pack check in `docs/checks/`. The recorded score for every language and model is the Language to Model Scores table in `docs/ASSESSMENT_TEMPLATE.md`.
