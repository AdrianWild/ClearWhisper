# Language packs

The scores below are the check of English, Spanish, Russian, Chinese, French, Arabic, and Hindi. Lip reading was off. The language list, the grouped menu, and the model notes are in `SUPPORTED_LANGUAGES.md`.

The first French check scored French's own first 40 FLEURS sentences: 25.0% words wrong. That table is `docs/checks/french_pack_check.txt`.

The later check scored the same 40 sentence IDs in each language. Those clips are read speech. The check ran on Linux with one CPU thread, and the language was set to the clip language. Words wrong keeps the letters of that language. Chinese is scored by character, after Traditional characters are converted to Simplified, because Whisper often wrote Traditional characters and the FLEURS reference is Simplified. A digit and a spoken number are counted as different words. Summary: `docs/checks/language_pack_check.txt`.

| Language | Score | Clips at or under 10% | What the check showed |
|---|---|---|---|
| English | 5.4% words wrong (46 of 852) | 31 of 40 | Close to the Spanish score on the same sentences. |
| Spanish | 5.5% words wrong (57 of 1030) | 33 of 40 | Most clips stayed close to the reference. |
| Russian | 8.9% words wrong (71 of 801) | 26 of 40 | Names and a few endings were the usual misses. |
| Chinese | 9.0% characters wrong (137 of 1525) | 22 of 40 | Before the Simplified conversion the same clips were 23.4% characters wrong. |
| French | 20.1% words wrong (206 of 1026) | 11 of 40 | Higher than English, Spanish, Russian, and Chinese on these sentences. |
| Arabic | 35.3% words wrong (269 of 762) | 3 of 40 | One clip came back as `اوووووووووو` and missed all 33 words. The middle clip was 33.3%. |
| Hindi | 56.4% words wrong (582 of 1032) | 0 of 40 | No clip was at or under 10%. On the worst clips the output stayed in Devanagari and was not the spoken sentence. |

These percentages are the FLEURS read-speech check. FLEURS is read speech, one speaker, short sentences. Hindi on this model is not ready to sell as a pack. Arabic needs a closer look before it is sold. The other Indian languages were not scored here. FLEURS has no Indian English test split, so Indian English was not scored. Korean, Japanese, and the other added languages were not part of that 40-sentence table.

```sh
.venv/bin/python clearwhisper.py talk.wav --language es --lips off
.venv/bin/python clearwhisper_ui.py talk.wav --language hi
.venv/bin/python clearwhisper.py talk.wav --language ko --lips off
.venv/bin/python clearwhisper.py talk.wav --language mni --lips off
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`. The command for the seven-language check is `tools/eval_language.py --all`. The first French check is `tools/eval_french.py`. The FLEURS files stay in `data/raw/` and stay out of git. Source, licence, and citation are in `docs/DATA_SOURCES.md`.
