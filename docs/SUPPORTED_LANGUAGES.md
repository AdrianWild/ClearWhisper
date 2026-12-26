# Supported languages

ClearWhisper transcribes the languages below. The transcript stays in the language that was spoken. When translation is on, an English line is written from that transcript for the languages whose script the translator can read.

English, Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, and Japanese use the Whisper `small` model already in the program. North Korean uses that same Korean setting, because no public North Korean speech model was found. The other languages download a separate model the first time that language is chosen. That first run needs `--online`. After the model is in `models/lang/`, the same language runs offline.

## Codes and menu

The review window menu groups the languages: the ones already on the shipped model, Korean and Japanese, Manipuri, Tibetan, the languages near Tibet, and the Mongolian languages. It also has **Detect automatically**. Automatic detection uses the shipped Whisper model, so it will not choose Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, or Kalmyk. Pick those languages in the menu. The command line detects the language when `--language` is left off. Changing the menu re-transcribes the file that is already open. `--language` still sets the menu when the window starts.

| Language | Code | Model | Where to set it |
|---|---|---|---|
| English | `en` | Whisper `small` | Menu, or `--language en` |
| Spanish | `es` | Whisper `small` | Menu, or `--language es` |
| Russian | `ru` | Whisper `small` | Menu, or `--language ru` |
| Chinese | `zh` | Whisper `small` | Menu, or `--language zh` |
| French | `fr` | Whisper `small` | Menu, or `--language fr` |
| Arabic | `ar` | Whisper `small` | Menu, or `--language ar` |
| Hindi | `hi` | Whisper `small` | Menu, or `--language hi` |
| South Korean | `ko` | Whisper `small` | Menu, or `--language ko` |
| North Korean | `kp` | Whisper `small`, Korean setting | Menu, or `--language kp` |
| Japanese | `ja` | Whisper `small` | Menu, or `--language ja` |
| Manipuri | `mni` | MeiteiLon STT, Meitei Mayek | Menu, or `--language mni` |
| Tibetan, Lhasa | `bo` | Tibetan Whisper small | Menu, or `--language bo` |
| Tibetan, Amdo | `adx` | Tibetan Whisper small | Menu, or `--language adx` |
| Tibetan, Kham | `khg` | Tibetan Whisper small | Menu, or `--language khg` |
| Tibetan, Shigatse | `sgs` | Tibetan Whisper small | Menu, or `--language sgs` |
| Balti | `bft` | Balti Whisper small | Menu, or `--language bft` |
| Dzongkha | `dzo` | MMS | Menu, or `--language dzo` |
| Ladakhi | `lbj` | MMS | Menu, or `--language lbj` |
| Sherpa | `xsr` | MMS | Menu, or `--language xsr` |
| Mongolian, Khalkha | `mn` | Whisper small fine-tune | Menu, or `--language mn` |
| Mongolian, Chakhar | `mvf` | MMS Mongolian, Cyrillic | Menu, or `--language mvf` |
| Buryat | `bxr` | Wav2Vec2 | Menu, or `--language bxr` |
| Kalmyk | `xal` | Wav2Vec2 | Menu, or `--language xal` |

```sh
.venv/bin/python clearwhisper.py talk.wav --language es --lips off
.venv/bin/python clearwhisper_ui.py talk.wav --language hi
.venv/bin/python clearwhisper.py talk.wav --language ko --lips off
.venv/bin/python clearwhisper.py talk.wav --language mni --lips off --online
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`.

## Translation, lip reading, and confidence

Spanish, Russian, Chinese, French, Arabic, Hindi, Korean, Japanese, Lhasa Tibetan, Dzongkha, and Khalkha Mongolian use a translator that matches the transcript. Amdo, Kham, and Shigatse are translated with the Standard Tibetan translator. Chakhar is written in Cyrillic, so it uses the Mongolian translator. Manipuri, Balti, Ladakhi, Sherpa, Buryat, and Kalmyk stay in their own script, because no translator in this program matches the transcript those recognizers write. Advanced can turn translation off.

Lip reading runs for English and Chinese. Read lips stays off for every other language. Chinese lip words go in the Lips row. The transcript keeps the words from the sound, because the Chinese lip reader is often wrong on ordinary footage. The fitted confidence file was trained on English clips, so a run in another language keeps the recognizer's own word probability and prints a note that the English scores are not used. Word times for those languages stay the recognizer's own times. The English forced aligner does not run.

## Notes on particular languages

Manipuri is written in Meitei Mayek. Bishnupriya Manipuri is not offered. The speech paper found for it recognizes 28 isolated words, and there is no continuous model. Zangskari is not offered. The work found for it does not publish a recognizer that this program can run.

Kham Tibetan is offered, and the published checkpoint's own test score is weak. Dzongkha, Ladakhi, Sherpa, and Chakhar use the MMS model, which is CC-BY-NC 4.0. Chakhar uses the MMS Mongolian adapter, which writes Cyrillic, because no Chakhar checkpoint could be run. The Buryat model writes the phonetic spelling from its training set. Kalmyk's published model card reports about 50% words wrong. The Dzongkha checkpoint that returned only blank output is not used.

## FLEURS scores

The scores below are the check of English, Spanish, Russian, Chinese, French, Arabic, and Hindi. Lip reading was off. The first French check scored French's own first 40 FLEURS sentences: 25.0% words wrong. That table is `docs/checks/french_pack_check.txt`.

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

These percentages are the FLEURS read-speech check. FLEURS is read speech, one speaker, short sentences. Hindi on this model is not ready to sell as a language. Arabic needs a closer look before it is sold. The other Indian languages were not scored here. FLEURS has no Indian English test split, so Indian English was not scored. Korean, Japanese, and the other added languages were not part of that 40-sentence table.

The command for the seven-language check is `tools/eval_language.py --all`. The first French check is `tools/eval_french.py`. The FLEURS files stay in `data/raw/` and stay out of git. Source, licence, and citation are in `docs/DATA_SOURCES.md`.
