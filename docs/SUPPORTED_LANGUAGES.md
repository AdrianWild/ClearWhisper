# Supported languages

ClearWhisper transcribes the languages below. The transcript stays in the language that was spoken. When translation is on, an English line is written from that transcript for the languages whose script the translator can read.

The recorded scores are in `docs/ASSESSMENT_TEMPLATE.md`. The clip lists are in `docs/checks/`.

English, Spanish, Russian, Chinese, French, South Korean, and Japanese use the Whisper `small` model already in the program. North Korean uses that same Korean setting, because no public North Korean speech model was found. Arabic uses Whisper `large-v3-turbo` when the speech model is left at the default. A larger size chosen in Advanced is kept. Hindi downloads the Vaani Whisper model the first time Hindi is chosen. The other languages download a separate model the first time that language is chosen. That first run needs `--online`. After the model is cached, the same language runs offline.

## Codes and menu

The review window menu groups the languages: the ones on Whisper, Hindi, Korean and Japanese, Manipuri, Tibetan, the languages near Tibet, and the Mongolian languages. It also has **Detect automatically**. Automatic detection uses Whisper `small`, so it will not choose Hindi, Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, or Kalmyk. Detected Arabic is also read by Whisper `small`. Pick Hindi or Arabic in the menu to use those language models. The command line detects the language when `--language` is left off. Changing the menu re-transcribes the file that is already open. `--language` still sets the menu when the window starts.

| Language | Code | Model | Where to set it |
|---|---|---|---|
| English | `en` | Whisper `small` | Menu, or `--language en` |
| Spanish | `es` | Whisper `small` | Menu, or `--language es` |
| Russian | `ru` | Whisper `small` | Menu, or `--language ru` |
| Chinese | `zh` | Whisper `small` | Menu, or `--language zh` |
| French | `fr` | Whisper `small` | Menu, or `--language fr` |
| Arabic | `ar` | Whisper `large-v3-turbo`, unless Advanced chooses another size | Menu, or `--language ar` |
| Hindi | `hi` | Vaani Whisper | Menu, or `--language hi` |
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

Translation into English is written from the sound transcript. A video and a sound-only file use that same English line. Lip words stay in the spoken language. English needs no translation line.

These languages get an English line: Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, North Korean, Japanese, Lhasa, Amdo, Kham, and Shigatse Tibetan, Dzongkha, and Khalkha and Chakhar Mongolian. Chinese is translated as Simplified Chinese. Amdo, Kham, and Shigatse use the Standard Tibetan translator. Chakhar is written in Cyrillic, so it uses the Mongolian translator. North Korean uses the Korean translator. Manipuri, Balti, Ladakhi, Sherpa, Buryat, and Kalmyk stay in the spoken script, because no translator in this program matches the transcript those recognizers write. Advanced can turn translation off. Help in the review window lists the same languages.

Lip reading runs for English, Spanish, French, Arabic, and Chinese. Read lips stays off for every other language. Spanish, French, Arabic, and Chinese can also show the English line. That line is written from the sound transcript. Spanish, French, Arabic, and Chinese lip words go in the Lips row. The transcript keeps the words from the sound, because those lip readers can be wrong on ordinary footage. The fitted confidence file was trained on English clips, so a run in another language keeps the recognizer's own word probability and prints a note that the English scores are not used. Word times for those languages stay the recognizer's own times. The English forced aligner does not run.

## Notes on particular languages

Manipuri is written in Meitei Mayek. Bishnupriya Manipuri is not offered. The speech paper found for it recognizes 28 isolated words, and there is no continuous model. Zangskari is not offered. The work found for it does not publish a recognizer that this program can run.

Kham Tibetan is offered, and the published checkpoint's own test score is weak. Dzongkha, Ladakhi, Sherpa, and Chakhar use the MMS model, which is CC-BY-NC 4.0. Chakhar uses the MMS Mongolian adapter, which writes Cyrillic, because no Chakhar checkpoint could be run. The Buryat model writes the phonetic spelling from its training set. Kalmyk's published model card reports about 50% words wrong. The Dzongkha checkpoint that returned only blank output is not used.

The Tibetan, Balti, and Khalkha fine-tunes read with temperature 0. A transcript that repeats is read once more with the usual fallback. Those fine-tunes may write up to the rest of the 448-token window. The shipped Whisper model keeps the usual shorter limit.

## Scores

The language scores, including the later country languages, are in `docs/ASSESSMENT_TEMPLATE.md`. Lower words wrong, syllables wrong, or characters wrong is better. FLEURS checks use the first 40 sentences of that language's test split. Those clips are read speech, one speaker, short sentences. They are not the AMI meeting numbers.

Source, licence, and citation for FLEURS are in `docs/FOOTAGE.md`. The FLEURS files stay in `data/raw/` and stay out of git.
