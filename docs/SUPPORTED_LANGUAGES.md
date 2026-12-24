# Supported languages

ClearWhisper transcribes the languages below. English, Spanish, Russian, Chinese, French, Arabic, Hindi, South Korean, and Japanese use the Whisper `small` model already in the program. North Korean uses that same Korean setting, because no public North Korean speech model was found. The other added languages download a separate model the first time that language is chosen. That first run needs `--online`. After the model is in `models/lang/`, the same language runs offline. The transcript is the language that was spoken. When translation is on, ClearWhisper also writes an English line from that transcript. Spanish, Russian, Chinese, French, Arabic, Hindi, Korean, Japanese, Lhasa Tibetan, Dzongkha, and Khalkha Mongolian use a translator that matches the transcript. Amdo, Kham, and Shigatse are translated with the Standard Tibetan translator. Chakhar is written in Cyrillic, so it uses the Mongolian translator. Manipuri, Balti, Ladakhi, Sherpa, Buryat, and Kalmyk stay in their own script, because no translator in this program matches the transcript those recognizers write. Advanced can turn translation off.

| Language | Code | Where to set it |
|---|---|---|
| English | `en` | Menu, or `--language en` |
| Spanish | `es` | Menu, or `--language es` |
| Russian | `ru` | Menu, or `--language ru` |
| Chinese | `zh` | Menu, or `--language zh` |
| French | `fr` | Menu, or `--language fr` |
| Arabic | `ar` | Menu, or `--language ar` |
| Hindi | `hi` | Menu, or `--language hi` |
| South Korean | `ko` | Menu, or `--language ko` |
| North Korean | `kp` | Menu, or `--language kp` |
| Japanese | `ja` | Menu, or `--language ja` |
| Manipuri | `mni` | Menu, or `--language mni` |
| Tibetan, Lhasa | `bo` | Menu, or `--language bo` |
| Tibetan, Amdo | `adx` | Menu, or `--language adx` |
| Tibetan, Kham | `khg` | Menu, or `--language khg` |
| Tibetan, Shigatse | `sgs` | Menu, or `--language sgs` |
| Balti | `bft` | Menu, or `--language bft` |
| Dzongkha | `dzo` | Menu, or `--language dzo` |
| Ladakhi | `lbj` | Menu, or `--language lbj` |
| Sherpa | `xsr` | Menu, or `--language xsr` |
| Mongolian, Khalkha | `mn` | Menu, or `--language mn` |
| Mongolian, Chakhar | `mvf` | Menu, or `--language mvf` |
| Buryat | `bxr` | Menu, or `--language bxr` |
| Kalmyk | `xal` | Menu, or `--language xal` |

The review window menu groups the languages: the ones already on the shipped model, Korean and Japanese, Manipuri, Tibetan, the languages near Tibet, and the Mongolian languages. It also has **Detect automatically**. Automatic detection uses the shipped Whisper model, so it will not choose Manipuri, the Tibetan dialects, Balti, Dzongkha, Ladakhi, Sherpa, Khalkha, Chakhar, Buryat, or Kalmyk. Pick those languages in the menu. The command line detects the language when `--language` is left off. Changing the menu re-transcribes the file that is already open. `--language` still sets the menu when the window starts.

Lip reading runs for English and Chinese. Read lips stays off for every other language. Chinese lip words go in the Lips row. The transcript keeps the words from the sound, because the Chinese lip reader is often wrong on ordinary footage. The fitted confidence file was trained on English clips, so a run in another language keeps the recognizer's own word probability and prints a note that the English scores are not used. Word times for those languages stay the recognizer's own times. The English forced aligner does not run.

Manipuri is written in Meitei Mayek. Bishnupriya Manipuri is not offered. The speech paper found for it recognizes 28 isolated words, and there is no continuous model. Zangskari is not offered. The work found for it does not publish a recognizer that this program can run. Kham Tibetan is offered, and the published checkpoint's own test score is weak. Dzongkha, Ladakhi, Sherpa, and Chakhar use the MMS model, which is CC-BY-NC 4.0. Chakhar uses the MMS Mongolian adapter, which writes Cyrillic, because no Chakhar checkpoint could be run. The Buryat model writes the phonetic spelling from its training set. Kalmyk's published model card reports about 50% words wrong. The Dzongkha checkpoint that returned only blank output is not used.

The seven-language FLEURS scores are in `LANGUAGE_PACKS.md`.
