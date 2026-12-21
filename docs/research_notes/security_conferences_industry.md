# Industry and hacker security conference talks: recovering speech or text from video and other non-microphone signals

*Research date: 2026-12-16. Scope: Black Hat (USA/EU/Asia), DEF CON (main and villages), CCC congresses and camps, RSAC, HITB, SecTor, Ekoparty, BruCON/44CON, BSides, EMF and similar events, 2014 to December 2026.*

## Summary

- **Most of the work comes from one lab.** Ben Nassi's Ben-Gurion University group presented Lamphone at Black Hat USA 2020, an electro-optical talk at HITB+CyberWeek 2021, The Little Seal Bug at Black Hat Asia 2022 and Video-Based Cryptanalysis at DEF CON 31 in 2023. Together these make up most of the industry-conference material on passive optical speech recovery. The common pipeline is a photodiode behind a telescope, a 16-bit ADC, band-stop and high-pass filtering, then equalisation. Results were checked with Google Speech-to-Text and Shazam. The slides themselves name deep-learning denoising as the next improvement, and that step is the one ClearWhisper would supply.
- **Sensor side channels have been at Black Hat since 2014.** Gyrophone (Black Hat Europe 2014) recognised digits from a phone gyroscope sampled at no more than 200 Hz: 65% speaker-dependent, up to 26% speaker-independent, 77% with two phones. It is the reference point for "low-rate signal → constrained-vocabulary ASR".
- **Laser microphones come up in hacker talks, but with little published detail.** Wixey (DEF CON 25, 44CON and BruCON 2017) and Kamkar (DEF CON 32, 2024) are the main examples. Kamkar's pipeline was laser mic → iZotope RX denoising → Keytap3 (keystrokes to text). That is a working example of off-the-shelf AI audio enhancement applied to a side-channel signal.
- **Lip reading has almost no presence at these conferences.** The only talk I could verify is "Clairvoyance: concurrent lip-reading for the smart masses" (Kenya and Takahiro Yoshimura, DEF CON 27 AI Village, 2019). It is a multi-face, LipNet-based CLI with GRID-vocabulary output (e.g. "bin re at z four now"). I found no Black Hat, CCC (30C3–39C3), RSAC, HITB or BSides talk on lip reading, CCTV or drone visual speech recognition, or on the law and ethics of lip-reading surveillance. For ClearWhisper this is both a gap and an opportunity.
- **No talk covers AI enhancement of poor audio for forensic/OSINT use as a main topic.** The closest are deepfake-voice detection talks (Black Hat USA 2019 and 2022) and a DEF CON 33 Recon Village talk on AI agents that pull OSINT from video using vision, audio and text tools. That last one is only partly verified.
- **Defences mentioned in these talks:** cover or tape LEDs, use bulb diffusers (these lower SNR), heavy curtains, window vibrators against laser mics, decoupling LEDs from the power rail, and limiting motion-sensor sampling rates (Apple already does this for the gyroscope, and Boneh suggested Google could). The 34C3 talk "Spy vs. Spy" covers detecting microphone bugs with an SDR tool (Salamandra).

**Verification legend.** ✅ means I opened the official archive page, slides, an infocondb.org record, defcon.org or media.ccc.de. ⚠️ means the only confirmation is the speaker's own site or secondary sources. Talks I could not source are left out.

---

## 1. Lip reading / visual speech recognition

### 1.1 Clairvoyance: concurrent lip-reading for the smart masses ✅
- **Speakers:** Kenya Yoshimura, Takahiro Yoshimura
- **Conference:** DEF CON 27 (2019), AI Village. One secondary source lists a DEF CON 28 AI Village slot. TIB AV and the repo README both say DC27.
- **Links:** Video (TIB AV Portal, CC BY 3.0, DOI 10.5446/48313): https://av.tib.eu/media/48313 · Code: https://github.com/ad3liae/clairvoyance · Write-up stub: https://securityboulevard.com/2020/02/def-con-27-artificial-intelligence-village-kenya-yoshimuras-clairvoyance-concurrent-lip-reading-for-smart-masses/
- **Summary:** A command-line "concurrent lip reader" that detects every face in a video stream, tracks identities (`known_0`, `known_1`, …) and prints a timestamped transcript guess for each speaker, laying out "threads of conversation". The repo is tagged lipreading, surveillance and security.
- **Technical details:** Python 3.6 with ffmpeg/ffprobe. It depends on a separate `clairvoyance-lipnet` package (a LipNet model). Options include `--face-detect-subsample` and `--show-frame`. The sample output is GRID-corpus vocabulary ("bin re at z four now"), which shows the model was trained on GRID's 51-word grammar and does not handle open vocabulary. The authors call it "slow, arcane". GPL-3.0, last activity around 2019.
- **Relevance to ClearWhisper:** This is the closest prior-art demo at a hacker conference. The architecture is face detection → per-face tracking → per-track VSR → per-speaker timeline, the same pipeline a multi-speaker ClearWhisper mode needs. It also shows the gap: a GRID-trained LipNet is useless on real footage. ClearWhisper should use LRS3-scale or AV-HuBERT-class models and say so clearly in any public comparison.

### 1.2 Gaps found
- I searched media.ccc.de (30C3–39C3, rC3, camps, SHA/MCH/WHY, GPN, EMF), the DEF CON 26–34 speaker pages, infocondb Black Hat/DEF CON indexes for 2014–2026, RSAC, Recon Village, BSides and Ekoparty. I found **no** other talk on lip reading, CCTV or drone lip reading, lip reading of video calls, or the legal and ethical side of lip-reading surveillance.
- The nearest neighbours are RSAC privacy-and-surveillance sessions on facial recognition (e.g. RSAC 2018 "In Your Face"; RSAC 2021 "New Face, Who Dis?"). They are not about speech and are not covered here.

---

## 2. Recovering audio from light or from video of vibrating objects

### 2.1 Lamphone: Real-Time Passive Reconstruction of Speech Using Light Emitted from Lamps ✅
- **Speakers:** Ben Nassi (BGU). Co-authors: Yaron Pirutin, Adi Shamir, Yuval Elovici, Boris Zadov
- **Conference:** Black Hat USA 2020 (virtual). Also SecTor 2021 per the Black Hat SecTor presentations archive (Nassi's site says SecTor'20). CODE BLUE 2020 is listed on Nassi's site only ⚠️.
- **Links:** Slides: https://i.blackhat.com/USA-20/Thursday/us-20-Nassi-Lamphone-Real-Time-Passive-Reconstruction-Of-Speech-Using-Light-Emitted-From-Lamps.pdf · infocondb: https://infocondb.org/con/black-hat/black-hat-usa-2020/lamphone-real-time-passive-reconstruction-of-speech-using-light-emitted-from-lamps · Paper: https://eprint.iacr.org/2020/708 · Later version: USENIX Security 2022, https://www.usenix.org/conference/usenixsecurity22/presentation/nassi
- **Summary:** Sound makes a hanging bulb sway very slightly. A photodiode aimed at the bulb through a telescope reads the resulting changes in light intensity. The attack is external, passive and real-time.
- **Key numbers (from the slides):**
  - Bulb displacement is 300–950 µm (0.005–0.06°) across 100–400 Hz, measured with a gyroscope on an E27 12 W bulb.
  - Sensor is a Thorlabs PDA100A2 photodiode with a 16-bit ADC (~300 µV resolution).
  - Field test: recorded from a bridge 25 m from the office.
  - Noise handling: band-stop filters for the 100 Hz LED flicker and its harmonics, a high-pass filter below ~50 Hz, and an equaliser to flatten the uneven frequency response.
  - Bulb type: incandescent and LED give better SNR than fluorescent. Diffusers lower SNR.
  - Evaluation: the recovered songs were identified by Shazam, and the "We will make America great again" clip was transcribed by Google Speech-to-Text.
  - The 2022 desk-lamp version recovers speech at virtual-meeting volume from ~35 m.
- **Improvements the authors list:** a larger telescope aperture, a better or multiple sensors, a 24/32-bit ADC, and "advanced filtering techniques … (e.g., deep learning)". Nassi predicted the attack would become practical by **August 2026**, as Gyrophone did within six years.
- **Relevance:** Confirms the signal chain ClearWhisper would plug into: a narrow-band (<~2 kHz), noisy, frequency-coloured 1-D signal → classical DSP → ASR. Directly applicable: an "optical/side-channel audio" import mode that runs notch filters for mains/flicker, an EQ curve fitted to the measured response, neural speech enhancement, then Whisper-class ASR with confidence scores. Using a commercial STT engine as the success metric is a useful baseline to copy.

### 2.2 The Little Seal Bug: Optical Sound Recovery from Lightweight Reflective Objects ✅
- **Speakers:** Ben Nassi, Raz Swissa, Boris Zadov (with Yuval Elovici)
- **Conference:** Black Hat Asia 2022
- **Links:** Slides: https://i.blackhat.com/Asia-22/Thursday-Materials/AS-22-Nassi-The-Little-Seal-Bug.pdf · Paper: https://eprint.iacr.org/2022/227 · Coverage: https://darkreading.com/iot/coke-can-eavesdropping-device · Project: https://nassiben.com/little-seal-bug
- **Summary:** Ordinary shiny, lightweight desk objects act as diaphragms, and the light they reflect carries the speech. Examples are an empty silver beverage can and a silver phone stand. The name refers to the 1945 "Great Seal Bug".
- **Key numbers:** Thorlabs PDA100A2 photodiode on a telescope, sampled by an ADC. Frequency scans of 100–2000 Hz at ~75 dB were played 10 cm from the object. Speech at virtual-meeting volume was recovered with fair intelligibility from **35 m**. The attack is external, passive and real-time.
- **Relevance:** Shows the passband reaches ~2 kHz, wider than Lamphone's bulb, which matters when choosing ASR models for band-limited input. Lightweight objects that appear in video frames are also candidate "visual microphone" regions of interest if ClearWhisper ever adds a high-fps vibration-to-audio mode.

### 2.3 Electro-optical Sound Eavesdropping (incl. Glowworm) ✅/⚠️
- **Speaker:** Ben Nassi
- **Conference:** HITB+CyberWeek 2021 (Abu Dhabi, virtual)
- **Links:** Video listing (Class Central, mirrors YouTube "#HITBCW2021 D1 – Electro-optical Sound Eavesdropping – Ben Nassi"): https://classcentral.com/course/youtube-hitbcw2021-d1-electro-optical-sound-eavesdropping-ben-nassi-147718 · Speaker talk list: https://nassiben.com/ · Glowworm paper (ACM CCS 2021): https://eprint.iacr.org/2021/1064 · Project page: https://nassiben.com/glowworm-attack
- **Summary:** A 52-minute overview of optical sound recovery. The outline covers experiment setup, optical measurements, speech audio, and the "Glowworm" attack. Glowworm recovers the audio a device is playing from its power-indicator LED, because LED brightness follows power draw.
- **Key numbers (Glowworm paper):** good intelligibility at 15 m and fair at 35 m, using a telescope and electro-optical sensor. About half the devices tested were vulnerable, including Logitech Z120/S120, JBL Go 2, Google Home Mini/Nest Audio, USB hubs and Raspberry Pi; CVE-2021-38547/38548 among others. The authors note that ordinary video cameras did **not** have a high enough frame rate for this. Fixes: tape over the LED, or a capacitor or op-amp so the LED is not driven directly from the power line.
- **Verification note:** The HITB talk is confirmed through the video listing and the speaker's site. I found no official HITB archive page. I found **no** Black Hat talk on Glowworm.
- **Relevance:** Mostly a threat-model reference. It recovers speech *played through speakers* (virtual meetings), so it covers the "recover the far end of a call" scenario.

### 2.4 Video-Based Cryptanalysis: Extracting Secret Keys from Power LEDs of Various Non-Compromised Devices Using a Video Camera ✅ (adjacent)
- **Speakers:** Ben Nassi, Ofek Vayner
- **Conference:** DEF CON 31 (2023), 12 Aug 2023. Also SecTor 2023 and Black Hat USA 2023 per Nassi's site ⚠️; I found no Black Hat USA 2023 listing.
- **Links:** DEF CON forum page: https://forum.defcon.org/node/245749 · infocondb: https://infocondb.org/con/def-con/def-con-31/video-based-cryptanalysis-extracting-secret-keys-from-power-leds-of-various-non-compromised-devices-using-a-video-camera · Paper: https://eprint.iacr.org/2023/923 (IEEE S&P 2024)
- **Summary:** Not speech. The talk shows that ordinary video of an LED can serve as a high-rate signal channel by using the **rolling shutter**. Each sensor row is exposed at a different moment, which raises the sampling rate from 60 FPS to ~60 kHz on an iPhone 13 Pro Max. Demonstrations recovered a 256-bit ECDSA key from a smart-card reader LED filmed by a hijacked security camera at 16 m, and a SIKE key via the LED of Logitech Z120 speakers.
- **Relevance to ClearWhisper:** High. Rolling-shutter row sampling is the key trick that makes recovering audio from consumer video plausible, and it overturns Glowworm's earlier "cameras are too slow" conclusion. Any future vibration-to-audio feature should read video row by row rather than frame by frame. Reading the original frame data, without re-encoding, keeps that information intact.

---

## 3. Laser microphones and optical eavesdropping in hacker talks

### 3.1 See no evil, hear no evil: Hacking invisibly and silently with light and sound ✅
- **Speaker:** Matt Wixey (PwC UK; formerly led a technical R&D team at a UK law-enforcement agency)
- **Conference:** DEF CON 25 (27 Jul 2017); repeated at 44CON 2017 and BruCON 0x09 (2017)
- **Links:** infocondb: https://infocondb.org/con/def-con/def-con-25/see-no-evil-hear-no-evil-hacking-invisibly-and-silently-with-light-and-sound · Video: https://www.youtube.com/watch?v=gFTiD7EnVjU · Slides (BruCON version): https://files.brucon.org/2017/008_Matt_Wixey_See_No_Evil.pdf · BruCON page: https://2017.brucon.org/index.php/See_no_evil,_hear_no_evil:_Hacking_invisibly_and_silently_with_light_and_sound
- **Summary:** A survey of attacks using light and sound with cheap hardware. It covers near-ultrasonic and optical C2 and exfiltration, PIR and active-IR motion-detector defeats, **a DIY laser microphone**, and **speech jamming**, plus case studies and defences.
- **Technical details:** The slides are mostly images, so the laser-mic build is shown rather than written out. No speech-quality figures are published.
- **Relevance:** Moderate. It shows that DIY laser mics are a known hacker technique. The speech-jamming and countermeasure material is useful for the "defences" section of ClearWhisper's documentation.

### 3.2 Optical Espionage: Using Lasers to Hear Keystrokes Through Glass Windows ✅
- **Speaker:** Samy Kamkar
- **Conference:** DEF CON 32 (9 Aug 2024)
- **Links:** infocondb: https://infocondb.org/con/def-con/def-con-32/optical-espionage-using-lasers-to-hear-keystrokes-through-glass-windows · DEF CON 32 speakers page: https://defcon.org/html/defcon-32/dc-32-speakers.html · Video listing: https://classcentral.com/classroom/youtube-def-con-32-optical-espionage-using-lasers-to-hear-keystrokes-through-glass-windows-samy-kamkar-360324 · Coverage: https://9to5mac.com/2024/08/08/invisible-laser-beam-keystrokes/ and https://www.packetlabs.net/posts/samy-kamkar-at-defcon-2024-hacking-with-energy-for-2025/
- **Summary:** An **infrared (invisible) laser microphone** aimed at a laptop or window picks up keystroke vibrations and general room audio. The talk also surveys historical TEMPEST and side-channel attacks.
- **Technical details (per press coverage of the talk):** The laser-mic output was cleaned with **iZotope RX** (AI-assisted audio repair), then decoded to text with the open-source **Keytap3** (Georgi Gerganov's acoustic keylogger). Kamkar said he would publish schematics. Anti-laser window vibrators were acknowledged but not tested. One transcript-review site criticised the talk as light on technical detail.
- **Relevance:** High. It is a public example of the "**side channel → commercial AI denoiser → ML decoder → text**" pipeline ClearWhisper uses, with keystrokes instead of speech. It supports adding a pluggable enhancement stage (RX-style spectral repair, or open-source equivalents such as DeepFilterNet or Demucs) before ASR. It also suggests documenting how enhancement artefacts change transcripts.

### 3.3 Light Commands: Hacking Voice Assistants with Lasers ✅ (inverse problem: injection)
- **Speakers:** Sara Rampazzi, with Takeshi Sugawara, Benjamin Cyr, Daniel Genkin, Kevin Fu
- **Conference:** Black Hat Europe 2020
- **Links:** Slides: https://i.blackhat.com/eu-20/Thursday/eu-20-Rampazzi-Light-Commands-Hacking-Voice-Assistants-With-Lasers.pdf · infocondb: https://infocondb.org/con/black-hat/black-hat-europe-2020/light-commands-hacking-voice-assistants-with-lasers · Paper: https://www.usenix.org/conference/usenixsecurity20/presentation/sugawara
- **Summary:** An amplitude-modulated laser aimed at a MEMS microphone gets read as sound, so an attacker can inject commands into Alexa, Siri, Google Assistant and Portal devices.
- **Key numbers:** 5 mW reached 110+ m. Phones and tablets needed ~60 mW at 5–20 m. Demonstrations included opening smart locks and garage doors.
- **Relevance:** Low for recovery. It is useful context for ClearWhisper's threat model: audio channels can be spoofed, so recovered "speech" should carry provenance and confidence information.

---

## 4. Sensor, EM and other non-microphone speech side channels

### 4.1 Gyrophone: Eavesdropping Using a Gyroscope ✅
- **Speaker:** Gabi Nakibly (with Yan Michalevsky and Dan Boneh)
- **Conference:** Black Hat Europe 2014
- **Links:** Slides: https://www.blackhat.com/docs/eu-14/materials/eu-14-Nakibly-Gyrophone-Eavesdropping-Using-A-Gyroscope.pdf · White paper: https://www.blackhat.com/docs/eu-14/materials/eu-14-Nakibly-Gyrophone-Eavesdropping-Using-A-Gyroscope-wp.pdf · infocondb: https://infocondb.org/con/black-hat/black-hat-europe-2014/gyrophone-eavesdropping-using-a-gyroscope · USENIX Security 2014 paper: https://usenix.org/conference/usenixsecurity14/technical-sessions/presentation/michalevsky
- **Summary:** A smartphone's MEMS gyroscope, readable without any permission and sampled at ≤200 Hz, picks up speech near the phone. Aliasing folds higher frequencies down into the sampled band.
- **Key numbers:** digit recognition was 65% speaker-dependent and up to 26% speaker-independent, and **77%** when two phones were combined. Full intelligible reconstruction from one gyroscope was not possible, so the authors used ASR-style classification instead. Proposed defence: cap the sensor sampling rate (Apple already does).
- **Relevance:** A starting point for **very low-bandwidth signal → closed-vocabulary classification**. For ClearWhisper this argues for a constrained-vocabulary or keyword-spotting mode when the signal is too poor for open ASR. It also shows that fusing several weak channels improves accuracy, which supports audio-visual fusion.

### 4.2 The Motion Sensor Western: The Good, the Bad, and the Ugly ✅ (peripheral)
- **Speaker:** Ben Nassi
- **Conference:** Black Hat Asia 2021 (virtual, 7 May 2021)
- **Links:** infocondb: https://infocondb.org/con/black-hat/black-hat-asia-2021/the-motion-sensor-western-the-good-automatic-functionality-support-the-bad-security-risks-to-devices-and-the-ugly-privacy-risks-to-individuals · Video listing: https://classcentral.com/course/youtube-the-motion-sensor-western-the-good-the-bad-and-the-ugly-139704
- **Summary:** Privacy and security risks of accelerometers and gyroscopes. The abstract highlights detecting intoxication from 8 s of motion data. Speech eavesdropping is part of the broader motion-sensor background but is not the headline.
- **Relevance:** Low. It is background for the sensor-side-channel threat model.

### 4.3 Hacking the Apple AirTags ✅ (peripheral)
- **Speaker:** Thomas Roth
- **Conference:** DEF CON 29 (2021)
- **Links:** DEF CON 29 speakers page: https://defcon.org/html/defcon-29/dc-29-speakers.html
- **Summary:** After bypassing the nRF52 firmware protection, the AirTag could, among other things, "act as low-quality microphone by reutilizing the accelerometer."
- **Relevance:** Low. One more example of accelerometers working as rough microphones. No speech-quality data is given.

### 4.4 Turning hard disk drives into accidental microphones ⚠️
- **Speaker:** Alfredo Ortega
- **Conference:** Ekoparty 2017 (Buenos Aires)
- **Links:** Coverage: https://www.theregister.com/2017/10/16/turning_a_hard_disk_drive_into_an_ear/ · https://hackaday.com/2017/10/08/your-hard-disk-as-an-accidental-microphone
- **Summary:** Times the HDD head-stop and seek delays caused by acoustic vibration to build a rough microphone with heavy bass emphasis. It was **not** sensitive enough to reproduce conversation. A 130 Hz tone could also shut a drive down.
- **Verification:** Confirmed only by press reports, which say the talk was not online at the time. The related academic paper is "Hard Drive of Hearing" (IEEE S&P 2019). Its claims were later disputed by Texas A&M's "Hearing Check Failed".
- **Relevance:** Low. It is a negative-result marker: not every side channel can support speech recognition.

### 4.5 Spy vs. Spy: A Modern Study of Microphone Bugs Operation and Detection ✅ (defence)
- **Speakers:** Veronica Valeros, Sebastian Garcia
- **Conference:** 34C3 (2017)
- **Links:** https://media.ccc.de/v/34c3-8735-spy_vs_spy_a_modern_study_of_microphone_bugs_operation_and_detection
- **Summary:** More than 120 experiments planting and hunting RF microphone bugs. The talk releases **Salamandra**, an SDR-based detector and locator; average time to locate a bug was ~15 min. GSM bugs were the hard case. Laser and optical methods are **not** covered.
- **Relevance:** Low to moderate. This is the only CCC talk I found close to the topic. It is useful for the countermeasures discussion, but it covers RF bugs rather than speech recovery from non-microphone signals.

---

## 5. AI enhancement, synthetic speech and OSINT from video (adjacent)

I found no industry or hacker-conference talk centred on *using AI to enhance or reconstruct poor speech audio for forensic or OSINT work*. The closest verified talks:

### 5.1 Autonomous Video Hunter: AI Agents for Real-Time OSINT ⚠️
- **Speaker:** Kevin Dela Rosa
- **Conference:** DEF CON 33 (2025), Recon Village
- **Links:** Aggregator listing: https://www.pulse.bot/cybersecurity/video/def-con-33-recon-village-autonomous-video-hunter-ai-agents-for-real-time-osint-kevin-dela-rosa-689c5bac-39ca-4399-81ef-03c5ac79eecd · Recap: https://systeminterface.substack.com/p/tuning-into-the-hacker-mindset-osint
- **Summary (secondary sources):** LLM-planned agents run vision, audio and text tools over video streams, with facial-, visual- and content-analysis sub-agents. The demo tracked people and logos across TikTok clips. One recap reports ~695k tokens for a 3-minute video.
- **Verification:** I found no official Recon Village or defcon.org page or repo link. Both sources are secondary.
- **Relevance:** Moderate. OSINT practitioners already chain audio transcription into video pipelines. The token-cost figure argues for running ASR/VSR locally and passing only compact transcripts with timestamps and confidences to an LLM.

### 5.2 Detecting Deep Fakes with Mice ✅
- **Speakers:** George Williams, Alex Comerford (with Jonathan Saunders)
- **Conference:** Black Hat USA 2019
- **Links:** Slides: https://i.blackhat.com/USA-19/Wednesday/us-19-Williams-Detecting-Deep-Fakes-With-Mice.pdf · infocondb: https://infocondb.org/con/black-hat/black-hat-usa-2019/detecting-deep-fakes-with-mice
- **Summary:** Compares humans, mice trained on phonemes, and ML discriminators at telling real speech from synthetic speech (ASVspoof data). The press reported ~75% detection by mice on simple speech.
- **Relevance:** Low to moderate. It matters for forensic credibility: any reconstructed speech (enhanced, generated or VSR-to-TTS) should be labelled as reconstructed and must not be presented as an original recording.

### 5.3 Human or Not: Can You Really Detect the Fake Voices? ✅ (title-level)
- **Conference:** Black Hat USA 2022
- **Links:** infocondb Black Hat USA 2022 index: https://infocondb.org/con/black-hat/black-hat-usa-2022/
- **Relevance:** Same as 5.2: provenance and labelling of synthetic audio. I did not review the content in detail.

### 5.4 Whispered Secrets: Building an Open-Source Tool to Live Transcribe & Summarize Conversations ✅
- **Speaker:** John Sandall
- **Conference:** EMF Camp 2024
- **Links:** https://media.ccc.de/v/emf2024-183-whispered-secrets
- **Summary:** An offline, on-device speech-to-text and LLM summarisation app (Streamlit frontend, Django API, open-source LLMs) built for privacy-sensitive transcription.
- **Relevance:** Low to moderate. It is a reference design for local-first transcription UX, not a side-channel talk.

---

## 6. Search coverage and negative results

- **Searched with no relevant hits:** media.ccc.de API across 30C3–39C3, rC3/rC3-2021, Camp 2015/2019/2023, SHA2017, MCH2022, WHY2025, GPN22/23, EMF2024 and EH22. Also the DEF CON 26–34 speaker pages and the infocondb Black Hat USA/EU/Asia and DEF CON indexes for 2014–2026, plus RSAC, Recon Village, BSides, ShmooCon, Hardwear.io and Ekoparty searches.
- **Not found at industry or hacker conferences (academic venues only, so excluded):** the MIT Visual Microphone (SIGGRAPH 2014), Side Eye camera rolling-shutter speech (IEEE S&P 2023), SPEAKE(a)R (WOOT 2017), Hard Drive of Hearing (S&P 2019), mmWave earpiece eavesdropping (mmSpy, mmEve, mmWave-Whisper), Spearphone, AccelEve, EarSpy, Sound of Interference (EM leakage from PDM digital mics, USENIX Security 2025), Mic-E-Mouse, LidarPhone, and WiFi-CSI lip or speech sensing. These belong in the academic research notes, not here.
- **Black Hat USA 2026 and DEF CON 34 (Aug 2026):** the DEF CON 34 speaker page has side-channel talks (e.g. TEE bus interposition) and a robot-vacuum camera and microphone access disclosure. None covers speech recovery from video or non-microphone signals.
- **Black Hat's own schedule pages** were behind Cloudflare during this search. Black Hat listings were checked through infocondb.org and i.blackhat.com slide PDFs instead.

## 7. Takeaways for ClearWhisper

1. **Pipeline confirmed by practitioners.** Every working demo uses the same three stages: classical DSP clean-up (notch filters for flicker and mains, high-pass, EQ), then enhancement (Kamkar used iZotope RX; Nassi lists deep-learning denoising as the next step), then a recogniser (Google STT, Keytap3, closed-vocabulary classifiers). ClearWhisper's enhancement → ASR/VSR architecture matches this.
2. **Plan for band-limited input.** Optical side channels give roughly 100 Hz to 2 kHz, and motion sensors give under 200 Hz. Fine-tune or test ASR on band-limited, low-SNR speech, and offer a constrained-vocabulary mode for the worst cases, as Gyrophone did.
3. **Rolling shutter matters.** Video-Based Cryptanalysis shows consumer video can sample at tens of kHz through row timing. Any vibration-from-video feature should read row by row and avoid re-encoding.
4. **Multiple channels and multiple speakers help.** Gyrophone gained 26%→77% (speaker-dependent 65%→77%) from two sensors. Clairvoyance's per-face tracking is the right UX for group footage.
5. **The field is open for lip reading.** Only one small 2019 AI Village demo exists, built on a GRID-limited model. A well-scoped, ethics-aware talk (e.g. DEF CON AI Village or Recon Village, CCC) on modern open-vocabulary VSR, its real accuracy on CCTV or drone footage, and defences would be new.
6. **Ship defences and provenance.** Conference talks consistently pair attacks with mitigations: covering LEDs, diffusers, curtains, window vibrators, sensor rate limits, and labelling deepfake or synthetic audio. ClearWhisper documentation should cover misuse, mark transcripts as *inferred*, attach confidence scores, and never present reconstructed audio as an original recording.
