# Academic security and privacy venues: recovering speech or text from video and other non-microphone signals

*Research date: 2026-12-16. Scope: IEEE S&P (and SPW workshops), USENIX Security, ACM CCS, NDSS, IEEE EuroS&P, ACSAC, PETS, ACM WiSec, MobiCom/MobiSys/SenSys, AsiaCCS and RAID, 2014 to December 2026. Companion to `security_conferences_industry.md` (Black Hat, DEF CON, CCC and similar).*

## Summary

- **Camera lip reading as an attack is almost absent from the academic security venues.** I found no S&P, USENIX, CCS, NDSS, EuroS&P, ACSAC, PETS, WiSec, AsiaCCS or RAID paper that treats camera lip reading of CCTV, video calls or smart-glasses footage as the threat. The only security-venue lip-reading paper I could verify is *Adversarial Attacks Against LipNet* (IEEE SPW 2020), which attacks a lip reader rather than using one. The nearest video-call work is about other leaks: FaceTell (USENIX Security 2026) recovers on-screen activity from facial reflections, and GAZEploit (CCS 2024) recovers typed text from VR avatar video. For ClearWhisper this means the lip-reading fallback is itself the threat model these venues have not yet written about. That is an ethical and legal exposure, not just a gap in the literature.
- **Recovering sound from video is real, but it needs physics that ordinary footage rarely has.** The Visual Microphone (SIGGRAPH 2014, background) and Side Eye (S&P 2023) show that sound can be recovered from object vibration or from camera hardware motion, and rolling shutters let you recover frequencies above the frame rate. Side Eye reached 80.66% on 10 spoken digits across 10 phones. That is a closed-vocabulary result, with the loudspeaker on the same surface as the phone. The Visual Microphone authors say 12–26 fps silent film probably does not carry enough information. A 2026 preprint, CamEar, gets 52.1% mean word accuracy from Android Camera2 stabilisation-gyro metadata. That channel is a camera's sensor data, not its pixels.
- **The most practical eavesdropping channels are optical and RF rather than video.** Lamphone, Glowworm and the Little Seal Bug recover speech at 15–35 m with a telescope and photodiode. mmWave attacks (mmSpy, mmEve, the phased-MIMO attack, VibSpeech, EchoLLM) reach several metres and go through walls. Typed-text results run from 83–98% on digits/keywords down to a 5.23% WER (EchoLLM) when the attacker has context.
- **The ML recipes in these papers transfer directly to ClearWhisper.** The recurring pipeline is: low-band signal → spectrogram → CNN or cGAN recogniser or reconstructor → off-the-shelf ASR. Several papers add tricks ClearWhisper can borrow:
  - Speaker-conditioned bandwidth extension from 2–4 s of the target's voice (VibSpeech).
  - Feeding contextual speech into a multimodal ASR (EchoLLM).
  - Training only on simulated leakage (CamEar's S2L).
  - Generating training data with TTS (IMMERSPY).
  - Running a commercial STT API directly on recovered audio: Sound of Interference got at most 14% error on Harvard sentences.
- **Defences and attacks on recognisers matter for trust in ClearWhisper's output.** Adversarial perturbations fool LipNet (>99% target-subtitle similarity) and Whisper (LaserAdv, 92% targeted success at up to 120 m). EveGuard (S&P 2025) deliberately poisons side-channel audio. Foice (USENIX 2024) synthesises a voice from one face photo. ClearWhisper transcripts of adversarial or deepfaked video should therefore not be treated as forensic truth. Lip-sync deepfake detection is published at vision and ML venues (CVPRW, NeurIPS), not security venues. Its transcript-vs-lip-reading mismatch idea could become a ClearWhisper feature.
- **Defences against speech side channels:**
  - Rate-limiting sensors: Android caps zero-permission IMU access at 200 Hz. Glitch in Time (AsiaCCS 2025) and CamEar show ways around the cap.
  - Masking tones: inaudible tones (IMMERSPY) and adversarial audio (EveGuard).
  - Hardware fixes: clock randomisation (Sound of Interference), and rolling-shutter, lens-locking and stiffer OIS springs (Side Eye).
  - No security-venue paper proposes anti-lip-reading video obfuscation.

**Verification legend.** ✅ means I opened the official proceedings page, the paper PDF, or the publisher DOI record (Crossref) and confirmed title, authors and venue. ⚠️ means it is verified as a paper, but the venue or some numbers come only from secondary sources, or it is a preprint not yet at a listed venue. Numbers are taken from the paper's abstract or body unless marked otherwise. Papers I could not source are left out.

---

## 1. Sound and speech from video and camera hardware

### Side Eye: Characterizing the Limits of POV Acoustic Eavesdropping from Smartphone Cameras with Rolling Shutters and Movable Lenses ✅
- **Authors:** Yan Long, Pirouz Naghavi, Blas Kojusner, Kevin Butler, Sara Rampazzi, Kevin Fu
- **Venue:** IEEE S&P 2023
- **Links:** https://doi.org/10.1109/SP46215.2023.10179313 · https://arxiv.org/abs/2301.10056
- **Summary:** Structure-borne sound shakes a smartphone camera's lens, which is suspended for OIS and autofocus. The CMOS rolling shutter then turns that motion into row-wise image distortions. The camera does not need to see the vibrating object: images of a ceiling are enough. The authors build a pipeline that extracts the per-row motion signal, classify it with ML, and discuss defences: faster or randomised rolling shutters, stiffer lens springs, and lens locking.
- **Key numbers:** 10 smartphones, spoken-digit dataset. 80.66% on 10 digits, 91.28% on 20 speakers, 99.67% on gender. No line of sight is needed. Speech must reach the phone through a shared surface.
- **ClearWhisper relevance:** This is the strongest peer-reviewed evidence that silent video can carry audio. Its rolling-shutter row-signal extraction can be reused for footage filmed near a loud source on the same surface. It does not help with typical handheld or CCTV footage. The output is closed-vocabulary classification, not open transcription.

### Your Camera Can Hear You: Side-Channel Acoustic Eavesdropping via Android Camera2 Metadata (CamEar) ⚠️ preprint
- **Authors:** Guangyuan Ji, Wenjing Wang, Bingsheng Zhang
- **Venue:** arXiv cs.CR, 20 Nov 2026. No venue listed yet.
- **Link:** https://arxiv.org/abs/2611.27964
- **Summary:** During a camera session, the OIS/EIS pipelines in the Camera HAL log high-rate gyroscope readings and expose them through vendor CaptureResult metadata. This bypasses Android's 200 Hz cap and the mic-permission model. Loudspeaker speech shakes the chassis and appears in that metadata. "Source-to-Leakage Learning" (S2L) trains only on physics-simulated leakage, so it needs no traces from the target phone.
- **Key numbers:**
  - Of 50 phones from 10 vendors, 37 expose gyro metadata and 26 exceed 200 Hz.
  - Six flagships reach 800–1000 Hz.
  - Accuracy on those six: 52.1% mean word accuracy (max 61.8%) and 74.3% character accuracy (max 80.7%).
  - The prior attack ISpyU, fine-tuned on the target phone, drops to 25.9% on unseen phones.
- **ClearWhisper relevance:**
  - Video files from phones may carry gyro or stabilisation metadata tracks, for example in some MP4/MOV containers. This paper suggests that metadata can hold speech information. Worth checking as an extra input, but expect low fidelity.
  - S2L-style simulated training data is a reusable idea for any low-SNR channel.

### The Visual Microphone: Passive Recovery of Sound from Video ✅ *(background, graphics venue)*
- **Authors:** Abe Davis, Michael Rubinstein, Neal Wadhwa, Gautham J. Mysore, Frédo Durand, William T. Freeman
- **Venue:** ACM TOG / SIGGRAPH 2014. Not a security venue; included as the foundation every paper in this section cites.
- **Links:** https://doi.org/10.1145/2601097.2601119 · https://people.csail.mit.edu/mrub/VisualMic/
- **Summary:** Recovers sound from tiny surface vibrations of objects (a chip bag, plant, tissue box, glass of water) using phase-based motion analysis of high-speed video. It also shows that a consumer camera's rolling shutter can recover frequencies above the frame rate from ordinary video.
- **Key numbers:** Demos are labelled 2,200–20,000 Hz. The project FAQ says the frame rate must exceed the sound frequency to be recovered, and that 12–26 fps silent films probably lack the information.
- **ClearWhisper relevance:** This is the reference algorithm for a "vibration audio" mode, built on a complex steerable pyramid phase signal plus rolling-shutter row timing. It sets expectations: normal 24–60 fps video of a talking head will not yield intelligible audio this way, so lip reading stays the main silent-video path.

### EM Eye: Characterizing Electromagnetic Side-channel Eavesdropping on Embedded Cameras ✅
- **Authors:** Yan Long, Qinhong Jiang, Chen Yan, Tobias Alam, Xiaoyu Ji, Wenyuan Xu, Kevin Fu
- **Venue:** NDSS 2024
- **Link:** https://doi.org/10.14722/ndss.2024.24552
- **Summary:** Reconstructs camera image streams from the unintentional EM emissions of camera data interfaces.
- **Key numbers:** Often works from more than 2 m away. Tested on 4 IoT camera development platforms and 12 commercial devices.
- **ClearWhisper relevance:** Indirect. Images recovered this way could feed a lip reader, which would be an attack chain combining EM Eye with VSR. That chain is my inference, not something the paper demonstrates. Note it as a misuse scenario.

### Turn Your Face Into An Attack Surface: Screen Attack Using Facial Reflections in Video Conferencing (FaceTell) ✅
- **Authors:** Yong Huang, Yanzhao Lu, Mingyang Chen, En Zhang, Jiazi Li, Wanqing Tu
- **Venue:** USENIX Security 2026 (prepublication)
- **Link:** https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_huang-yong.pdf
- **Summary:** In ordinary video-call streams, light from the screen reflected off a participant's face reveals which application they are using.
- **Key numbers:** 99.32% accuracy over 28 apps. 24 subjects, 13 rooms, 3 laptop brands, 4 conferencing platforms, more than 12 h of video.
- **ClearWhisper relevance:** Not speech. It is the closest top-venue paper to "video-call footage as a side channel". It shows that reviewers accept recorded video calls as an attack surface, which is the same threat model a lip-reading tool creates.

### GAZEploit: Remote Keystroke Inference Attack by Gaze Estimation from Avatar Views in VR/MR Devices ✅
- **Authors:** Hanqiu Wang, Zihao Zhan, Haoqi Shan, Siqi Dai, Maximilian Panoff, Shuo Wang
- **Venue:** ACM CCS 2024
- **Link:** https://doi.org/10.1145/3658644.3690285
- **Summary:** Recovers typed text from recordings of a user's VR/MR avatar, such as an Apple Vision Pro Persona, in video calls or livestreams. It estimates eye gaze from the avatar's rendered face.
- **ClearWhisper relevance:** Avatar faces driven by face-tracking sensors leak private input. I found no peer-reviewed paper that applies lip reading to avatar mouths: a search for "avatar viseme / Persona lip reading" turned up nothing. That is an open and ethically sensitive area.

---

## 2. Optical (non-camera) sound recovery

### Lamphone: Passive Sound Recovery from a Desk Lamp's Light Bulb Vibrations ✅
- **Authors:** Ben Nassi, Yaron Pirutin, Raz Swisa, Adi Shamir, Yuval Elovici, Boris Zadov
- **Venue:** USENIX Security 2022
- **Link:** https://www.usenix.org/conference/usenixsecurity22/presentation/nassi
- **Summary:** Sound makes a hanging bulb vibrate by about a millidegree, which modulates the light it emits. A telescope and electro-optical sensor (photodiode plus ADC) pick this up, and filtering and equalisation recover the audio.
- **Key numbers:** Speech at virtual-meeting loudness with fair intelligibility from 35 m.
- **ClearWhisper relevance:** The DSP chain (band-stop, high-pass, equalisation) is a good template for cleaning any 1-D vibration signal before ASR. A neural denoiser plus Whisper would be the modern next step.

### Glowworm Attack: Optical TEMPEST Sound Recovery via a Device's Power Indicator LED ✅
- **Authors:** Ben Nassi, Yaron Pirutin, Tomer Galor, Yuval Elovici, Boris Zadov
- **Venue:** ACM CCS 2021
- **Links:** https://doi.org/10.1145/3460120.3484775 · https://www.nassiben.com/glowworm-attack
- **Summary:** The power-indicator LED of speakers and USB hubs flickers with the audio signal through the power rail. An electro-optical sensor recovers the audio.
- **Key numbers:** About 50% of devices tested were vulnerable, including Google Home Mini, Nest Audio, JBL Go 2, Sony SRS-XB33/43 and Raspberry Pi 3/4. Good intelligibility at 15 m and fair at 35 m.
- **ClearWhisper relevance:** A video frame of a blinking LED is far too slow, so this needs a photodiode. Mainly relevant as a threat-landscape reference.

### The Little Seal Bug: Optical Sound Recovery from Lightweight Reflective Objects ✅
- **Authors:** Ben Nassi, Raz Swissa, Jacob Shams, Boris Zadov, Yuval Elovici
- **Venue:** IEEE Security and Privacy Workshops (SPW) 2023
- **Links:** https://doi.org/10.1109/SPW59333.2023.00032 · https://www.nassiben.com/little-seal-bug
- **Summary:** Light reflected from small shiny desk objects (an empty can, phone stand, ornament) is modulated by speech-induced vibration. A photodiode recovers it.
- **Key numbers:** Fair intelligibility at virtual-meeting volume from 35 m (the project TL;DR says 25 m).
- **ClearWhisper relevance:** Same as Lamphone.

### Laser Meager Listener: A Scientific Exploration of Laser-based Speech Eavesdropping in Commercial User Space ✅
- **Authors:** Payton Walker, Nitesh Saxena
- **Venue:** IEEE EuroS&P 2022
- **Link:** https://doi.org/10.1109/EuroSP53844.2022.00040
- **Summary:** A systematic study with commercial laser vibrometers on everyday objects. It tests three attacker positions and varies source, loudness, propagation medium and material. Recovered audio was judged by human listeners and by ASR.
- **Key numbers:** A negative result. Live human speech and machine-rendered speech at normal conversational loudness showed no significant leakage. The attack is practical only under favourable, intelligence-mission-style settings.
- **ClearWhisper relevance:** A useful counterweight to hype. Recovering speech from vibration at normal speaking levels is hard even with a laser vibrometer, and much harder from video.

### Hearing Check Failed: Using Laser Vibrometry to Analyze the Potential for Hard Disk Drives to Eavesdrop Speech Vibrations ✅ *(venue verified; results not read)*
- **Authors:** Payton Walker, Shalini Saini, S. Abhishek Anand, Tzipora Halevi, Nitesh Saxena
- **Venue:** ACM AsiaCCS 2022
- **Link:** https://doi.org/10.1145/3488932.3517399
- **Summary:** Follow-up to "Hard Drive of Hearing" (section 5). It uses laser vibrometry to measure how much speech vibration reaches HDD components. I did not retrieve the full text, so no numbers are given.

### Hiding an Ear in Plain Sight: On the Practicality and Implications of Acoustic Eavesdropping with Telecom Fiber Optic Cables ✅
- **Authors:** Youqian Zhang, Zheng Fang, Huan Wu, Sze Yiu Chau, Chao Lu, Xiapu Luo
- **Venue:** NDSS 2026
- **Link:** https://doi.org/10.14722/ndss.2026.240546
- **Summary:** An attacker with access to one end of a fibre-to-the-home line uses commercial Distributed Acoustic Sensing (DAS) to pick up sound-induced fibre strain at the other end. Bare fibre is too insensitive to airborne sound, so the authors add a "Sensory Receptor". They recover activities, indoor location and conversation content.
- **Key numbers:** Press coverage (ISPreview) cites about 50 m and resistance to ultrasonic jammers. I have not verified these figures in the paper.
- **ClearWhisper relevance:** Threat landscape only.

### Invisible Ears at Your Fingertips: Acoustic Eavesdropping via Mouse Sensors (Mic-E-Mouse) ✅
- **Authors:** Mohamad Habib Fakih, Rahul Dharmaji, Youssef Mahmoud, Halima Bouzidi, Mohammad Abdullah Al Faruque
- **Venue:** ACSAC 2025
- **Links:** https://doi.org/10.1109/ACSAC67867.2025.00055 · https://arxiv.org/abs/2509.13581
- **Summary:** High-DPI optical gaming mice sense desk vibrations caused by speech, and user-space software can read their raw data without special permissions. The cleanup pipeline uses Wiener filtering, resampling correction for non-uniform sampling, and an encoder-only neural spectrogram filter.
- **Key numbers:** Up to +19 dB SNR gain. Speech recognition accuracy about 42–61% on AudioMNIST and VCTK. Kaspersky (secondary) says it needs roughly ≥10,000 DPI and ≥4 kHz polling.
- **ClearWhisper relevance:** The non-uniform-sampling correction and neural spectrogram filter carry over to any irregularly sampled vibration track, such as per-row rolling-shutter samples. Code and data are public.

---

## 3. Motion sensors (IMU) and wearables

| Paper | Venue | Key numbers | Link |
|---|---|---|---|
| **Gyrophone: Recognizing Speech from Gyroscope Signals.** Michalevsky, Boneh, Nakibly ✅ | USENIX Security 2014 | Gyro <200 Hz. Digits: 65% speaker-dependent, up to 26% speaker-independent. About 50% speaker ID among 10 speakers. | https://www.usenix.org/conference/usenixsecurity14/technical-sessions/presentation/michalevsky |
| **Speechless: Analyzing the Threat to Speech Privacy from Smartphone Motion Sensors.** Anand, Saxena ✅ | IEEE S&P 2018 | Negative result. Leakage happens only when the loudspeaker shares a surface with the phone. Airborne human or machine speech does not register. | https://doi.org/10.1109/SP.2018.00004 |
| **Learning-based Practical Smartphone Eavesdropping with Built-in Accelerometer (AccelEve).** Ba, Zheng, Zhang, Qin, Li, Liu, Ren ✅ | NDSS 2020 | Phone's own loudspeaker into its accelerometer, sampled at up to 500 Hz. 78% on 10 digits, 70% on 20 speakers. DenseNet recogniser plus spectrogram reconstruction. | https://doi.org/10.14722/ndss.2020.24076 |
| **Spearphone: A Lightweight Speech Privacy Exploit via Accelerometer-Sensed Reverberations from Smartphone Loudspeakers.** Anand, Wang, Liu, Saxena, Chen ✅ | ACM WiSec 2021 | Gender >90%, speaker ID >80%. Limited speech recognition and reconstruction. | https://doi.org/10.1145/3448300.3468499 |
| **AccEar: Accelerometer Acoustic Eavesdropping with Unconstrained Vocabulary.** Hu, Zhuang, Santhalingam, Spolaor, Pathak, Zhang, Cheng ✅ | IEEE S&P 2022 | A cGAN rebuilds the high-frequency spectrum from low-rate accelerometer data, giving open vocabulary. 16 public figures' voices. Average MCD 4.784 (from secondary snippet ⚠️). | https://doi.org/10.1109/SP46214.2022.9833716 · https://arxiv.org/abs/2212.01042 |
| **StealthyIMU: Stealing Permission-protected Private Information From Smartphone Voice Assistant Using Zero-Permission Sensors.** Sun, Xia, Xu, Zhang ✅ | NDSS 2023 | Infers 23 types of voice-assistant commands and responses (contacts, calendar, address, GPS trace). | https://doi.org/10.14722/ndss.2023.24077 |
| **Glitch in Time: Exploiting Temporal Misalignment of IMU For Eavesdropping (STAG).** Najeeb, Rafay, Alizai, Bhatti ✅ | ACM AsiaCCS 2025 | Misaligns the gyro and accelerometer by about 2.5 ms to resample above Android's 200 Hz cap. WER 83.4% lower than prior methods. | https://doi.org/10.1145/3708821.3710825 · https://arxiv.org/abs/2409.16438 |
| **Face-Mic: Inferring Live Speech and Speaker Identity via Subtle Facial Dynamics Captured by AR/VR Motion Sensors.** Shi, Xu, Zhang, Walker, Wu, Liu, Saxena, Chen, Yu ✅ | ACM MobiCom 2021 | Headset IMU picks up facial-muscle motion and bone-borne vibration. 4 headsets, including Oculus Quest and HTC Vive Pro. Gender >99% with victim labels. Success rates above 90% for several tasks when muscle and bone signals are combined (per-task numbers in the paper's Sec. 8). | https://doi.org/10.1145/3447993.3483272 |
| **Speak Up, I'm Listening: Extracting Speech from Zero-Permission VR Sensors (IMMERSPY).** Cayir, Aburas, Lazzeretti, Angelini, Acar, Conti, Celik, Uluagac ✅ | NDSS 2025 | VR headset speaker into its IMU. 4-digit sequences 74%, 16-digit (card numbers) 62%. Training data generated with TTS. Defence: inaudible tones. | https://doi.org/10.14722/ndss.2025.240164 |
| **VibSpeech: Exploring Practical Wideband Eavesdropping via Bandlimited Signal of Vibration-based Side Channel.** Wang, Lin, Yan, Wu, Xu, Ren ✅ | USENIX Security 2024 | Side channel <500 Hz expanded to 8 kHz speech using a 2–4 s exposed utterance of the victim (vocal-tract features). mmWave through soundproof walls, also validated on an IMU. MCD 3.9, SNR 5.4 dB. | https://www.usenix.org/conference/usenixsecurity24/presentation/wang-chao |
| **AccelWord: Energy Efficient Hotword Detection through Accelerometer.** Zhang, Pathak, Wu, Zhao, Mohapatra ✅ *(benign framing; venue only)* | ACM MobiSys 2015 | Shows accelerometers can detect hotwords. Numbers not checked. | https://doi.org/10.1145/2742647.2742658 |

**What these mean for ClearWhisper**

- **Recipe.** Spectrogram of a low-rate signal → CNN or cGAN → either classification or a reconstructed spectrogram → vocoder or ASR. This maps directly onto a "vibration track → Whisper" path for video-derived signals.
- **Personalisation.** VibSpeech's use of a short clean sample of the target speaker to condition bandwidth extension is a technique ClearWhisper could use. Example: an enrolment clip from elsewhere in the same video, used to boost a degraded section.
- **Synthetic training data.** IMMERSPY (TTS) and CamEar (physics simulation) both avoid collecting victim data. ClearWhisper can do the same for lip-reading fine-tuning or for enhancement training.
- **Negative results.** Speechless and Laser Meager Listener show that airborne conversational speech is hard to pick up. Most successes rely on a loudspeaker sharing a solid path with the sensor.

---

## 4. RF: Wi-Fi, UWB, mmWave and EM

### We Can Hear You with Wi-Fi! (WiHear) ✅
- **Authors:** Guanhua Wang, Yongpan Zou, Zimu Zhou, Kaishun Wu, Lionel M. Ni
- **Venue:** ACM MobiCom 2014. An extended version appeared in IEEE TMC 2016.
- **Link:** https://doi.org/10.1145/2639108.2639112
- **Summary:** Uses Wi-Fi channel state information (CSI) and beam-steering to sense mouth movements: radio-based lip reading.
- **Key numbers:** From the TMC version: 91% average for a single person speaking up to 6 words, and up to 74% with up to 3 people talking at once. Vocabulary of 33 words built from 14 syllables.
- **ClearWhisper relevance:** The only RF "lip reading" paper at a listed venue. Its viseme and syllable vocabulary design is relevant to closed-vocabulary VSR.

### mmSpy: Spying Phone Calls using mmWave Radars ✅
- **Authors:** Suryoday Basak, Mahanth Gowda
- **Venue:** IEEE S&P 2022
- **Link:** https://doi.org/10.1109/SP46214.2022.9833568
- **Summary:** Off-the-shelf 77 GHz and 60 GHz radars sense earpiece vibrations of about 7 µm during phone calls. Domain adaptation lets the model train on synthesised radar data.
- **Key numbers:** End-to-end accuracy of 83% down to 44% on digits and keywords, over 1–6 ft. Audio reconstruction is also demonstrated.

### mmEve: Eavesdropping on Smartphone's Earpiece via COTS mmWave Device ✅
- **Authors:** Chao Wang, Feng Lin, Tiantian Liu, Kaidi Zheng, Zhibo Wang, Zhengxiong Li, Ming-Chun Huang, Wenyao Xu, Kui Ren
- **Venue:** ACM MobiCom 2022
- **Link:** https://doi.org/10.1145/3495243.3560543
- **Summary:** Remote, motion-resilient earpiece eavesdropping. Dynamic clutter suppression removes the effect of the user moving, and GAN denoising extends the range.
- **Key numbers:** More than 2 m, extended to 6–8 m with GAN denoising. 23 phone models from Samsung, Huawei, Apple and others. 18 mW radar.

### Privacy Leakage via Speech-induced Vibrations on Room Objects through Remote Sensing based on Phased-MIMO ✅
- **Authors:** Cong Shi, Tianfang Zhang, Zhaoyi Xu, Shuping Li, Donglin Gao, Changming Li, Athina Petropulu, Chung-Tse Michael Wu, Yingying Chen
- **Venue:** ACM CCS 2023
- **Link:** https://doi.org/10.1145/3576915.3616634
- **Summary:** A commercial 77 GHz radar with transmit and receive beamforming focuses on everyday room objects (paper bags, plastic bins) to sense airborne-speech vibrations. It automatically picks the most responsive object.
- **Key numbers:** 40 speakers, 5 objects, digits. 88–98% with speech labels and 64–86% without. Through the wall: 81–94% and 58–74%.
- **ClearWhisper relevance:** Its "pick the most responsive object" step is analogous to choosing the best region of interest (ROI) in a video for visual-microphone extraction.

### EchoLLM: LLM-Augmented Acoustic Eavesdropping Attack on Bone Conduction Headphones with mmWave Radar ✅
- **Authors:** Xin Yao, Kecheng Huang, Yimin Chen, Jiawei Guo, Jie Tang, Ming Zhao
- **Venue:** USENIX Security 2025
- **Link:** https://www.usenix.org/conference/usenixsecurity25/presentation/yao-xin
- **Summary:** Radar picks up audio leaking from bone-conduction headphones. Weak signals are decoded by a multimodal ASR that also takes the victim's own speech as context.
- **Key numbers:** WER as low as 5.23%.
- **ClearWhisper relevance:** Strong evidence that adding context, or an LLM, to the decoder rescues very noisy side-channel signals. This is the same idea as fusing lip-reading hypotheses with an LLM or with audio from elsewhere in the video.

### UWHear: Through-wall Extraction and Separation of Audio Vibrations Using Wireless Signals ✅ *(venue verified; numbers not checked)*
- **Authors:** Ziqi Wang, Zhe Chen, Akash Deep Singh, Luis Garcia, Jun Luo, Mani B. Srivastava
- **Venue:** ACM SenSys 2020
- **Link:** https://doi.org/10.1145/3384419.3430772
- **Summary:** UWB radar recovers and separates several sound sources through walls.

### Sound of Interference: Electromagnetic Eavesdropping Attack on Digital Microphones Using Pulse Density Modulation ✅
- **Authors:** Arifu Onishi, S. Hrushikesh Bhupathiraju, Rishikesh Bhatt, Sara Rampazzi, Takeshi Sugawara
- **Venue:** USENIX Security 2025
- **Link:** https://www.usenix.org/conference/usenixsecurity25/presentation/onishi
- **Summary:** PDM MEMS microphones in laptops and smart speakers radiate their bitstream. Every harmonic carries audio that FM demodulation can recover. Leakage can appear when the loudspeaker is active even if the mic is disabled in the OS.
- **Key numbers:** 94.2% spoken-digit accuracy at up to 2 m, through a 25 cm concrete wall. OpenAI speech-to-text, run directly on the EM-recovered audio, reached at most 14% transcription error on Harvard Sentences. A copper-tape antenna works too. Proposed defence: clock randomisation.
- **ClearWhisper relevance:** Shows that off-the-shelf ASR such as Whisper or the OpenAI API can transcribe side-channel audio without retraining once the signal is clean enough. This supports ClearWhisper's design of "recover/enhance → feed Whisper".

### Injected and Leaked: Actively Inducing Side-Channel Leakage Using Electromagnetic Injection and Hardware Nonlinearity (InjectEave) ✅
- **Authors:** Haoran Yan, Ziyu Shao, Shuhao Zhang, Qinhong Jiang, Yan Long
- **Venue:** USENIX Security 2026
- **Link:** https://www.usenix.org/system/files/usenixsecurity26-yan-haoran.pdf
- **Summary:** Injected RF carriers are modulated by nonlinear components (amplifiers, ADCs, power converters), which up-convert audio into measurable emissions.
- **Key numbers:** Eavesdrops on wired and wireless headphone audio from up to 30 m, and through walls. Also demonstrates manipulating landline calls.

**Adjacent RF work at venues outside the requested list** (verified via Crossref; listed for completeness only):
- mmPhone, INFOCOM 2022, https://doi.org/10.1109/INFOCOM48880.2022.9796806
- Wavesdropper (through-wall throat vibration), IMWUT 2022, https://doi.org/10.1145/3534592
- mmSpeech, "We Can Hear You with mmWave Radar!", IMWUT 2025, https://doi.org/10.1145/3770708
- I Spy You (continuous speech from smartphone IMU), IMWUT 2022, https://doi.org/10.1145/3569486
- Radio2Text (mmWave streaming ASR), IMWUT 2023, https://doi.org/10.1145/3610873

---

## 5. Other physical channels

| Paper | Venue | Summary and key numbers | Link |
|---|---|---|---|
| **Hard Drive of Hearing: Disks that Eavesdrop with a Synthesized Microphone.** Kwong, Xu, Fu ✅ | IEEE S&P 2019 | The HDD head's position-error signal acts as a microphone. A song recovered this way was recognised by Shazam, and speech intelligibility was measured. Secondary summaries say it needs about 90 dBA ⚠️. Mitigations are proposed. | https://doi.org/10.1109/SP.2019.00008 |
| **Spying with Your Robot Vacuum Cleaner: Eavesdropping via Lidar Sensors (LidarPhone).** Sami, Dai, Tan, Roy, Han ✅ | ACM SenSys 2020 | Repurposes the rotating lidar of a Xiaomi Roborock (rotation stopped, raw intensity read) to sense object vibration. Up to 91% digit classification (poster abstract). Music classification is also reported. | https://doi.org/10.1145/3384419.3430781 |
| **A Fly on the Wall: Exploiting Acoustic Side-Channels in Differential Pressure Sensors (BaroVox).** Achamyeleh, Fakih, Garcia, Barua, Al Faruque ✅ | ACSAC 2024 | Building and cleanroom pressure sensors pick up speech from nearby speakers and intercoms. WER 0.29 for manual recognition after spectral subtraction, and 90.51% keyword accuracy for automatic recognition. | https://doi.org/10.1109/ACSAC63791.2024.00034 |

---

## 6. Defences

### EveGuard: Defeating Vibration-based Side-Channel Eavesdropping with Audio Adversarial Perturbations ✅
- **Authors:** Jung-Woo Chang, Ke Sun, David Xia, Xinyu Zhang, Farinaz Koushanfar
- **Venue:** IEEE S&P 2025
- **Link:** https://arxiv.org/abs/2411.10034
- **Summary:** A software defence that adds adversarial perturbations to audio before playback. The perturbations are optimised end to end through a domain-translation model that predicts what the eavesdropper will see (mmWave, accelerometer or optical). Few-shot learning reduces the data needed. The authors test three adaptive attacks.
- **Key numbers:** More than 97% protection against audio classifiers, and reconstruction is significantly degraded. A user study with 24 people found the perturbed audio indistinguishable.
- **ClearWhisper relevance:**
  - The same approach could be used against ClearWhisper: adversarial audio or video that breaks its recovery.
  - For the opposite case, where a user wants protection, this is the template for a "make my video un-lip-readable" feature.

**Other defences proposed inside attack papers:**
- Inaudible masking tones: IMMERSPY.
- Clock randomisation for PDM microphones: Sound of Interference.
- Rolling-shutter, lens-locking and OIS-spring changes: Side Eye.
- Restricting high-rate stabilisation metadata to system apps: CamEar, preprint.
- Ultrasonic aliasing and firmware checks: Hard Drive of Hearing.
- Android's 200 Hz IMU cap, which STAG and CamEar get around.

**Gap: anti-lip-reading video obfuscation.** I found no paper at any listed security venue proposing adversarial or other obfuscation of mouth regions against visual speech recognition, and none on privacy-preserving video that targets lip reading. The closest are:
- The LipNet attack paper (section 7), which shows such perturbations work.
- A non-peer-reviewed Technical Disclosure Commons defensive publication on redacting lip-readable regions in security video (https://www.tdcommons.org/dpubs_series/13262/). It is not an academic paper and is listed only as a pointer. It notes that perturbations do not stop human lip readers, so an opaque mask stays the default.

---

## 7. Attacks on lip-reading, AVSR and ASR models; deepfakes

### Adversarial Attacks Against LipNet: End-to-End Sentence Level Lipreading ✅
- **Authors:** Mahir Jethanandani, Derek Tang
- **Venue:** IEEE Security and Privacy Workshops (SPW) 2020
- **Link:** https://doi.org/10.1109/SPW50608.2020.00020
- **Summary:** Applies FGSM, iterative L∞ FGSM, and L2 Carlini-Wagner attacks to video input for LipNet, trained on the GRID corpus.
- **Key numbers:** Targeted attacks make LipNet "subtitle anything" with more than 99% similarity to the target text.
- **ClearWhisper relevance:**
  - The lip-reading fallback (Auto-AVSR) can be manipulated. Treat VSR output as low-trust and show calibrated confidence.
  - The same method can serve as a user-side anti-lip-reading filter.

### Can I Hear Your Face? Pervasive Attack on Voice Authentication Systems with a Single Face Image (Foice) ✅
- **Authors:** Nan Jiang, Bangjie Sun, Terence Sim, Jun Han
- **Venue:** USENIX Security 2024
- **Link:** https://www.usenix.org/conference/usenixsecurity24/presentation/jiang-nan
- **Summary:** Synthesises a victim's voice from a single face photo. It learns the face-correlated voice features and samples the face-independent part from a Gaussian.
- **Key numbers:** 10 offline participants plus an online set of 1,029 people. All 8 voice-authentication systems tested were fooled, including WeChat Voiceprint and Microsoft Azure.
- **ClearWhisper relevance:**
  - A face-to-voice model could make a "silent video → synthetic audio" mode sound like the speaker. The same thing is a deepfake risk, so do not ship voice cloning.
  - Shows the voice/face correlation that AVSR models implicitly use.

### LaserAdv: Laser Adversarial Attacks on Speech Recognition Systems ✅
- **Authors:** Guoming Zhang, Xiaohui Ma, Huiting Zhang, Zhijie Xiang, Xiaoyu Ji, Yanni Yang, Xiuzhen Cheng, Pengfei Hu
- **Venue:** USENIX Security 2024
- **Link:** https://www.usenix.org/conference/usenixsecurity24/presentation/zhang-guoming
- **Summary:** Laser-injected adversarial perturbations are layered onto live speech so that the ASR outputs a target command.
- **Key numbers:** One universal perturbation maps any of 12,260 commands to the target with 100% success on DeepSpeech, 92% on Whisper and 88% on iFlytek. Range up to 120 m.
- **ClearWhisper relevance:** Whisper, ClearWhisper's audio path, is vulnerable to targeted adversarial audio. Calibration and audio-visual consistency checks are a sensible mitigation.

**Deepfake lip-sync detection and AVSR robustness (non-security venues, verified via Crossref).** None appeared at the requested security venues:
- Agarwal, Farid, Fried, Agrawala, *Detecting Deep-Fake Videos from Phoneme-Viseme Mismatches*, CVPRW 2020. https://doi.org/10.1109/CVPRW50498.2020.00338
- Bohacek, Farid, *Lost in Translation: Lip-Sync Deepfake Detection from Audio-Video Mismatch*, CVPRW 2024. https://doi.org/10.1109/CVPRW63382.2024.00435. Compares an ASR transcript with a lip-reading transcript. ClearWhisper could run this check directly, since it will have both streams.
- Liu et al., *Lips Are Lying* (LipFD), NeurIPS 2024. https://arxiv.org/abs/2401.15668
- Ma, Petridis, Pantic, *Detecting Adversarial Attacks on Audiovisual Speech Recognition*, ICASSP 2021. https://doi.org/10.1109/ICASSP39728.2021.9413661. Uses the audio-visual synchrony score as a detector.
- *Are Modern Speech Enhancement Systems Vulnerable to Adversarial Attacks?* Makarov, Schönherr, Gerkmann, arXiv 2509.21087 ⚠️ (preprint, no venue). Targeted attacks on predictive and diffusion speech enhancement. Relevant if ClearWhisper adds a denoiser in front of Whisper.

---

## 8. Survey

- **SoK: Acoustic Side Channels.** Ping Wang, Shishir Nagaraja, Aurélien Bourquard, Haichang Gao, Jeff Yan. ACM Computing Surveys 2026 ✅. https://doi.org/10.1145/3778350. A journal SoK, not one of the listed venues. It is the best single index to the whole area.

---

## 9. Takeaways for ClearWhisper

1. **Main silent-video path.** For ordinary 24–60 fps footage of a person talking, lip reading (VSR/AVSR) remains the realistic route. Visual-microphone recovery needs high frame rates, a rolling-shutter trick, or a camera physically coupled to a loud source (Visual Microphone FAQ; Side Eye threat model).
2. **Optional experimental "vibration mode".** Steps to reuse:
   - Phase-based motion extraction with per-row rolling-shutter timing (Visual Microphone, Side Eye).
   - Non-uniform-sampling correction plus Wiener and neural spectrogram filtering (Mic-E-Mouse).
   - Spectrogram reconstruction or bandwidth extension (AccEar cGAN; VibSpeech, which uses a short clean sample of the speaker).
   - Then Whisper. Sound of Interference shows off-the-shelf ASR works on clean-enough side-channel audio.
   - Also check embedded gyro or stabilisation metadata tracks (CamEar).
3. **Decoding with context.** EchoLLM's 5.23% WER from weak radar data, achieved by conditioning ASR on context, supports adding LLM rescoring or context to lip-reading output.
4. **Synthetic training data.** Use TTS-generated data (IMMERSPY) or physics-simulated data (CamEar S2L).
5. **Trust and robustness.** Lip readers (LipNet) and Whisper (LaserAdv) can both be steered adversarially, and deepfakes can fake lip motion and voice (Foice). Report calibrated confidence. Consider an audio-vs-lip transcript consistency flag (Bohacek & Farid). Mark the output as unsuitable as sole forensic evidence.
6. **Ethical and legal risk.** The academic security community treats every method above as an attack on speech privacy, and most papers end with defences. A tool that turns silent CCTV, video-call or smart-glasses footage into text does exactly what these papers warn about, aimed at camera footage instead of sensors. Before shipping the lip-reading fallback, consider:
   - Consent and provenance checks.
   - Refusing or flagging footage of third parties.
   - Logging.
   - A legal review of wiretap, eavesdropping and biometric-data laws in target jurisdictions. These are general cautions, not legal advice. I did not research specific statutes.
7. **Research gap.** No listed security venue has a paper on (a) camera lip reading as an eavesdropping attack, (b) anti-lip-reading obfuscation, or (c) lip reading from VR avatar or Persona mouths. Any ClearWhisper threat-model write-up would be treading new ground and should be conservative.

## Not included or unverified
- EarSpy (smartphone ear-speaker accelerometer), *Practical Earphone Eavesdropping with Built-in Motion Sensors* (ICPADS 2023) and *I Can Hear You Without a Microphone* (INFOCOM 2023). All exist, but none is at a requested venue.
- *Who Speaks What from Afar* (arXiv 2512.09285) and mmWave-Whisper (arXiv 2410.17457). Preprints only; venue not confirmed.
- Ba et al., *Accelerometer-based smartphone eavesdropping*, MobiCom 2020 (https://doi.org/10.1145/3372224.3417323). Crossref record only; appears to be a companion to AccelEve. Content not checked.
