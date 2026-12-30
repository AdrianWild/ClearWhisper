# Conference recordings, matched to the test conditions

ClearWhisper's meeting tests use one picture three ways: a close microphone, the same picture with a distant room microphone, and the same picture with the sound removed. Public conference feeds rarely publish those three tracks. A livestream is usually a podium microphone cut against wide shots, so a face at the far side of the table can be on screen while the sound is still a clean lectern mic.

This note covers G20 sessions, World Economic Forum panels, and European Central Bank press conferences. None of these files are in this repository. The broadcasters keep their own terms, and a summit feed is not the same thing as the AMI corpus, whose participants agreed to the recording.

## What "similar" can mean here

| ClearWhisper condition | What the AMI clip actually is | What a public feed can stand in for |
|---|---|---|
| At a distance | Array1-01, a room microphone on the same minute as the close microphones | A feed explicitly marked floor audio: the room, or the speaker's own mic with no interpreter laid on top. Still often a lectern mic, so it is cleaner than AMI's room mic. |
| Close-up, poor audio | Close-up camera, distant or noisy sound of the person who is talking | A press gaggle, or a question from the floor. Overlap, room tone, and several voices. |
| Close-up, no audio | The close-up of a person who is talking, soundtrack removed, human transcript kept | Arrival shots, where the face is near the camera and nobody is giving a speech. Or a close speech with the sound removed and the transcript kept as the reference. |

A wide shot of a leaders' table, with the sound taken from whoever is at the microphone, matches a different failure the project already measured. In AMI meeting TS3003a the speaker was at the whiteboard and off camera. On a wide shot the people who are not speaking are small in the frame, and the words belong to someone else. That is the case for lip reading a face that is not the one on the microphone. It is not a distant-microphone test.

## G20

Four presidencies are enough to see the pattern: New Delhi 2023, Rio de Janeiro 2024, Johannesburg 2025, and Doral 2026.

### At a distance, and the matched cleaner feed

India's presidency published the same briefings twice. Floor audio is the room without the English interpreter. English audio is the cleaner feed. Same event, two soundtracks. That is the only G20 pair found that lines up with AMI's clean versus room-mic design, with the limit that a press-conference floor mic is not as far away as AMI's Array1-01.

| Event | Floor / room | Cleaner feed |
|---|---|---|
| Press briefing by the G20 presidency, New Delhi, 9 September 2023 | [Floor audio, 1:03:21](https://www.youtube.com/watch?v=h9NBtUn_11A) | [English audio, 1:04:26](https://www.youtube.com/watch?v=7f7HwVYK--s) |
| Pre-summit briefing, 8 September 2023 | [Floor audio, 57:12](https://www.youtube.com/watch?v=lSWA0Ai6FFM), and the [MEA floor copy, 57:28](https://www.youtube.com/watch?v=ZBvJp_Mb_K4) | [English audio, 55:47](https://www.youtube.com/watch?v=NRpHGTODht0) |
| Inaugural session, 9 September 2023 | [Floor audio, 9:10](https://www.youtube.com/watch?v=AsPVuXRARl4) | An English-labelled edit exists and is a different length, so it is not a safe twin of this file |

The MEA floor copy of the pre-summit briefing is the spokesperson speaking English in the room. The automatic transcript is intelligible. Use it as "press room, original microphone," and use the English-audio file as the reference text. Do not treat the floor file as if it were a gallery microphone at the back of a hall.

Other sessions are podium or host-broadcast mixes. They are the distant picture, with close sound:

- Rio de Janeiro, 18 November 2024, session 2. [Reuters, 3:12:33](https://www.youtube.com/watch?v=JwqoFNwnquo). Lula's own remarks from that session, in English, are a separate close recording: [G20 Brasil, 7:09](https://www.youtube.com/watch?v=aMCYD_6HD04).
- Johannesburg, 22 November 2025, leaders' summit. [G20 channel, 2:43:00](https://www.youtube.com/watch?v=23GdBbCYNkU). A long host feed with member statements is [GB News, 10:42:40](https://www.youtube.com/watch?v=lTCdliiKhT8). The European Commission audiovisual item [I-281246](https://audiovisual.ec.europa.eu/en/media/video/I-281246) is the closing ceremony in the original language, 13:01, Ramaphosa speaking.
- Doral, 14–15 December 2026. [White House plenary, 15 December, 1:33:04](https://www.youtube.com/watch?v=RlL2907AGDU), with an official transcript on the same page. The longer pool of the 14 December plenary is [CNBC, 3:45:30](https://www.youtube.com/watch?v=IXOwv3Ks6-U). Day 2 as carried by a host broadcaster is [Reuters, 8:01:19](https://www.youtube.com/watch?v=ipETbCMWdDY).

### Close-up, poor audio

The Doral press gaggle is the clearest public example. The shot is a few feet from the speaker, several reporters talk at once, and the microphone is a handheld press mic rather than a lectern feed.

- [President Trump gaggles with the press during the 2026 G20, 3:39](https://www.youtube.com/watch?v=5xeUL-6lu-g). The White House page has an automatic English transcript, which is rough in the same way the audio is rough. That transcript is a draft to correct, not a reference.

The New Delhi floor-audio briefings above are the longer version of the same idea: one speaker, medium close shot, room microphone, questions from the floor. The English-audio twin is the reference.

### Close-up, no usable speech

These are faces near the camera, with crowd noise, music, or a greeting, and no speech to transcribe. They can test face tracking and the review window, and they cannot test word error.

- New Delhi arrivals, 9 September 2023. [G20 channel, 1:13:06](https://www.youtube.com/watch?v=7rm2Kl8SdBQ). [MEA copy, 1:12:25](https://www.youtube.com/watch?v=C2Iw63cqs0g).
- Doral clubhouse arrivals, 14 December 2026. [The National Desk, 1:40:28](https://www.youtube.com/watch?v=HZq3HMTfrhE).
- [2026 G20 welcome ceremony, 0:43](https://www.youtube.com/watch?v=NxGB2sChErg). Music and a greeting, no speech.
- [G20 banquet remarks, 3:35](https://www.youtube.com/watch?v=DxP6RUHF9_o). A short toast. Faces at the table are close, and for most of them the voice is someone else's. That is a mismatch test, not a silent close-up of the person who is speaking.

To build the AMI no-audio condition from a G20 speech, take a close recording that has a transcript, keep the picture, and drop the sound. The two that already carry a transcript are the [White House plenary of 15 December 2026](https://www.youtube.com/watch?v=RlL2907AGDU) and [Lula's session 2 remarks](https://www.youtube.com/watch?v=aMCYD_6HD04).

### Left out on purpose

A closed leaders' session in Johannesburg was broadcast for about two minutes because the room microphones and cameras were left on. That is real distant, overlapping conference audio. It is a private meeting the participants had not agreed to publish. ClearWhisper's own rule is to use video of people who have agreed to it. That clip is not a candidate.

News packages, commentary channels, and subtitled recuts mix voice-over with the room. They are not usable as either the soundtrack or the picture.

## World Economic Forum and the European Central Bank

Neither publishes the AMI pair, one picture with a close mic and the same picture with a room mic.

| | World Economic Forum, Davos | European Central Bank |
|---|---|---|
| Close, usable speech | A panel at a table, lapel or table microphones, several people taking turns. This is the nearest public cousin of an AMI meeting. | The monetary-policy statement. One speaker, a lectern microphone, face large in the frame, and a transcript the ECB edits itself. |
| Poor or distant sound | The question from the floor inside that same session. The questioner is off to the side and on a weaker microphone. | The journalists in the room during questions. Their microphones are thinner than the lectern. A journalist on a video link is a face that does not belong to the voice in the room. |
| Close-up, no speech to score | The official sessions do not include an arrival line. News packages from the Davos street add a narrator and are not usable. | The Sintra award and group photograph. Faces are close. The speech is a few names and a handshake. Stills of the same events are on the ECB photo pages and have no sound at all. |

A Davos panel is cleaner than AMI's room microphone. An ECB statement is cleaner than AMI's close microphones. Use them as the easy end of the range, and use the questions as the poor stretch. Do not describe either feed as a gallery microphone at the back of a hall.

### World Economic Forum

The channel is the World Economic Forum's own. Sessions from the 2026 Annual Meeting, 19–23 January, Davos:

- [Governments as Economic Super Actors, 49:03](https://www.youtube.com/watch?v=b1VlI5dHEUg). Six people at a table. The moderator is in the room, the others answer in turn. The opening seconds are room tone and music before the first microphone is live.
- [Global Economic Outlook, 1:08:03](https://www.youtube.com/watch?v=BoY8urySInI). A longer panel of the same kind.
- [Welcoming remarks and special address, 42:51](https://www.youtube.com/watch?v=4WxFA0qwh5E). One speaker after another at a lectern, with applause between them. Close sound, and a pause where the face on screen may not be the person who spoke last.
- [Pre-Annual Meeting 2025 press conference, 40:30](https://www.youtube.com/watch?v=0QZme7Z3qfk). Questions from the room. This is the WEF file to use for poor audio.
- [Energy Transition Index 2026 press conference, 36:13](https://www.youtube.com/watch?v=AYsnA2wu1-U). Same shape, outside the Davos week.

The English automatic transcript on those pages is a draft. Davos also runs interpretation in the hall. The published video is the English mix, not a separate floor track and a separate English track. There is no twin pair of the kind New Delhi put out for the G20 briefings.

The 2024 Annual Meeting has the same split, if an older week is easier to keep: [welcoming remarks, 28:11](https://www.youtube.com/watch?v=5xS5IoyoGqg) for the lectern, and the press conferences on the [Davos 2024 playlist](https://www.youtube.com/playlist?list=PL7m903CwFUgmBTTYcuV2JDUfp-PcMBDMN).

Hallway interviews carried by news channels mix a narrator with the room. Leave those out.

### European Central Bank

The Governing Council press conference is the one to start with, because the words are already written down.

- 17 December 2026, Frankfurt. [Full press conference, 52:49](https://www.youtube.com/watch?v=NvpRSHl5ob4). [Statement only, 18:27](https://www.youtube.com/watch?v=XqN9vSBeHjA). The edited transcript, statement and questions, is [on the ECB site](https://www.ecb.europa.eu/press/press_conference/monetary-policy-statement/2026/html/ecb.is261217~6ec8abb070.en.html).
- 30 October 2025, Florence, away from Frankfurt. [Full press conference, 53:39](https://www.youtube.com/watch?v=iqKp01kk4_Y). Same format, a different room.
- The playlist of the series is [ECB Governing Council Press Conferences](https://www.youtube.com/playlist?list=PL5C2C2383444CDA3D).

The statement is the clean close-up. To build the AMI no-audio condition, keep that picture, drop the sound, and use the ECB transcript as the reference. That reference is the speaker's published text, not a forced alignment of a human transcript. The questions are spoken, not read, and the transcript there is still edited.

The poor stretch is the questions. Journalists in the room are farther from the microphone than Lagarde. Journalists on the video link are a second picture: the face on the link is the person talking, and the lectern face is not.

Sintra, the ECB Forum on Central Banking, is the conference rather than the press room.

- [Introductory speech, Christine Lagarde, 29 June 2026, 23:56](https://www.youtube.com/watch?v=kQBQ823hvyA). Lectern, original language, one face.
- [Day 1 of the forum, 6:39:02](https://www.youtube.com/watch?v=MPmtvWs4b98). The whole room. Speakers at the front are usable. People in the seats are small, and the words belong to the panel.
- [Award ceremony and group photo, 1 July 2026, 9:22](https://audiovisual.ec.europa.eu/en/media/video/I-291707). Faces come up to the front, names are read, then a photograph. Little continuous speech.
- [Closing remarks the same afternoon, 5:50](https://audiovisual.ec.europa.eu/en/media/video/I-291706).

ECB press photos of the forum and of the Frankfurt press conference have no audio. They can be used to see who was in the room. They cannot be scored.

WEF panels are the place to watch several people share one table, which is the AMI problem G20 podium feeds skip. ECB press conferences are the place to score a close, frontal, English talk against a transcript the institution publishes. The poor audio in both is the question from the floor, not a second microphone on the same speaker.

## If a clip is imported later

Keep it out of git, the same way AMI and GRID are kept out. A useful import is one event cut three ways, named like the AMI folders:

- `clean/` from the English or podium feed, with the transcript beside it
- `poor_audio/` from the floor feed of that same stretch
- `no_audio/` the clean picture with the soundtrack removed, same transcript

Without a human transcript, the clip can be watched in the review window and cannot be scored. The G20 leaders' declarations are policy text, not transcripts of what was said on the day. A clip earns a place in `data/` only after the soundtrack and the picture are the same stretch, and a transcript sits beside it.
