# G20 conferences, matched to the test conditions

The same matching for the World Economic Forum and the European Central Bank is in `docs/notes/WEF_ECB.md`.

ClearWhisper's meeting tests use one picture three ways: a close microphone, the same picture with a distant room microphone, and the same picture with the sound removed. Public G20 coverage does not publish those three tracks. A livestream is usually a podium microphone cut against wide shots, so a face at the far side of the table can be on screen while the sound is still a clean lectern mic.

The recordings below are the public ones that come closest. Four presidencies are enough to see the pattern: New Delhi 2023, Rio de Janeiro 2024, Johannesburg 2025, and Doral 2026. None of these files are in this repository. The broadcasters keep their own terms, and a summit feed is not the same thing as the AMI corpus, whose participants agreed to the recording.

## What "similar" can mean here

| ClearWhisper condition | What the AMI clip actually is | What a G20 feed can stand in for |
|---|---|---|
| At a distance | Array1-01, a room microphone on the same minute as the close microphones | A feed explicitly marked floor audio: the room, or the speaker's own mic with no interpreter laid on top. Still often a lectern mic, so it is cleaner than AMI's room mic. |
| Close-up, poor audio | Close-up camera, distant or noisy sound of the person who is talking | A press gaggle, or a floor-audio briefing where the shot stays on the speaker. Overlap, room tone, and several voices. |
| Close-up, no audio | The close-up of a person who is talking, soundtrack removed, human transcript kept | Arrival and handshake shots, where the face is near the camera and nobody is giving a speech. Or any close podium speech with the sound removed and the English transcript kept as the reference. |

A wide shot of the leaders' table, with the sound taken from whoever is at the microphone, matches a different failure the project already measured. In AMI meeting TS3003a the speaker was at the whiteboard and off camera. On a G20 wide shot the people who are not speaking are small in the frame, and the words belong to someone else. That is the case for lip reading a face that is not the one on the microphone. It is not a distant-microphone test.

## At a distance, and the matched cleaner feed

India's presidency published the same briefings twice. Floor audio is the room without the English interpreter. English audio is the cleaner feed. Same event, two soundtracks. That is the only G20 pair found that lines up with AMI's clean versus room-mic design, with the limit that a press-conference floor mic is not as far away as AMI's Array1-01.

| Event | Floor / room | Cleaner feed |
|---|---|---|
| Press briefing by the G20 presidency, New Delhi, 9 September 2023 | [Floor audio, 1:03:21](https://www.youtube.com/watch?v=h9NBtUn_11A) | [English audio, 1:04:26](https://www.youtube.com/watch?v=7f7HwVYK--s) |
| Pre-summit briefing, 8 September 2023 | [Floor audio, 57:12](https://www.youtube.com/watch?v=lSWA0Ai6FFM), and the [MEA floor copy, 57:28](https://www.youtube.com/watch?v=ZBvJp_Mb_K4) | [English audio, 55:47](https://www.youtube.com/watch?v=NRpHGTODht0) |
| Inaugural session, 9 September 2023 | [Floor audio, 9:10](https://www.youtube.com/watch?v=AsPVuXRARl4) | An English-labelled edit exists and is a different length, so it is not a safe twin of this file |

The MEA floor copy of the pre-summit briefing is the spokesperson speaking English in the room. The automatic transcript is intelligible. Use it as "press room, original microphone," and use the English-audio file as the reference text. Do not treat the floor file as if it were a gallery microphone at the back of a hall.

Other sessions are podium or host-broadcast mixes. They are the distant *picture*, with close *sound*:

- Rio de Janeiro, 18 November 2024, session 2. [Reuters, 3:12:33](https://www.youtube.com/watch?v=JwqoFNwnquo). Lula's own remarks from that session, in English, are a separate close recording: [G20 Brasil, 7:09](https://www.youtube.com/watch?v=aMCYD_6HD04).
- Johannesburg, 22 November 2025, leaders' summit. [G20 channel, 2:43:00](https://www.youtube.com/watch?v=23GdBbCYNkU). A long host feed with member statements is [GB News, 10:42:40](https://www.youtube.com/watch?v=lTCdliiKhT8). The European Commission audiovisual item [I-281246](https://audiovisual.ec.europa.eu/en/media/video/I-281246) is the closing ceremony in the original language, 13:01, Ramaphosa speaking.
- Doral, 14–15 December 2026. [White House plenary, 15 December, 1:33:04](https://www.youtube.com/watch?v=RlL2907AGDU), with an official transcript on the same page. The longer pool of the 14 December plenary is [CNBC, 3:45:30](https://www.youtube.com/watch?v=IXOwv3Ks6-U). Day 2 as carried by a host broadcaster is [Reuters, 8:01:19](https://www.youtube.com/watch?v=ipETbCMWdDY).

## Close-up, poor audio

The Doral press gaggle is the clearest public example. The shot is a few feet from the speaker, several reporters talk at once, and the microphone is a handheld press mic rather than a lectern feed.

- [President Trump gaggles with the press during the 2026 G20, 3:39](https://www.youtube.com/watch?v=5xeUL-6lu-g). The White House page has an automatic English transcript, which is rough in the same way the audio is rough. That transcript is a draft to correct, not a reference.

The New Delhi floor-audio briefings above are the longer version of the same idea: one speaker, medium close shot, room microphone, questions from the floor. The English-audio twin is the reference.

## Close-up, no usable speech

These are faces near the camera, with crowd noise, music, or a greeting, and no speech to transcribe. They are the picture side of the no-audio condition. They have no word reference, so they can test face tracking and the review window, and they cannot test word error.

- New Delhi arrivals, 9 September 2023. [G20 channel, 1:13:06](https://www.youtube.com/watch?v=7rm2Kl8SdBQ). [MEA copy, 1:12:25](https://www.youtube.com/watch?v=C2Iw63cqs0g).
- Doral clubhouse arrivals, 14 December 2026. [The National Desk, 1:40:28](https://www.youtube.com/watch?v=HZq3HMTfrhE).
- [2026 G20 welcome ceremony, 0:43](https://www.youtube.com/watch?v=NxGB2sChErg). Music and a greeting, no speech.
- [G20 banquet remarks, 3:35](https://www.youtube.com/watch?v=DxP6RUHF9_o). A short toast. Faces at the table are close, and for most of them the voice is someone else's. That is a mismatch test, not a silent close-up of the person who is speaking.

To build the AMI no-audio condition from a G20 speech, take a close recording that has a transcript, keep the picture, and drop the sound. The two that already carry a transcript are the [White House plenary of 15 December 2026](https://www.youtube.com/watch?v=RlL2907AGDU) and [Lula's session 2 remarks](https://www.youtube.com/watch?v=aMCYD_6HD04). The words in the transcript are the reference. The lips are the only signal left. That is the comparison `data/real/no_audio/` was built to make.

## What was left out on purpose

A closed leaders' session in Johannesburg was broadcast for about two minutes because the room microphones and cameras were left on. That is real distant, overlapping conference audio. It is a private meeting the participants had not agreed to publish. ClearWhisper's own rule is to use video of people who have agreed to it. That clip is not a candidate.

News packages, commentary channels, and subtitled recuts mix voice-over with the room. They are not usable as either the soundtrack or the picture.

## If a clip is imported later

Keep it out of git, the same way AMI and GRID are kept out. `data/` is already ignored. A useful import is one event cut three ways, named like the AMI folders:

- `clean/` from the English or podium feed, with the transcript beside it
- `poor_audio/` from the floor feed of that same stretch
- `no_audio/` the clean picture with the soundtrack removed, same transcript

Without a human transcript, the clip can be watched in the review window and cannot be scored. The G20 leaders' declarations are policy text, not transcripts of what was said on the day.
