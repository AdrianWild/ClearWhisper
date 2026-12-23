# WEF and ECB, matched to the test conditions

Same question as `docs/notes/G20_CONFERENCES.md`: where a public conference resembles a close microphone, a distant or poor microphone, or a close-up with the speech removed. The World Economic Forum's Annual Meeting in Davos, and the European Central Bank's press conferences and Sintra forum, are the two that are worth opening next.

Neither publishes the AMI pair, one picture with a close mic and the same picture with a room mic. The files stay out of this repository.

## What each one is actually good for

| | World Economic Forum, Davos | European Central Bank |
|---|---|---|
| Close, usable speech | A panel at a table, lapel or table microphones, several people taking turns. This is the nearest public cousin of an AMI meeting. | The monetary-policy statement. One speaker, a lectern microphone, face large in the frame, and a transcript the ECB edits itself. |
| Poor or distant sound | The question from the floor inside that same session. The questioner is off to the side and on a weaker microphone. | The journalists in the room during questions. Their microphones are thinner than the lectern. A journalist on a video link is a face that does not belong to the voice in the room. |
| Close-up, no speech to score | The official sessions do not include an arrival line. News packages from the Davos street add a narrator and are not usable. | The Sintra award and group photograph. Faces are close. The speech is a few names and a handshake. Stills of the same events are on the ECB photo pages and have no sound at all. |

A Davos panel is cleaner than AMI's room microphone. An ECB statement is cleaner than AMI's close microphones. Use them as the easy end of the range, and use the questions as the poor stretch. Do not describe either feed as a gallery microphone at the back of a hall.

## World Economic Forum

The channel is the World Economic Forum's own. Sessions from the 2026 Annual Meeting, 19–23 January, Davos:

- [Governments as Economic Super Actors, 49:03](https://www.youtube.com/watch?v=b1VlI5dHEUg). Six people at a table. The moderator is in the room, the others answer in turn. The opening seconds are room tone and music before the first microphone is live. That short opening is the only stretch of the file that is not a close microphone.
- [Global Economic Outlook, 1:08:03](https://www.youtube.com/watch?v=BoY8urySInI). A longer panel of the same kind.
- [Welcoming remarks and special address, 42:51](https://www.youtube.com/watch?v=4WxFA0qwh5E). One speaker after another at a lectern, with applause between them. Close sound, and a pause where the face on screen may not be the person who spoke last.
- [Pre-Annual Meeting 2025 press conference, 40:30](https://www.youtube.com/watch?v=0QZme7Z3qfk). Questions from the room. This is the WEF file to use for poor audio.
- [Energy Transition Index 2026 press conference, 36:13](https://www.youtube.com/watch?v=AYsnA2wu1-U). Same shape, outside the Davos week.

The English automatic transcript on those pages is a draft. Davos also runs interpretation in the hall. The published video is the English mix, not a separate floor track and a separate English track. There is no twin pair of the kind New Delhi put out for the G20 briefings.

The 2024 Annual Meeting has the same split, if an older week is easier to keep: [welcoming remarks, 28:11](https://www.youtube.com/watch?v=5xS5IoyoGqg) for the lectern, and the press conferences on the [Davos 2024 playlist](https://www.youtube.com/playlist?list=PL7m903CwFUgmBTTYcuV2JDUfp-PcMBDMN).

Hallway interviews carried by news channels mix a narrator with the room. Leave those out. The same rule as the G20 note: a voice-over is neither the soundtrack nor the picture.

## European Central Bank

The Governing Council press conference is the one to start with, because the words are already written down.

- 17 December 2026, Frankfurt. [Full press conference, 52:49](https://www.youtube.com/watch?v=NvpRSHl5ob4). [Statement only, 18:27](https://www.youtube.com/watch?v=XqN9vSBeHjA). The edited transcript, statement and questions, is [on the ECB site](https://www.ecb.europa.eu/press/press_conference/monetary-policy-statement/2026/html/ecb.is261217~6ec8abb070.en.html).
- 30 October 2025, Florence, away from Frankfurt. [Full press conference, 53:39](https://www.youtube.com/watch?v=iqKp01kk4_Y). Same format, a different room.
- The playlist of the series is [ECB Governing Council Press Conferences](https://www.youtube.com/playlist?list=PL5C2C2383444CDA3D).

The statement is the clean close-up. To build the AMI no-audio condition, keep that picture, drop the sound, and use the ECB transcript as the reference. That reference is the speaker's published text, not a forced alignment of a human transcript, so it is a stronger check than the AMI word times for the statement itself. The questions are spoken, not read, and the transcript there is still edited.

The poor stretch is the questions. Journalists in the room are farther from the microphone than Lagarde. Journalists on the video link are a second picture: the face on the link is the person talking, and the lectern face is not. That is the mismatch case, the same shape as a G20 banquet toast while other people sit in frame.

Sintra, the ECB Forum on Central Banking, is the conference rather than the press room.

- [Introductory speech, Christine Lagarde, 29 June 2026, 23:56](https://www.youtube.com/watch?v=kQBQ823hvyA). Lectern, original language, one face.
- [Day 1 of the forum, 6:39:02](https://www.youtube.com/watch?v=MPmtvWs4b98). The whole room. Speakers at the front are usable. People in the seats are small, and the words belong to the panel.
- [Award ceremony and group photo, 1 July 2026, 9:22](https://audiovisual.ec.europa.eu/en/media/video/I-291707). Faces come up to the front, names are read, then a photograph. Little continuous speech. The European Commission audiovisual copy is marked original language.
- [Closing remarks the same afternoon, 5:50](https://audiovisual.ec.europa.eu/en/media/video/I-291706).

ECB press photos of the forum and of the Frankfurt press conference have no audio. They can be used to see who was in the room. They cannot be scored.

## What this adds, and what it does not

WEF panels are the place to watch several people share one table, which is the AMI problem G20 podium feeds skip. ECB press conferences are the place to score a close, frontal, English talk against a transcript the institution publishes. The poor audio in both is the question from the floor, not a second microphone on the same speaker.

Neither file is in git. A clip earns a place in `data/` only after the soundtrack and the picture are the same stretch, and a transcript sits beside it. Until then these are recordings to explore, not a new measured set.
