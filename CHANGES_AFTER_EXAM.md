# Changes after the exam

This table is used for the report section "Changes after the exam". Each row says what changed
compared with the proposal and the exam answers, and why.
`[ ]` marks values still to be filled in.

| What changed | Plan / exam answer | Final | Why |
|---|---|---|---|
| Test video location | Recorded on another day at a real DJ booth | Recorded in my room, seated at my desk in front of the webcam, session 2 (`me_s2_01`, one continuous take: about 9.5 s idle, the 14 s chorus choreography, then idle) | No access to a real DJ booth before the deadline. The desk hides the lower body, so the test keeps the performance framing |
| Training video location | My own clips recorded in the club room | Recorded in my room, session 1 | The club room was not available before the deadline |
| Test independence (my videos) | Different place and different day | Same room and same day, but a separate session about 5 hours later: different time, lighting, clothes and hair. The camera position is the same desk webcam | Both sets had to be recorded in my room on the deadline day. To keep the test set independent, I changed the conditions I could change; the camera stayed fixed because it is the performance camera. The same background may make the self test optimistic, so I report the YouTube test (2 unseen people) separately |
| MediaPipe API | MediaPipe Pose (legacy `mp.solutions.pose`, as in the course code) | Same 33-point Pose model through the Tasks API `PoseLandmarker` (fallback used only when `mp.solutions` is missing) | The installed mediapipe 1.0.1 no longer includes `mp.solutions`. The landmarks are the same 33 BlazePose points |
| Keypoint coordinates | Course code used world landmarks (metres, hip-centred) | Image landmarks converted to pixels (x·width, y·height), then shoulder-centre / shoulder-width normalization | Proposal design: normalization relative to the shoulders. The pixel conversion removes the aspect-ratio difference between 9:16 Shorts and 16:9 recordings |
| Window length | T = 30 frames (1 s, course default) | T = 15 frames (0.5 s), stride 2. All videos are resampled to 30 fps first (one test video is 24 fps). E3 compares T = 10 and T = 20 | The real choreography changes move every 0.5-1.5 s (DEVIL segments: mean 0.75 s, max 1.0 s). Windows crossing a label boundary are dropped, so with T = 30 there were 0 DEVIL windows. A shorter window also lowers the reaction delay on stage |
| Window stride | Course default 15 | 2 | The segments are short (0.5-1.5 s), so a small stride is needed to get enough windows. Windows from one video stay in one split, so this does not cause leakage |
| Labelling of YouTube videos | Label every video by hand | One video (yt_p01) labelled by hand on 0.5 s frames. The others were aligned to it by audio, then refined with the choreography (wrist trajectories, also mirrored), and checked by eye on side-by-side frame sheets | All challenge videos use the same song and choreography. Audio alone sometimes locked onto the wrong repetition of a bar (yt_p04: off by 1.77 s; wrist correlation 0.24 -> 0.80 after the refinement) |
| Performance camera setup | DJ booth, camera in front of the booth | A webcam in front of my desk, close-up: only the head, shoulders and arms are in the frame | This is how I will actually perform. In my webcam test recording the hips were never in the frame (MediaPipe visibility 0.03, versus 1.00 in the YouTube videos), and elbows, wrists and hand points were reliable only 71-82% of the time |
| Input points | Upper body 25 points (0-24, including the hips) | Upper body 23 points (0-22, no hips). The 25-point version is kept as experiment E6 | In the webcam setup the hip coordinates are guesses by MediaPipe and carry no information. In the YouTube training videos they are real, which would create a train/test mismatch |
| Off-screen points | Not planned | A point that is outside the image or has visibility < 0.5 is set to 0 and gets a reliability flag (an extra input channel), so the model can ignore it | A close-up webcam often cuts the elbows and hands. A guessed coordinate looks like a real one and would mislead the model |
| Lower-body masking augmentation | Copy of the videos with the lower body hidden, to imitate the DJ booth | Replaced by a keypoint-level "webcam-crop" augmentation: a virtual close-up frame around the shoulders, where points outside it are masked. The frame edges (in shoulder widths) were measured on my webcam recording. E7 turns it off | Same goal (imitate the performance framing), but cheaper and closer to the real setup. With it, the masking rate of the YouTube training data (elbows about 0.6-0.66, wrists 0.80-0.92) becomes close to the webcam (elbows 0.71, wrists 0.78) |
| My training clips (session 1) | About 5 s per clip, one move per clip; front and ±45° | One webcam take per class (DEVIL 24 s, ANGEL 34 s, BETWEEN 45 s, IDLE 26 s), front view only, with the move repeated. Move segments were cut from the keypoints with explicit rules written in `data/labels.csv` (e.g. DEVIL = both wrists > 0.3 shoulder widths above the shoulders). Rest poses and transitions are not used | Faster to record on the deadline day. The rules make the cutting reproducible. The ±45° views were dropped because the performance camera is a fixed desk webcam |
| IDLE data | Mixer / controller use and holding headphones | Sitting, talking, touching hair, holding the ear like headphones (no DJ equipment in the clip) | [ ] Recorded at my desk without the controller |
| Number of people | 3 YouTube people for training + 2 for test | [ ] yt_p01 and yt_p03 seem to be the same dancer (same room, same video edit), so they share the person id p01 | Person-level leakage rule: one person must not be in both train and test |
| Class definitions | As in the proposal | [ ] (same / changed to match the real choreography) | [ ] |

## Recording sessions (my own videos)

| Condition | Session 1 (train/val, `me_s1_*`) | Session 2 (test, `me_s2_*`) |
|---|---|---|
| Time of day | 17:24-17:32 | 22:17 (about 5 hours later) |
| Lighting | Daylight from the window | Evening, room light only |
| Clothes | Grey/black striped long-sleeve shirt, hair down | White/navy striped shirt, hair tied back |
| Camera position | Desk webcam, front (±45° dropped) | Same desk webcam, front |
| Recording style | One take per class (24-45 s), move repeated | One continuous take: idle, the chorus choreography once, idle (27 s). Labels: dance part synced from yt_p01 (wrist correlation 0.72), checked by eye; idle parts by hand |

## Consistency with the exam answers (checked by experiments)

| Exam answer | Checked by | Result |
|---|---|---|
| Q1: MLP first, then compare with LSTM; exam answer named a 1D CNN | E2, E8 | LSTM worse (test 63.7%). 1D CNN (E8) test 77.9% but validation 86.7% and ANGEL<->DEVIL errors 50 vs 27, so the MLP was kept |
| Q2: BETWEEN vs IDLE (headphones) confusion; ANGEL vs DEVIL confusion | `confusion_matrix_E0.png`, `errors_E0.csv` | Confirmed: BETWEEN<->IDLE 36 windows (top pair), ANGEL<->DEVIL 27 |
| Q2: domain gap between YouTube and the DJ setting | `test_acc_youtube` vs `test_acc_self` | E0: YouTube 68.7%, me 80.8% (my test shares my body and room, so it is optimistic) |
| Q3: preprocessing (normalization) matters | E1 | Confirmed: YouTube test 48.3% -> 68.7% with shoulder normalization |
| Q3: upper body only | E4 (33 pts), E6 (25 pts with hips) vs E0 (23 pts) | Confirmed on my video: 74.6% (33) / 77.7% (25) / 80.8% (23) |
| Webcam framing | E7 (no webcam-crop augmentation) | My video 76.9% without vs 80.8% with the crop |
| Exam: z added to separate BETWEEN from IDLE | E9 (no z) | Not confirmed: without z the confusion fell 36 -> 16 and validation rose to 98.1%. E9 is the final model |
| Exam: time is not an axis | E3a / E3b | Not confirmed: the model classifies 15-frame windows and T changes the result (T=10: 66.5%, T=20: 59.8%) |
