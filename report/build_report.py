# Builds the technical report from the course template (Final_Project_Report_Template.pptx).
# All numbers below come from results/experiments.csv, results/classification_report_*.txt,
# results/errors_*.csv, results/dataset_stats.txt and results/demo_fps.txt.
import copy, sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
TEMPLATE = Path(sys.argv[1])
OUT = Path(sys.argv[2])

BLUE = RGBColor(0x00, 0x67, 0xB4)
INK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x6B, 0x6B, 0x6B)
RED = RGBColor(0xC0, 0x28, 0x28)

prs = Presentation(str(TEMPLATE))
slides = list(prs.slides)
cover, contents, sec_tpl, thanks = slides[0], slides[1], slides[2], slides[6]
hdr_small = [sh for sh in sec_tpl.shapes if sh.name == "TextBox 5"][0]
hdr_title = [sh for sh in sec_tpl.shapes if sh.name == "TextBox 6"][0]
layout = sec_tpl.slide_layout


def set_text_keep_style(shape, text):
    tf = shape.text_frame
    p = tf.paragraphs[0]
    runs = p.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    for extra in tf.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)


new_slides = []


def new_slide(section, title):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        if ph.placeholder_format.type != 13:     # keep slide number only
            ph._element.getparent().remove(ph._element)
    for src in (hdr_small, hdr_title):
        s.shapes._spTree.append(copy.deepcopy(src._element))
    boxes = [sh for sh in s.shapes if sh.name in ("TextBox 5", "TextBox 6")]
    set_text_keep_style(boxes[0], section)
    set_text_keep_style(boxes[1], title)
    new_slides.append(s)
    return s


def tb(s, x, y, w, h, paras, size=11, color=INK):
    box = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(2)
    tf.margin_top = tf.margin_bottom = Pt(1)
    first = True
    for item in paras:
        if isinstance(item, str):
            item = {"t": item}
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(item.get("after", 3))
        runs = item["t"] if isinstance(item["t"], list) else [(item["t"], {})]
        prefix = item.get("bullet")
        if prefix:
            runs = [(prefix + " ", {"color": BLUE, "bold": True})] + runs
        for txt, o in runs:
            r = p.add_run()
            r.text = txt
            r.font.size = Pt(o.get("size", item.get("size", size)))
            r.font.bold = o.get("bold", item.get("bold", False))
            r.font.italic = o.get("italic", False)
            c = o.get("color", item.get("color", color))
            r.font.color.rgb = c
    return box


def table(s, x, y, w, rows, colw, size=9, row_h=14, header_fill=BLUE, bold_first_col=False):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Pt(x), Pt(y), Pt(w), Pt(row_h * nr)).table
    tot = sum(colw)
    for j, cw in enumerate(colw):
        gt.columns[j].width = Pt(w * cw / tot)
    for i, row in enumerate(rows):
        gt.rows[i].height = Pt(row_h)
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.margin_left = cell.margin_right = Pt(3)
            cell.margin_top = cell.margin_bottom = Pt(1.5)
            tf = cell.text_frame
            tf.word_wrap = True
            tf.paragraphs[0].text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            if i == 0:
                r.font.bold = True
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
            else:
                r.font.color.rgb = INK
                r.font.bold = bold_first_col and j == 0
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xF3, 0xF7, 0xFB) if i % 2 else RGBColor(0xFF, 0xFF, 0xFF)
    return gt


def img(s, path, x, y, w=None, h=None):
    if not Path(path).exists():
        return None
    kw = {}
    if w: kw["width"] = Pt(w)
    if h: kw["height"] = Pt(h)
    return s.shapes.add_picture(str(path), Pt(x), Pt(y), **kw)


def caption(s, x, y, w, text):
    tb(s, x, y, w, 14, [{"t": text, "size": 8.5, "color": GREY}])


# ------------------------------------------------------------------ cover
for sh in cover.shapes:
    if sh.name == "TextBox 10":
        set_text_keep_style(sh, "Final Project")
    if sh.name == "TextBox 11":
        set_text_keep_style(sh, "Becoming My Own VJ")
tb(cover, 53, 318, 700, 60, [
    {"t": "Ten Ten Tengoku Jigokukoku (天天天国地獄国): recognizing dance moves from a webcam to drive DJ stage visuals (ANGEL · DEVIL · BETWEEN · IDLE)", "size": 13, "color": RGBColor(0xFF, 0xFF, 0xFF)},
    {"t": "AI & Machine Learning, Section 01 · 송수빈 (20242186) · github.com/soupinsong/tententengokujigoku", "size": 11, "color": RGBColor(0xDD, 0xEE, 0xFF)},
])

S1 = "01  데이터셋  Dataset"
S2 = "02  모델과 실험  Model & Experiments"
S3 = "03  분석과 시각화  Analysis & Visualization"
S4 = "04  재현성  Reproducibility"

# ================================================================== 01 DATASET
s = new_slide(S1, "Why this problem: becoming my own VJ")
tb(s, 40, 120, 520, 380, [
    {"t": [("Where it started. ", {"bold": True, "color": BLUE}), ("Going to DJ events, I noticed the VJ: a second performer who plays the screen visuals live with the music. The visuals change the room as much as the sound does.", {})]},
    {"t": [("My situation. ", {"bold": True, "color": BLUE}), ("I DJ anisong / denpa sets and often dance the choreography of Ten Ten Tengoku Jigokukoku (天天天国地獄国, 'heaven-heaven-heaven, hell') behind the decks. I usually have no VJ.", {})]},
    {"t": [("Idea. ", {"bold": True, "color": BLUE}), ("A webcam watches my arms and switches the visuals itself: angel light for the heaven move, devil fire for the hell move, a split screen for the half-and-half move. I become my own VJ.", {})]},
    {"t": [("Where the fun comes from. ", {"bold": True, "color": BLUE}), ("The stage answers the performer: the audience sees the move and the screen react together, on the beat.", {})]},
    {"t": [("Task. ", {"bold": True, "color": BLUE}), ("Classify every 0.5 s window of upper-body keypoints into 4 classes, then drive the graphics. The test is a webcam at my desk, where only the head, shoulders and arms are visible.", {})]},
], size=12)
# pipeline
steps = ["Webcam video (1080p)", "MediaPipe Pose\n33 landmarks / frame", "Upper body 23 pts\nshoulder-normalized\n0.5 s window (15 frames)",
         "MLP classifier\nANGEL / DEVIL / BETWEEN / IDLE", "Smoothing\n(vote of 5, p < 0.6 → IDLE)", "Stage effects\n(bloom, rays, embers)"]
yy = 118
for i, st in enumerate(steps):
    b = s.shapes.add_shape(5, Pt(600), Pt(yy), Pt(320), Pt(52))
    b.fill.solid(); b.fill.fore_color.rgb = RGBColor(0xE8, 0xF1, 0xFA) if i % 2 == 0 else RGBColor(0xD6, 0xE7, 0xF6)
    b.line.fill.background()
    tf = b.text_frame; tf.word_wrap = True
    tf.paragraphs[0].text = ""
    lines = st.split("\n")
    for k, ln in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln; r.font.size = Pt(11 if k == 0 else 9.5); r.font.bold = k == 0
        r.font.color.rgb = BLUE if k == 0 else INK
    if i < len(steps) - 1:
        a = s.shapes.add_shape(36, Pt(752), Pt(yy + 53), Pt(16), Pt(7))   # down arrow
        a.rotation = 90
        a.fill.solid(); a.fill.fore_color.rgb = RGBColor(0x5B, 0xD1, 0xC8); a.line.fill.background()
    yy += 62

s = new_slide(S1, "Labels: why these four, and the rule for each")
table(s, 36, 112, 888, [
    ["Class", "Why I need it", "Rule (from keypoints)", "Ambiguous cases"],
    ["ANGEL", "The 'tengoku' (heaven) move → angel visual", "Symmetric: both arms spread like wings or raised; both wrists at or above the shoulders at a similar height", "Arms going up / down between moves: not labelled (dropped)"],
    ["DEVIL", "The 'jigoku' (hell) move → devil visual", "Verse 1: both hands above the head as horns (both wrists > 0.3 shoulder widths above the shoulders). Verse 2: both hands low in front of the chest, pointing down (added in E10)", "At first I kept only the horn pose; the verse-2 move was left out. This became a failure I found later (E10)"],
    ["BETWEEN", "The half-heaven half-hell move → split visual", "Asymmetric: arms crossed in an X at the chest (start of the choreography), one hand up, or one hand covering half of the face", "The X-cross is BETWEEN, as in my reference labelling of yt_p01"],
    ["IDLE", "Most of a DJ set is not dancing; without IDLE some graphic would always be on screen", "Not dancing: sitting, talking, touching hair, holding one ear like headphones", "Holding the ear is a hard negative: one hand next to the head looks like BETWEEN"],
], [1.1, 2.4, 4.2, 3.2], size=9.5, row_h=40, bold_first_col=True)
tb(s, 36, 360, 888, 140, [
    {"t": "Why the rules use arms and wrists only: MediaPipe Pose has almost no finger detail, so 'horns' or 'pointing down' are defined by where the wrists are relative to the head and shoulders.", "bullet": "•"},
    {"t": "Why 0.5 s labels: the choreography changes move every 0.5–1.5 s (DEVIL segments last 0.75 s on average), so a whole-video label is impossible. Every video is labelled by time segment (video, start, end, class) in data/labels.csv.", "bullet": "•"},
    {"t": "Wrong graphics hurt more than missing ones on stage, so uncertain moments fall back to IDLE (no effect).", "bullet": "•"},
], size=11)

s = new_slide(S1, "Data acquisition (1): YouTube videos, labelled frame by frame + audio")
tb(s, 36, 110, 470, 400, [
    {"t": "5 public challenge Shorts (URLs in data/sources.csv), downloaded with yt-dlp. 4 people: yt_p01 and yt_p03 are the same dancer, so they share one person id.", "bullet": "•"},
    {"t": "Problem: an older yt-dlp could no longer download YouTube. Fix: newest yt-dlp with a JavaScript runtime.", "bullet": "•"},
    {"t": "Problem: labelling every video by hand at 0.5 s is slow and inconsistent. Fix — label once, copy by sync:", "bullet": "•"},
    {"t": "1. I labelled ONE video (yt_p01) frame by frame on a 0.5 s grid: 14 segments.", "size": 10.5},
    {"t": "2. Audio: all videos use the same song, so I cross-correlated the audio onset envelopes (speed 0.85–1.35×) to find each video's offset.", "size": 10.5},
    {"t": "3. The song repeats the same bar, so audio alone sometimes locked onto the wrong repetition (yt_p04: off by 1.77 s).", "size": 10.5},
    {"t": "4. Pose: within ±2.5 s of the audio offset, I chose the offset whose wrist trajectories best match the reference (also mirrored). yt_p04 wrist correlation: 0.24 → 0.80.", "size": 10.5},
    {"t": "5. I checked every result by eye on side-by-side frame sheets (reference frame | target frame, every 0.5 s; right).", "size": 10.5},
    {"t": "The same method labelled my test video me_s2_01: the music was quiet in the room (audio peak z = 4.8, weak), but the dance matched the reference well (wrist correlation 0.72).", "bullet": "•"},
], size=11)
img(s, FIG / "sbs_crop.png", 520, 112, w=405)
caption(s, 520, 470, 405, "Side-by-side check of me_s2_01 (right of each pair) against the hand-labelled yt_p01 (left), with the label of that 0.5 s step.")

s = new_slide(S1, "Data acquisition (2): my own recordings, and why T = 15")
tb(s, 36, 110, 440, 250, [
    {"t": "Session 1 (train): one webcam take per class at my desk (DEVIL 24 s, ANGEL 34 s, BETWEEN 45 s, IDLE 26 s), moves repeated.", "bullet": "•"},
    {"t": "Segments were cut from the keypoints with explicit rules, written in labels.csv so the cut is reproducible (e.g. DEVIL = both wrists > 0.3 shoulder widths above the shoulders). Rest poses and transitions were dropped.", "bullet": "•"},
    {"t": [("Diagnosis: ", {"bold": True, "color": RED}), ("with the course default window T = 30 frames (1 s), 0 DEVIL windows fit inside a segment, because DEVIL segments last 0.75 s on average.", {})], "bullet": "•"},
    {"t": [("Change: ", {"bold": True, "color": BLUE}), ("T = 15 frames (0.5 s), stride 2. Every video is resampled to 30 fps first (one YouTube video is 24 fps), so a window always covers the same time.", {})], "bullet": "•"},
], size=11)
table(s, 490, 112, 435, [
    ["Class", "Segments", "Videos", "Train win.", "Val win.", "Test win."],
    ["ANGEL", "45", "7", "352", "55", "166"],
    ["DEVIL", "40", "7", "113", "24", "75"],
    ["BETWEEN", "14", "7", "587", "26", "81"],
    ["IDLE", "4", "2", "378", "0", "149"],
    ["Total", "103", "10", "1,430", "105", "471"],
], [1.3, 1, 0.9, 1, 0.9, 0.9], size=10, row_h=19, bold_first_col=True)
caption(s, 490, 230, 435, "From data/labels.csv and results/dataset_stats.txt (E0 setting). 'Videos' = distinct videos with that class.")
tb(s, 490, 252, 435, 200, [
    {"t": [("Honest gap: ", {"bold": True, "color": RED}), ("IDLE comes from only 2 videos (1 train, 1 test), below the 5-video rule. I ran out of recording time; the IDLE test result therefore rests on one session.", {})]},
    {"t": "DEVIL has the fewest training windows (113) because its segments are short. I used class-weighted cross-entropy (the class counts differ by more than 1.5×).", "size": 10.5},
], size=10.5)

s = new_slide(S1, "Preprocessing: each step solves one problem")
table(s, 36, 110, 888, [
    ["Step", "Problem it solves", "What I did", "Evidence"],
    ["Pixel coordinates", "9:16 Shorts vs 16:9 webcam: the same pose has a different x:y ratio", "x × width, y × height before anything else", "—"],
    ["Upper body only (23 pts)", "At my desk the hips and legs are never in the frame (hip visibility 0.03 vs 1.00 in YouTube); MediaPipe guesses them", "Keep landmarks 0–22 (face, shoulders, arms, hands); drop hips and legs", "E4 (33 pts), E6 (25 pts)"],
    ["Shoulder normalization", "People stand at different places and distances", "p' = (p − shoulder centre) / shoulder width", "E1: YouTube test 48.3% → 68.7%"],
    ["Off-screen mask", "The close-up webcam cuts elbows and hands (reliable only 71–82% of frames)", "Points outside the image or visibility < 0.5 → set to 0 + a reliability flag channel", "—"],
    ["30 fps resampling", "One video is 24 fps; T frames would mean different durations", "Linear resampling to 30 fps", "—"],
    ["Missing frames", "Frames with no person", "Linear interpolation; windows > 50% missing dropped (0 missing frames in this data)", "dataset_stats.txt"],
    ["Augmentation (train only)", "Few videos; one dancer dances mirrored; training is full-body but the test is a close-up", "Mirror (with left/right index swap), jitter, rotation ±10°, scale 0.9–1.1, webcam crop (a virtual close-up frame measured on my webcam)", "E5 (no mirror), E7 (no crop)"],
], [1.5, 3.2, 3.4, 1.6], size=9.5, row_h=36, bold_first_col=True)

s = new_slide(S1, "Test independence and data split")
table(s, 36, 110, 888, [
    ["Set", "Videos", "Independent from training by"],
    ["Train", "yt_p01, yt_p02 (2 people) + my session 1 (4 clips)", "—"],
    ["Validation", "yt_p03 (whole video, chosen automatically)", "Video. (Same dancer as yt_p01, so validation is optimistic.)"],
    ["Test (YouTube)", "yt_p04, yt_p05: 2 people never used in train / val", "Person, place, camera"],
    ["Test (me)", "me_s2_01: session 2, one continuous take (idle → chorus → idle)", "Session: 5 hours later, other shirt, hair tied, evening light. Same room and webcam (limitation)"],
], [1.2, 4.0, 4.4], size=10, row_h=24, bold_first_col=True)
table(s, 36, 250, 430, [
    ["Condition", "Session 1 (train)", "Session 2 (test)"],
    ["Time", "17:24–17:32", "22:17"],
    ["Light", "Daylight from the window", "Room light at night"],
    ["Clothes / hair", "Grey-black stripes, hair down", "White-navy stripes, hair tied"],
    ["Camera", "Desk webcam, front", "Same desk webcam, front"],
], [1.1, 1.6, 1.6], size=9.5, row_h=20, bold_first_col=True)
tb(s, 490, 250, 435, 250, [
    {"t": "Split by original video, never by window: windows of one video are almost identical, so mixing them would leak.", "bullet": "•"},
    {"t": "p2_create_dataset.py checks with assert: one video → one split; no person except me in both train/val and test; session 1 → train/val only; session 2 → test only.", "bullet": "•"},
    {"t": "Windows: train 1,430 · val 105 · test 471 (YouTube 211, me 260). I report the two test parts separately, because my own test shares my body and room with training.", "bullet": "•"},
    {"t": "Not available: a real DJ booth or a different place before the deadline.", "bullet": "•"},
], size=11)

# ================================================================== 02 MODEL & EXPERIMENTS
s = new_slide(S2, "Fundamentals: input tensor, baseline MLP, hyperparameters")
tb(s, 36, 110, 470, 380, [
    {"t": "Input tensor", "bold": True, "color": BLUE, "size": 12.5},
    {"t": "One window = 15 frames × 23 points × C values.", "bullet": "•"},
    {"t": "E0 (baseline): C = 4 (x, y, z, reliability flag) → (B, 15, 92).", "bullet": "•"},
    {"t": "Final E9: C = 3 (x, y, flag) → (B, 15, 69); the MLP flattens it to 1,035 values.", "bullet": "•"},
    {"t": "Models", "bold": True, "color": BLUE, "size": 12.5},
    {"t": "Baseline = the provided course MLP: Flatten → Linear(·, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 4); no softmax (CrossEntropyLoss). E0: 185,284 parameters, E9: 141,124.", "bullet": "•"},
    {"t": "Compared: LSTM (hidden 64, last state → linear; 40,708 params, E2) and 1D CNN over the time axis (2 × Conv1d, kernel 3, 64 channels, average pooling over time, linear; 30,340 params, E8).", "bullet": "•"},
    {"t": "The final model is the baseline MLP architecture; what changed is its input (E9). Every experiment changes one condition and keeps the split and seed.", "bullet": "•"},
], size=11)
table(s, 530, 112, 395, [
    ["Setting", "Value"],
    ["Loss", "Cross-entropy with class weights"],
    ["Optimizer / LR", "Adam, 0.001"],
    ["Batch size", "16"],
    ["Epochs", "max 30, early stopping on val accuracy (patience 8)"],
    ["Dropout", "none (course MLP)"],
    ["Seed", "42 (random, numpy, torch)"],
    ["Window", "T = 15 frames (0.5 s at 30 fps), stride 2"],
    ["Hardware", "CPU only, PyTorch 2.8.0, Python 3.9"],
], [1.2, 2.6], size=10, row_h=22, bold_first_col=True)

s = new_slide(S2, "Experiment story at a glance")
img(s, FIG / "experiments_test_acc.png", 36, 105, h=330)
tb(s, 570, 112, 355, 400, [
    {"t": "12 trained configurations (E0–E10 incl. E3a/E3b), each with one change.", "bullet": "•"},
    {"t": "Three questions drove them:", "bullet": "•"},
    {"t": "1. Is each preprocessing step needed? (E1, E4, E5, E6, E7) → yes: normalization, mirroring and the webcam crop each matter.", "size": 10.5},
    {"t": "2. Is another model type better? (E2 LSTM, E3 window length, E8 1D CNN) → not clearly, with this little data.", "size": 10.5},
    {"t": "3. Can the most confused pair be fixed? BETWEEN ↔ IDLE → remove z (E9). Then the demo showed verse-2 DEVIL failing → add that move (E10).", "size": 10.5},
    {"t": "The final model is chosen by validation accuracy, not test accuracy: E9.", "bullet": "•", "bold": True},
    {"t": "One seed per experiment; one test window ≈ 0.4 pt on my video, ≈ 0.5 pt on YouTube. Differences of 1–2 pt are within noise.", "size": 9.5, "color": GREY},
], size=11)
caption(s, 36, 440, 520, "Test accuracy per experiment (blue: 2 unseen YouTube people, orange: my session-2 video). Dotted lines: E0.")

def exp_slide(title, rows):
    s = new_slide(S2, title)
    table(s, 30, 104, 900, [["ID", "Diagnosis (problem found)", "One change", "Result: val / test YT / test me", "Interpretation → next"]] + rows,
          [0.5, 2.6, 1.6, 1.6, 3.4], size=9, row_h=56, bold_first_col=True)
    return s

exp_slide("Experiment table (1/2): is each preprocessing step needed?", [
    ["E0", "Starting point: course MLP + my preprocessing (23 pts, x y z + flag, normalized, mirror + webcam crop)", "—", "92.4 / 68.7 / 80.8%  (F1 0.72)", "Most confused pair: BETWEEN ↔ IDLE, 36 windows (IDLE → BETWEEN 29 in my video). Next: check every input choice, then attack this pair"],
    ["E1", "Do I need shoulder normalization? People stand at different places and sizes", "No normalization (raw coords)", "83.8 / 48.3 / 80.8%", "YouTube −20.4 pt, my video unchanged (same framing as my training clips). Normalization is what makes unseen people work → keep"],
    ["E4", "Do the legs add information?", "All 33 points", "92.4 / 67.8 / 74.6%", "My video −6.2 pt: at my desk the legs are invisible, MediaPipe guesses them → noise. Keep the upper body"],
    ["E6", "My exam plan used 25 points (with hips)", "25 points incl. hips", "92.4 / 67.3 / 77.7%", "My video −3.1 pt: hips are also guessed at the desk. Keep 23 points"],
    ["E5", "Few videos, and one dancer (yt_p02) dances mirrored", "No mirroring", "86.7 / 59.7 / 57.7%", "Largest drop of all: mirroring is needed (it also turns a left-hand BETWEEN into a right-hand one)"],
    ["E7", "Training is full-body YouTube, the test is a webcam close-up", "No webcam-crop augmentation", "92.4 / 69.2 / 76.9%", "My video −3.9 pt, YouTube ≈ same: the crop helps exactly on the target framing → keep"],
])
exp_slide("Experiment table (2/2): model type, window, and the confused pair", [
    ["E2", "The MLP flattens time. Does a sequence model help?", "LSTM instead of MLP", "88.6 / 62.6 / 64.6%", "Worse on both tests; best epoch 6 of 14. Too little data for recurrent weights → keep MLP"],
    ["E3a/b", "Is 0.5 s the right window?", "T = 10 / T = 20", "88.4 / 64.0 / 68.8%   91.9 / 61.3 / 58.9%", "Shorter has too little context; longer crosses move boundaries (fewer windows, +0.17 s delay). Keep T = 15"],
    ["E8", "My exam answer was a 1D CNN", "1D CNN over time", "86.7 / 70.6 / 83.9%", "Best test, BETWEEN↔IDLE 15, but ANGEL↔DEVIL 50 (E0: 27), val lower, best epoch 3: unstable. Not chosen (val)"],
    ["E9", "BETWEEN ↔ IDLE is the top confusion. My exam answer added z to separate them — test that", "Remove z (x, y + flag)", "98.1 / 67.3 / 85.4%", "BETWEEN↔IDLE 36 → 16. z from one webcam is noisy and adds noise, not depth. Best validation → FINAL MODEL"],
    ["E10", "Demo: verse-2 DEVIL (hands low) missed: 0/8 windows at 19.2–20.2 s. Training DEVIL had only the horn pose", "E9 + verse-2 DEVIL segments from session 1", "92.4 / 72.5 / 88.5%", "That section 0/8 → 2/8: cause partly confirmed. Found by watching the test video and val dropped → not selected. Next: record more verse-2 DEVIL"],
])

s = new_slide(S2, "Choosing the final model: E9 vs the baseline MLP")
table(s, 36, 110, 520, [
    ["", "E0 baseline", "E8 1D CNN", "E9 (final)", "E10"],
    ["Validation acc.", "92.4%", "86.7%", "98.1%", "92.4%"],
    ["Test acc. (all)", "75.4%", "77.9%", "77.3%", "81.3%"],
    ["Test (YouTube)", "68.7%", "70.6%", "67.3%", "72.5%"],
    ["Test (me)", "80.8%", "83.9%", "85.4%", "88.5%"],
    ["Macro F1", "0.72", "0.76", "0.75", "0.77"],
    ["BETWEEN↔IDLE", "36", "15", "16", "—"],
    ["Parameters", "185,284", "30,340", "141,124", "141,124"],
], [1.5, 1, 1, 1, 1], size=10, row_h=21, bold_first_col=True)
tb(s, 36, 290, 520, 220, [
    {"t": "Rule: pick by validation, look at the test once. E9 has the best validation accuracy, so E9 is the final model.", "bullet": "•", "bold": True},
    {"t": "Compared with the baseline MLP (E0), E9 is +2.0 pt on the whole test, +4.6 pt on my video and −1.4 pt on YouTube, and halves the BETWEEN↔IDLE confusion.", "bullet": "•"},
    {"t": "E10 and E8 score higher on the test, but choosing them because of that would tune on the test set.", "bullet": "•"},
    {"t": "Caveat: the validation set is one video (105 windows) with no IDLE, so validation is a weak judge. A second validation video with IDLE is the first thing I would add.", "bullet": "•", "color": GREY},
], size=11)
img(s, FIG / "curves_E9.png", 570, 110, w=360)
img(s, FIG / "curves_E0.png", 570, 290, w=360)
caption(s, 570, 247, 360, "E9 (final): train / val loss and accuracy per epoch.")
caption(s, 570, 427, 360, "E0: val loss is lowest at epoch 3 while train loss keeps falling (overfitting); early stopping on val accuracy keeps epoch 28.")

# ================================================================== 03 ANALYSIS
s = new_slide(S3, "Confusion matrix: the most confused pair, before and after")
img(s, FIG / "confusion_E0_vs_E9.png", 36, 102, h=405)
tb(s, 500, 110, 425, 400, [
    {"t": "Before (E0): BETWEEN ↔ IDLE was confused 36 times. In my video, 29 IDLE windows became BETWEEN: holding one ear with one hand looks like the one-handed BETWEEN.", "bullet": "•"},
    {"t": "Hypothesis from the exam: depth (z) separates 'hand in front of the face' from 'hand at the ear'. E9 tested the opposite and won: without z the confusion fell to 16 (my video: IDLE → BETWEEN 29 → 16; YouTube BETWEEN → IDLE 7 → 0).", "bullet": "•"},
    {"t": "Why: MediaPipe z from one camera is a guess relative to the hips, which are not even visible at my desk. It added noise instead of depth.", "bullet": "•"},
    {"t": "Did other classes get worse? Yes, on YouTube: DEVIL → BETWEEN 11 → 14 and ANGEL → BETWEEN 22 → 26. So I looked at those clips next.", "bullet": "•"},
    {"t": "IDLE has no row in the YouTube test (no IDLE in challenge videos), so YouTube accuracy measures only the three dance moves.", "bullet": "•", "color": GREY},
], size=11)

s = new_slide(S3, "Failure analysis: re-watching the wrong windows (E9)")
table(s, 36, 108, 888, [
    ["Where (errors_E9.csv)", "What I saw in the video", "Cause", "Data or model?"],
    ["yt_p05 1.6–2.5 s, 3.6–3.9 s: ANGEL → BETWEEN (26 in YouTube)", "This dancer raises the arms one after the other, so for a moment the pose is asymmetric", "That moment matches my BETWEEN rule; the 0.5 s label grid calls the whole cell ANGEL", "Data (label definition / grid)"],
    ["yt_p04 14.6–15.1 s (0/8), me 19.2–20.2 s (0/8): DEVIL → ANGEL / BETWEEN", "Verse-2 DEVIL: hands low in front of the chest, pointing down", "No training example of this move (I had excluded it). E10 adds it: my video 0/8 → 2/8", "Data (missing variant)"],
    ["me 4.1–5.5 s: IDLE → BETWEEN (16)", "I hold one ear like headphones while talking", "One-handed pose next to the head; only one IDLE video for training", "Data (too few IDLE videos)"],
    ["Move boundaries (single windows)", "Errors cluster at the first / last window of a move", "Labels copied from another dancer at 0.5 s steps can be ±0.25 s off", "Data (label timing)"],
    ["DEVIL horns vs ANGEL raised arms", "Both put the hands above the head", "Pose has no fingers: 'horns' vs 'open hands' is invisible; the MLP sees only 15 flattened frames", "Model / input"],
], [2.3, 2.4, 2.9, 1.3], size=9, row_h=40, bold_first_col=False)
tb(s, 36, 375, 888, 140, [
    {"t": [("Where it would fail next: ", {"bold": True, "color": BLUE}), ("a side view (arms overlap the body), dark club lighting (MediaPipe loses the arms), other versions of the choreography, a second person in the frame.", {})]},
    {"t": [("With more time: ", {"bold": True, "color": BLUE}), ("(1) record verse-2 DEVIL and at least 5 IDLE videos while really DJing; (2) add MediaPipe Hands for finger direction (horns, pointing down); (3) align labels per dancer with dynamic time warping instead of one global offset; (4) add a validation video with IDLE so that model selection is trustworthy.", {})]},
], size=11)

s = new_slide(S3, "Visualization: what the stage shows")
img(s, FIG / "demo_frames.png", 36, 104, w=520)
tb(s, 575, 110, 350, 400, [
    {"t": "Graphics are drawn by my own code (no copyrighted images), like a VJ effect chain: colour grade + effect layer + bloom.", "bullet": "•"},
    {"t": "ANGEL: golden light from above, turning light rays, halo, light-line wings, sparkles from the hands.", "size": 10.5},
    {"t": "DEVIL: red grade, pulsing vignette, glowing horns, embers, chromatic aberration.", "size": 10.5},
    {"t": "BETWEEN: the frame splits at my body centre (angel light | devil grade) with a glitch seam.", "size": 10.5},
    {"t": "IDLE: no effect.", "size": 10.5},
    {"t": "Readable for a grader: the HUD shows the predicted class, the probability of every class, and (on labelled video) the TRUE label with a red frame + 'WRONG' when the model is wrong.", "bullet": "•"},
    {"t": "Stability: majority vote of the last 5 predictions; if the top probability < 0.6 → IDLE. A wrong effect is worse than none on stage.", "bullet": "•"},
    {"t": "Speed: 5–7 fps end-to-end at 1080p on a laptop CPU (MediaPipe dominates; the classifier takes 1–4 ms per window).", "bullet": "•"},
], size=11)
caption(s, 36, 470, 520, "Frames from the demo (final model E9 on unseen session-2 video), one per predicted class.")

s = new_slide(S3, "Changes after the exam")
table(s, 30, 104, 900, [
    ["What changed", "Exam answer / plan", "Final", "Why (evidence)"],
    ["z coordinate", "Added z to separate BETWEEN from IDLE", "Final model uses x, y (+ flag), no z", "E9: BETWEEN↔IDLE 36 → 16, best validation"],
    ["Model", "1D CNN", "Course MLP (E9); 1D CNN tested as E8", "E8 had lower validation and more ANGEL↔DEVIL errors"],
    ["Time axis", "Time is not an axis; changing frames does not change the result", "The model classifies 15-frame windows; the window length matters", "E3a/E3b: T = 10 / 20 change test accuracy"],
    ["'Normalization'", "I called keeping only upper-body points normalization", "Two steps: upper-body selection, then shoulder normalization", "They are different steps (E6 vs E1)"],
    ["Input points", "Upper body 0–24 (with hips)", "0–22 (no hips)", "E6: hips are guessed at the desk (−3.1 pt on my video)"],
    ["Lower-body masking", "Masked copies of videos", "Webcam-crop augmentation on keypoints", "E7: −3.9 pt on my video without it"],
    ["Window", "T = 30 (course default)", "T = 15, stride 2, 30 fps", "0 DEVIL windows with T = 30"],
    ["Labelling", "Label every video by hand", "One video by hand (0.5 s grid) + audio and pose sync, checked on frame sheets", "Audio alone was 1.77 s off on yt_p04"],
    ["Recording place / test", "Club room / DJ booth, another day", "My room, two sessions 5 h apart", "No access before the deadline"],
    ["Camera angles", "Front and ±45°", "Front only (fixed desk webcam)", "The performance camera is that webcam"],
    ["IDLE videos", "5 of my own", "2 (1 train, 1 test)", "Recording time ran out (limitation)"],
], [1.4, 2.4, 2.6, 2.6], size=9, row_h=29, bold_first_col=True)

# ================================================================== 04 REPRODUCIBILITY
s = new_slide(S4, "GitHub repository and README")
tb(s, 36, 110, 450, 400, [
    {"t": "github.com/soupinsong/tententengokujigoku (Public)", "bold": True, "color": BLUE, "size": 13},
    {"t": "Code (built on the course scripts p1–p4, every edit marked # [MOD], originals in _original/), trained models (checkpoints/), keypoints (data/raw_keypoints/), labels and splits, all results.", "bullet": "•"},
    {"t": "No videos: raw videos and demo videos are not in the repository (size, YouTube copyright); YouTube URLs are listed in data/sources.csv.", "bullet": "•"},
    {"t": "README: Python version + pip install -r requirements.txt, training command, demo command, results table, rerun order (p0 → p1 → p2/p3 via run_experiments → p4).", "bullet": "•"},
    {"t": "Tested like a stranger: in a fresh copy of the repository, 'python scripts/run_experiments.py --only E9' reproduced exactly the same numbers (val 98.1%, test 77.3%).", "bullet": "•"},
    {"t": "All paths are relative to the repository; seeds are fixed.", "bullet": "•"},
], size=11)
code = s.shapes.add_shape(5, Pt(505), Pt(112), Pt(420), Pt(250))
code.fill.solid(); code.fill.fore_color.rgb = RGBColor(0x26, 0x2B, 0x33); code.line.fill.background()
tf = code.text_frame; tf.word_wrap = True
lines = ["# Python 3.9", "pip install -r requirements.txt", "", "# train + evaluate all experiments (no video needed)",
         "python scripts/run_experiments.py", "python scripts/run_experiments.py --only E9", "",
         "# demo on any video / live webcam", "python scripts/p4_predict.py --video my.mp4 --exp-id E9",
         "python scripts/p4_predict.py --webcam 0 --show"]
for k, ln in enumerate(lines):
    p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
    r = p.add_run(); r.text = ln; r.font.size = Pt(10.5); r.font.name = "Consolas"
    r.font.color.rgb = RGBColor(0x8F, 0xD4, 0x8F) if ln.startswith("#") else RGBColor(0xF0, 0xF0, 0xF0)

s = new_slide(S4, "Conclusion")
tb(s, 36, 110, 888, 400, [
    {"t": "I wanted to be my own VJ. The final model (E9, the course MLP with x, y inputs) recognizes the four classes with 77.3% test accuracy: 67.3% on two people it never saw and 85.4% on my own session-2 video, and it drives the stage effects at 5–7 fps.", "bullet": "•"},
    {"t": "Most of the gain came from the data, not the model: frame-by-frame labels copied with audio + pose sync, the webcam-shaped preprocessing (upper body, shoulder normalization, off-screen mask, webcam crop), and the input change in E9.", "bullet": "•"},
    {"t": "Two exam answers turned out wrong and the experiments show why: z did not separate BETWEEN from IDLE (removing it did), and a 1D CNN was not more reliable than the MLP with this little data.", "bullet": "•"},
    {"t": "Known failure: the verse-2 DEVIL move and short move boundaries. E10 showed that adding the missing move helps but is not enough on its own.", "bullet": "•"},
    {"t": "Next: more IDLE and verse-2 DEVIL recordings at a real DJ setup, a validation video with IDLE, MediaPipe Hands for fingers, and effects that switch on the beat of the song.", "bullet": "•"},
], size=15)

# ------------------------------------------------------------------ order: cover, contents, new slides, thanks
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
keep = [cover, contents] + new_slides + [thanks]
el_of = {id(sl.part): el for sl, el in zip(list(prs.slides), ids)}
keep_els = [el_of[id(sl.part)] for sl in keep]
for el in ids:
    sldIdLst.remove(el)
for el in keep_els:
    sldIdLst.append(el)
# drop the unused section template slides (3-6) entirely
for sl in slides[2:6]:
    rid = None
    for rel in prs.part.rels.values():
        if rel.target_part is sl.part:
            rid = rel.rId
    if rid:
        prs.part.drop_rel(rid)
prs.save(str(OUT))
print("saved", OUT, "slides:", len(keep))
