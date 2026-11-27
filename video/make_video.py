"""Render the explainer video. Needs macOS `say`, ffmpeg and Pillow.

Run: python3 video/make_video.py            -> video/explainer.mp4 + explainer.srt
     python3 video/make_video.py --stills   -> one PNG per scene in video/stills/
"""

import subprocess
import sys
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent
W, H, FPS, RATE = 1920, 1080, 30, 44100
VOICE, WPM = "Samantha", "172"
GAP, TAIL = 0.25, 0.6  # silence after each line / extra at scene end

BG, CARD, FG, MUTED = (13, 17, 28), (26, 33, 50), (238, 242, 250), (140, 152, 178)
BLUE, GREEN, AMBER, RED = (96, 165, 250), (74, 222, 128), (251, 191, 36), (248, 113, 113)
SANS, MONO = "/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/Menlo.ttc"


@lru_cache(maxsize=None)
def font(size, mono=False, bold=False):
    # Avenir Next.ttc faces: 0 = Bold, 7 = Regular
    return ImageFont.truetype(MONO, size) if mono else ImageFont.truetype(SANS, size, index=0 if bold else 7)


def ease(t, start, dur=0.5):
    x = min(max((t - start) / dur, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def mix(color, a, base=BG):
    return tuple(round(b + (c - b) * a) for c, b in zip(color, base))


def text(d, xy, s, size, color=FG, a=1.0, anchor="mm", base=BG, **kw):
    if a > 0:
        d.text((xy[0], xy[1] + (1 - a) * 30), s, font=font(size, **kw), fill=mix(color, a, base), anchor=anchor)


def card(d, box, a, accent=BLUE):
    if a <= 0:
        return
    x0, y0, x1, y1 = box
    dy = (1 - a) * 40
    d.rounded_rectangle((x0, y0 + dy, x1, y1 + dy), 22, fill=mix(CARD, a), outline=mix(accent, a), width=3)


def box(d, x, y, w, h, title, sub, a, accent=BLUE):
    """Card centred on (x, y) with a title and a smaller line under it."""
    card(d, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), a, accent)
    text(d, (x, y - 24 if sub else y), title, 38, accent, a, base=CARD, bold=True)
    if sub:
        text(d, (x, y + 32), sub, 27, FG, a, base=CARD)


def heading(d, t, title, kicker):
    text(d, (140, 120), kicker.upper(), 28, BLUE, ease(t, 0), "lm", bold=True)
    text(d, (140, 185), title, 66, FG, ease(t, 0.1), "lm", bold=True)


# Each scene draws itself at time t; c[i] is when narration line i starts.

def s_title(d, t, c):
    text(d, (W / 2, 390), "Resume Extraction API", 120, FG, ease(t, 0.2, 0.8), bold=True)
    w = 520 * ease(t, 0.7, 0.8)
    d.rectangle((W / 2 - w, 480, W / 2 + w, 486), fill=BLUE)
    text(d, (W / 2, 570), "PDF in. Structured JSON out. Every value with its evidence.", 44, MUTED, ease(t, c[1]))
    text(d, (W / 2, 680), "FastAPI  ·  Gemini  ·  PyMuPDF  ·  Pydantic", 34, BLUE, ease(t, c[1] + 0.5))


def s_problem(d, t, c):
    heading(d, t, "Language models can make things up", "The problem")
    box(d, 560, 460, 640, 220, "Model output", '"phone": "+91-9000000000"', ease(t, 0.5), AMBER)
    box(d, 1360, 460, 640, 220, "Is it in the PDF?", "Without evidence, you cannot tell", ease(t, c[1]), RED)
    text(d, (W / 2, 720), "So every value has to prove where it came from.", 46, GREEN, ease(t, c[2]))


def s_envelope(d, t, c):
    heading(d, t, "Every field travels with its proof", "The idea")
    card(d, (140, 280, 1040, 800), ease(t, 0.3))
    rows = [('"email": {', FG), ('  "value": "aarav.deshmukh@example.com",', FG), ('  "status": "found",', GREEN),
            ('  "source_quote": "aarav.deshmukh@example.com",', BLUE), ('  "note": null', MUTED), ("}", FG)]
    for i, (row, color) in enumerate(rows):
        text(d, (180, 350 + i * 75), row, 28, color, ease(t, 0.6 + i * 0.18), "lm", CARD, mono=True)
    states = [("found", "grounded in the text", GREEN), ("not_found", "absent, never guessed", MUTED),
              ("ambiguous", "several candidates", AMBER), ("invalid", "failed a check", RED)]
    for i, (name, sub, color) in enumerate(states):
        box(d, 1450, 335 + i * 140, 620, 120, name, sub, ease(t, c[1] + i * 0.55), color)


def s_pipeline(d, t, c):
    heading(d, t, "Four stages", "The pipeline")
    steps = [("1. Ingest", "check the file"), ("2. Read", "text layer or OCR"),
             ("3. Extract", "Gemini, JSON schema"), ("4. Validate", "plain code, no LLM")]
    for i, (a, b) in enumerate(steps):
        x, start = 300 + i * 440, c[1] + i * 0.8
        box(d, x, 500, 360, 220, a, b, ease(t, start), GREEN if i == 3 else BLUE)
        if i < 3:
            p = ease(t, start + 0.4)
            if p > 0:
                d.line((x + 186, 500, x + 186 + 68 * p, 500), fill=BLUE, width=7)
    dot = (t - c[1] - 3.5) / 3
    if 0 < dot:
        x = 120 + (dot % 1) * 1680
        d.ellipse((x - 14, 666, x + 14, 694), fill=GREEN)
        d.line((120, 680, x, 680), fill=GREEN, width=4)


def s_ingest(d, t, c):
    heading(d, t, "Bad files stop at the door", "Stage 1  ·  Ingest")
    errors = [("400", "empty upload"), ("413", "over 5 MB"), ("415", "not really a PDF"),
              ("422", "corrupt, locked, or too long")]
    for i, (code, why) in enumerate(errors):
        box(d, 300 + i * 440, 480, 400, 240, code, why, ease(t, c[1] + i * 0.9), RED)
    text(d, (W / 2, 730), "The type is checked from the file bytes, not the file name.", 38, MUTED, ease(t, c[0] + 1))


def s_read(d, t, c):
    heading(d, t, "Text first, vision only when needed", "Stage 2  ·  Read")
    box(d, W / 2, 330, 640, 120, "Each page", "how much text is in it?", ease(t, 0.4))
    for x, start, a, b, e, f, color, line in (
        (520, c[1], "50 characters or more", "read the text layer", "PyMuPDF", "blocks in reading order", GREEN, 1),
        (1400, c[2], "Fewer than 50", "treat the page as scanned", "Gemini Vision", "transcribe a 200 DPI image", AMBER, 2),
    ):
        p = ease(t, start)
        if p > 0:
            d.line((W / 2, 395, W / 2 + (x - W / 2) * p, 395 + 70 * p), fill=color, width=6)
        box(d, x, 540, 600, 150, a, b, p, color)
        box(d, x, 760, 600, 150, e, f, ease(t, start + 0.8), color)


def s_llm(d, t, c):
    heading(d, t, "Structured output, strict failure handling", "Stage 3  ·  Extract")
    box(d, 400, 450, 480, 200, "Temperature 0", "response matches a schema", ease(t, c[0] + 0.3))
    box(d, 960, 450, 480, 200, "30 s timeout", "2 retries with backoff", ease(t, c[1]), AMBER)
    box(d, 1520, 450, 480, 200, "Bad JSON?", "one repair attempt", ease(t, c[2]), AMBER)
    box(d, 960, 710, 480, 160, "503", "model unavailable", ease(t, c[1] + 1.5), RED)
    box(d, 1520, 710, 480, 160, "502", "output still unusable", ease(t, c[2] + 1.5), RED)


def s_validate(d, t, c):
    heading(d, t, "The anti-hallucination guard", "Stage 4  ·  Validate")
    card(d, (140, 270, 1780, 400), ease(t, 0.3))
    text(d, (180, 335), "Document text:  ...  Phone: +91-9811012345  ·  Pune, India  ...", 32, FG, ease(t, 0.5), "lm", CARD, mono=True)
    for y, quote, ok, start in ((520, "+91-9811012345", True, c[1]), (700, "+91-9000000000", False, c[2])):
        color = GREEN if ok else RED
        card(d, (140, y - 70, 1060, y + 70), ease(t, start), color)
        text(d, (180, y), f'quote: "{quote}"', 34, FG, ease(t, start), "lm", CARD, mono=True)
        box(d, 1450, y, 660, 140, "found" if ok else "invalid",
            "quote and value check out" if ok else "value set to null", ease(t, start + 1.4), color)
    text(d, (W / 2, 830), "Then format rules: email, phone digits, link hosts, year ranges.", 36, MUTED, ease(t, c[3]))


def s_results(d, t, c):
    heading(d, t, "How well does it do?", "Evaluation")
    p = ease(t, c[0] + 0.3, 1.5)
    stats = [(f"{round(54 * p)}", "tests passing"), (f"{round(182 * p)}/182", "fields correct"), ("4.8 s", "average per resume")]
    for i, (big, small) in enumerate(stats):
        x, a = 400 + i * 560, ease(t, c[0] + i * 0.4)
        card(d, (x - 250, 320, x + 250, 620), a, GREEN)
        text(d, (x, 440), big, 96, GREEN, a, base=CARD, bold=True)
        text(d, (x, 550), small, 36, FG, a, base=CARD)
    text(d, (W / 2, 710), "Measured on 10 synthetic resumes.", 44, AMBER, ease(t, c[1]))
    text(d, (W / 2, 780), "One text-extraction fix was made against that same set.", 36, MUTED, ease(t, c[2]))


def s_end(d, t, c):
    heading(d, t, "What it does not do", "Limits")
    limits = ["A real quote can still be mapped to the wrong field", "Grounding alone does not stop prompt injection",
              "No handwriting; scan quality matters"]
    for i, limit in enumerate(limits):
        box(d, W / 2, 310 + i * 130, 1300, 100, limit, "", ease(t, c[i]), AMBER)
    text(d, (W / 2, 740), "github.com/Anirudh-0617/resume-extraction-api", 46, BLUE, ease(t, c[3]), mono=True)
    text(d, (W / 2, 825), "Thanks for watching", 54, FG, ease(t, c[3] + 0.8), bold=True)


SCENES = [
    (s_title, ["This is the Resume Extraction API.",
               "It turns a resume PDF into structured data, with evidence for every value."]),
    (s_problem, ["Language models are good at reading documents, but they can invent details.",
                 "A made up phone number looks exactly like a real one.",
                 "So this project makes every value prove where it came from."]),
    (s_envelope, ["Each field carries a value, a status, and the exact quote from the document.",
                  "The status is found, not found, ambiguous, or invalid."]),
    (s_pipeline, ["A request goes through four stages.",
                  "Ingest the file, read the text, extract the fields, then validate them."]),
    (s_ingest, ["First, the upload is checked before any model is called.",
                "Empty, oversized, fake, or broken files each get their own error code."]),
    (s_read, ["Next, the service reads the document page by page.",
              "Pages with real text are read directly, block by block, which keeps columns apart.",
              "Scanned pages are rendered as images and transcribed by Gemini Vision."]),
    (s_llm, ["Gemini then returns JSON that follows a fixed schema.",
             "Calls time out and retry. If the model stays unavailable, you get a clear error.",
             "Badly formed output gets one repair attempt before the request fails."]),
    (s_validate, ["Finally, plain code checks the model's work, with no second model involved.",
                  "The quote must exist in the document, and the value must appear inside it.",
                  "If not, the value is removed and the field is marked invalid.",
                  "Format rules then catch bad emails, phone numbers, links, and years."]),
    (s_results, ["The project has fifty four passing tests, and got all one hundred and eighty two fields right.",
                 "That is on ten synthetic resumes, so real ones will be harder.",
                 "One fix to text extraction was also tuned against that same set."]),
    (s_end, ["There are limits. A real quote can still be attached to the wrong field.",
             "Grounding alone does not stop prompt injection.",
             "And handwriting is not supported.",
             "The code is on GitHub. Thanks for watching."]),
]


def speak(line, tmp, n):
    """Return raw 16-bit mono PCM for one narration line."""
    path = Path(tmp) / f"{n}.wav"
    cmd = ["say", "-v", VOICE, "-r", WPM, "-o", str(path), f"--data-format=LEI16@{RATE}", line]
    for attempt in range(4):  # `say` sometimes hangs forever, so time out and retry
        try:
            subprocess.run(cmd, check=True, timeout=30)
            break
        except subprocess.TimeoutExpired:
            if attempt == 3:
                raise
    with wave.open(str(path)) as w:
        pcm = w.readframes(w.getnframes())
    assert len(pcm) > RATE, f"voice produced almost no audio for: {line}"
    return pcm


def stamp(sec):
    ms = round(sec * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def build_timeline(tmp):
    """Narrate every line; cue times come from the real audio length, so subtitles stay in sync."""
    audio, scenes, srt, total, n = bytearray(), [], [], 0.0, 0
    for draw, lines in SCENES:
        starts, cues, local, chunk = [], [], 0.4, bytearray(int(0.4 * RATE) * 2)
        for line in lines:
            pcm = speak(line, tmp, n := n + 1)
            dur = len(pcm) / 2 / RATE
            starts.append(local)
            cues.append((local, local + dur, line))
            srt.append(f"{n}\n{stamp(total + local)} --> {stamp(total + local + dur)}\n{line}\n")
            chunk += pcm + bytes(int(GAP * RATE) * 2)
            local += dur + GAP
        frames = round((local + TAIL) * FPS)
        size = frames * (RATE // FPS) * 2  # pad audio to exactly the video length
        audio += chunk + bytes(size - len(chunk))
        scenes.append((draw, starts, cues, frames))
        total += frames / FPS
    return audio, scenes, "\n".join(srt), total


def subtitle(d, line):
    f = font(40)
    rows = [""]
    for word in line.split():
        trial = f"{rows[-1]} {word}".strip()
        if d.textlength(trial, font=f) > 1500 and rows[-1]:
            rows.append(word)
        else:
            rows[-1] = trial
    assert len(rows) <= 2, f"subtitle too long: {line}"
    top = 960 - 30 * (len(rows) - 1)
    wide = max(d.textlength(r, font=f) for r in rows)
    d.rounded_rectangle((W / 2 - wide / 2 - 30, top - 38, W / 2 + wide / 2 + 30, top + 60 * (len(rows) - 1) + 38), 16, fill=(0, 0, 0))
    for i, row in enumerate(rows):
        d.text((W / 2, top + 60 * i), row, font=f, fill=(255, 255, 255), anchor="mm")


def render(draw, starts, cues, t, length, progress):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    draw(d, t, starts)
    for start, end, line in cues:
        if start <= t < end + GAP:
            subtitle(d, line)
    d.rectangle((0, H - 8, W * progress, H), fill=BLUE)
    fade = min(ease(t, 0, 0.35), min((length - t) / 0.3, 1.0))
    return img if fade >= 1 else Image.blend(Image.new("RGB", (W, H), BG), img, max(fade, 0))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        audio, scenes, srt, total = build_timeline(tmp)
        all_frames = sum(s[3] for s in scenes)
        if "--stills" in sys.argv:
            (OUT / "stills").mkdir(exist_ok=True)
            for i, (draw, starts, cues, frames) in enumerate(scenes):
                t = frames / FPS - TAIL - 0.2  # everything revealed, last subtitle showing
                render(draw, starts, cues, t, frames / FPS, 0.5).save(OUT / "stills" / f"{i + 1:02}.png")
            print(f"stills written, video would be {total:.1f}s")
            return
        wav = Path(tmp) / "voice.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(bytes(audio))
        (OUT / "explainer.srt").write_text(srt)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             "-af", "loudnorm=I=-16:TP=-1.5", "-ar", str(RATE), "-c:a", "aac", "-b:a", "160k",
             "-movflags", "+faststart", str(OUT / "explainer.mp4")],
            stdin=subprocess.PIPE,
        )
        done = 0
        for draw, starts, cues, frames in scenes:
            for i in range(frames):
                ff.stdin.write(render(draw, starts, cues, i / FPS, frames / FPS, done / all_frames).tobytes())
                done += 1
        ff.stdin.close()
        assert ff.wait() == 0, "ffmpeg failed"
        print(f"wrote explainer.mp4 ({total:.1f}s, {all_frames} frames)")


if __name__ == "__main__":
    main()
