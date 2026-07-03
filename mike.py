#!/usr/bin/env python3
"""
Mike — macOS voice helper: turn display off / try to wake display.

Requires microphone access for Terminal (or Python) in:
  System Settings → Privacy & Security → Microphone

Uses Google web speech recognition (needs internet).

Examples:
  "Mike, turn off the screen"  → says "Take care, sir." then display sleep (not full shutdown)
  "Mike, wake up"              → wakes the system, then says "At your service, sir."
  "Mike, open Slack"           → launches Slack (and similar for other apps)
  "Mike, browse google.com"    → opens URL in default browser
  "Mike, open the browser"      → opens Safari (or MIKE_BROWSER)
  "Mike, type hello there"      → pastes into whatever app is focused (Accessibility)
  "Mike, slack type I'm online" → opens Slack, then types (same for teams)
  "Mike, dress up"              → opens camera and overlays armor when your hand appears
  "Mike, take off"              → closes the armor camera overlay

Hands (camera): python mike.py --hands
  Open palm (4 fingers up, ~1s) → wake + "At your service, sir."
  Fist (0 fingers, ~1s)         → "Take care, sir." + screen off
  Quick horizontal swipe in air   → Cmd+Tab / Cmd+Shift+Tab (next / previous app)
  python mike.py --dress-up     → camera gauntlet overlay only (best on Python 3.11)
  python mike.py --both         → voice + hands together (needs Camera + Mic for Terminal)

Env:
  MIKE_WAKE_REPLY       → override wake reply (default: At your service, sir.)
  MIKE_SCREEN_OFF_REPLY → override reply before screen off (default: Take care, sir.)
  MIKE_SUIT_UP_REPLY    → override reply before dress-up camera opens
  MIKE_TAKE_OFF_REPLY   → override reply when dress-up camera closes by voice
  MIKE_MIC_INDEX        → force input device index if you get PaMacCore / AUHAL errors
  MIKE_CAMERA_INDEX     → webcam index (default 0)
  MIKE_SUIT_HAND        → Left | Right, which hand gets armor (default Left)
  MIKE_BROWSER          → Safari | Google Chrome | Firefox (for “open the browser”)
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import speech_recognition as sr

# --- SoundDevice-based mic (no PyAudio / PortAudio compile) ---


def _prepare_mpl_cache() -> None:
    """Keep MediaPipe's optional matplotlib import from writing into home."""
    cache_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".mike_cache",
        "matplotlib",
    )
    os.environ.setdefault("MPLCONFIGDIR", cache_dir)
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        pass


def _load_classic_hands():
    """Return OpenCV and the classic MediaPipe Hands API when this build has it."""
    _prepare_mpl_cache()
    import cv2
    import mediapipe as mp

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        return cv2, mp.solutions.hands

    try:
        from mediapipe.python.solutions import hands as mp_hands
    except (ImportError, AttributeError, ModuleNotFoundError):
        return cv2, None

    return cv2, mp_hands


def _hand_model_path() -> str | None:
    candidates = [
        os.environ.get("MIKE_HAND_MODEL", "").strip(),
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "models",
            "hand_landmarker.task",
        ),
        os.path.join(os.getcwd(), "hand_landmarker.task"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _create_task_hand_landmarker(num_hands: int = 2):
    """Create the modern MediaPipe Tasks hand tracker when the model exists."""
    _prepare_mpl_cache()
    model_path = _hand_model_path()
    if not model_path:
        return None, None, None, None

    try:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options as base_options_module
        from mediapipe.tasks.python.vision.core import image as image_module
        from mediapipe.tasks.python.vision.core import vision_task_running_mode
    except ImportError:
        return None, None, None, None

    options = vision.HandLandmarkerOptions(
        base_options=base_options_module.BaseOptions(
            model_asset_path=model_path,
            delegate=base_options_module.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision_task_running_mode.VisionTaskRunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.50,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    return (
        landmarker,
        image_module.Image,
        image_module.ImageFormat,
        model_path,
    )


def _print_camera_error(cam_idx: int) -> None:
    print(f"Can't open camera index {cam_idx}.", file=sys.stderr)
    print(
        "On macOS, enable Camera permission for Terminal/iTerm or the Python app "
        "in System Settings > Privacy & Security > Camera, then run Mike again.",
        file=sys.stderr,
    )


class SoundDeviceMicrophone(sr.AudioSource):
    """
    AudioSource for Recognizer.listen using sounddevice InputStream (float32 → int16).

    Avoids RawInputStream + wrong default sample rate, which often triggers
    PaMacCore AUHAL err=-50 on macOS.
    """

    def __init__(
        self,
        device: int,
        sample_rate: int,
        chunk_size: int = 1024,
    ) -> None:
        self.device = device
        self.SAMPLE_RATE = sample_rate
        self.CHUNK = chunk_size
        self.SAMPLE_WIDTH = 2
        self.stream: _SDStream | None = None
        self._inp: sd.InputStream | None = None

    def __enter__(self) -> SoundDeviceMicrophone:
        assert self.stream is None
        self._inp = sd.InputStream(
            device=self.device,
            channels=1,
            dtype="float32",
            samplerate=self.SAMPLE_RATE,
            blocksize=self.CHUNK,
            latency="high",
        )
        self._inp.start()
        self.stream = _SDStream(self._inp)
        return self

    def __exit__(self, *args) -> None:
        if self.stream:
            self.stream.close()
            self.stream = None
        self._inp = None


class _SDStream:
    def __init__(self, inp: sd.InputStream) -> None:
        self._inp = inp

    def read(self, num_frames: int) -> bytes:
        data, _overflowed = self._inp.read(num_frames)
        if data is None or len(data) == 0:
            return b""
        mono = data[:, 0] if data.ndim > 1 else data
        mono = np.clip(mono.astype(np.float64), -1.0, 1.0)
        pcm = (mono * 32767.0).astype(np.int16)
        return pcm.tobytes()

    def close(self) -> None:
        self._inp.stop()
        self._inp.close()


# --- Actions (macOS) ---


def display_sleep() -> None:
    """Put the built-in display to sleep; Mac stays on."""
    pmset = shutil.which("pmset")
    if not pmset:
        print("pmset not found (unexpected on macOS).", file=sys.stderr)
        return
    subprocess.run([pmset, "displaysleepnow"], check=False)


def display_wake() -> None:
    """Simulate user activity so the display often turns back on."""
    caf = shutil.which("caffeinate")
    if caf:
        subprocess.run([caf, "-u", "-t", "3"], check=False)


def speak(text: str) -> None:
    """Speak text using macOS `say` (built-in, no extra deps)."""
    say = shutil.which("say")
    if not say:
        print("(say not found; install macOS CLI tools)", file=sys.stderr)
        return
    subprocess.run([say, text], check=False)


def paste_text(text: str) -> None:
    """Put text on clipboard and simulate Cmd+V (needs Accessibility for Terminal)."""
    text = text.strip()
    if not text:
        return
    pbcopy = shutil.which("pbcopy")
    osa = shutil.which("osascript")
    if not pbcopy or not osa:
        print("pbcopy/osascript missing (unexpected on macOS).", file=sys.stderr)
        return
    subprocess.run([pbcopy], input=text.encode("utf-8"), check=False)
    subprocess.run(
        [
            osa,
            "-e",
            'tell application "System Events" to keystroke "v" using command down',
        ],
        capture_output=True,
    )


def open_url(url: str) -> None:
    u = url.strip().rstrip(".,!?")
    if not re.match(r"^https?://", u, re.I):
        u = "https://" + u
    o = shutil.which("open")
    if o:
        subprocess.run([o, u], check=False)


def activate_app_and_type(app_key: str, message: str) -> None:
    """Bring app to front, short wait, paste message into focused field."""
    key = app_key.strip().lower()
    name = APP_ALIASES.get(key, resolve_app_name(key))
    o = shutil.which("open")
    if not o:
        return
    subprocess.run([o, "-a", name], check=False)
    time.sleep(1.0)
    paste_text(message)


def macos_switch_app(forward: bool = True) -> None:
    """Next / previous app via Cmd+Tab (like trackpad app switcher step). Needs Accessibility for Terminal."""
    osa = shutil.which("osascript")
    if not osa:
        return
    if forward:
        script = 'tell application "System Events" to keystroke tab using command down'
    else:
        script = (
            'tell application "System Events" to keystroke tab '
            "using {command down, shift down}"
        )
    subprocess.run([osa, "-e", script], capture_output=True)


# Spoken name (lowercase) → exact name for `open -a` (must match /Applications or subfolder).
APP_ALIASES: dict[str, str] = {
    "slack": "Slack",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "firefox": "Firefox",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "vscode": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "notes": "Notes",
    "mail": "Mail",
    "messages": "Messages",
    "facetime": "FaceTime",
    "calendar": "Calendar",
    "music": "Music",
    "tv": "TV",
    "podcasts": "Podcasts",
    "photos": "Photos",
    "preview": "Preview",
    "finder": "Finder",
    "zoom": "zoom.us",
    "teams": "Microsoft Teams",
    "outlook": "Microsoft Outlook",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "notion": "Notion",
    "spotify": "Spotify",
    "discord": "Discord",
}


def resolve_app_name(spoken: str) -> str:
    key = re.sub(r"\s+", " ", spoken.strip()).lower()
    return APP_ALIASES.get(key, spoken.strip())


def open_application(spoken: str) -> None:
    """Launch an app with `open -a` (app must exist under Applications)."""
    o = shutil.which("open")
    if not o:
        print("open not found (unexpected on macOS).", file=sys.stderr)
        return
    name = resolve_app_name(spoken)
    r = subprocess.run([o, "-a", name], capture_output=True, text=True)
    if r.returncode != 0:
        print(
            f'Could not open “{name}”. Say the app name as in Finder, or add an alias in APP_ALIASES.',
            file=sys.stderr,
        )


def _is_display_target(name: str) -> bool:
    """True if phrase refers to screen/laptop wake, not an app name."""
    n = re.sub(r"\s+", " ", name.strip().lower())
    return bool(
        re.fullmatch(r"(the\s+)?(screen|display|laptop|computer|system)", n),
    )


# open / launch / start …
OPEN_APP = re.compile(
    r"\b(?:open|launch|start)\s+(.+?)(?:\s+please)?\s*[.!?]*\s*$",
    re.I,
)
# "turn on Slack" → open Slack (not display wake)
TURN_ON_APP = re.compile(
    r"\bturn\s+on\s+(.+?)(?:\s+please)?\s*[.!?]*\s*$",
    re.I,
)

MIKE = re.compile(r"\bmike\b", re.I)

OFF_PATTERNS = [
    re.compile(r"\bshut\s+down\b", re.I),
    re.compile(r"\b(shut|turn)\s+off\b", re.I),
    re.compile(r"\bscreen\s+off\b", re.I),
    re.compile(r"\b(display|monitor)\s+off\b", re.I),
    re.compile(r"\bsleep\s+(the\s+)?screen\b", re.I),
    re.compile(r"\bturn\s+off\s+(the\s+)?(screen|display)\b", re.I),
]

# Mike slack type Hello  /  Mike teams type Running late
SLACK_TEAMS_TYPE = re.compile(
    r"\bmike\b.*\b(slack|teams)\s+type\s+(.+)$",
    re.I | re.DOTALL,
)
# Mike type hello — uses whatever window already has focus
MIKE_TYPE = re.compile(r"\bmike\b.*\btype\s+(.+)$", re.I | re.DOTALL)
# Mike browse google.com  /  go to https://...
BROWSE_URL = re.compile(
    r"\b(?:browse|go to|visit|open)\s+(https?://[^\s]+|(?:www\.)?[\w.-]+\.\w{2,}[^\s,]*)",
    re.I,
)
OPEN_BROWSER = re.compile(
    r"\bmike\b.*\b(?:open|launch|start)\s+(the\s+)?browser\b",
    re.I,
)
DRESS_UP = re.compile(
    r"\bmike\b.*\b(?:dress(?:ed)?\s+up|dresser|dressup)\b",
    re.I,
)
TAKE_OFF_SUIT = re.compile(
    r"\bmike\b.*\b(?:take\s+off(?:\s+(?:(?:the|my)\s+)?suit)?|"
    r"take\s+(?:(?:the|my)\s+)?suit\s+off|remove\s+(?:(?:the|my)\s+)?suit|"
    r"undress)\b",
    re.I,
)
SUIT_UP_LOCK = threading.Lock()
SUIT_REQUEST_EVENT = threading.Event()
SUIT_STOP_EVENT = threading.Event()
SUIT_THREAD: threading.Thread | None = None
DRESS_WINDOW = "Mike - dress up"


def _try_open_application(t: str) -> bool:
    """If phrase asks to open an app, launch it and return True."""
    m = OPEN_APP.search(t)
    if m:
        target = m.group(1).strip()
        if target and not _is_display_target(target):
            print(f"→ Open app: {target!r}")
            open_application(target)
            return True
        return False

    m = TURN_ON_APP.search(t)
    if m:
        target = m.group(1).strip()
        if not target or _is_display_target(target):
            return False
        print(f"→ Open app (turn on): {target!r}")
        open_application(target)
        return True

    return False


def _try_browser_type_and_url(t: str) -> bool:
    """URLs, open browser app, Slack/Teams+type, generic type. Runs before generic open."""
    m = SLACK_TEAMS_TYPE.search(t)
    if m:
        app, msg = m.group(1), m.group(2).strip()
        print(f"→ {app}: focus + type")
        activate_app_and_type(app, msg)
        return True

    m = MIKE_TYPE.search(t)
    if m and not re.search(r"\b(slack|teams)\s+type\b", t, re.I):
        msg = m.group(1).strip()
        print("→ type (focused app)")
        paste_text(msg)
        return True

    m = BROWSE_URL.search(t)
    if m:
        url = m.group(1).strip().rstrip(".,!?")
        print(f"→ open url {url!r}")
        open_url(url)
        return True

    if OPEN_BROWSER.search(t):
        browser = os.environ.get("MIKE_BROWSER", "Safari")
        print(f"→ open {browser}")
        o = shutil.which("open")
        if o:
            subprocess.run([o, "-a", browser], check=False)
        return True

    return False


def _should_wake_display(t: str) -> bool:
    """Wake screen / system — avoids matching 'turn on Slack' (handled by _try_open_application)."""
    if re.search(r"\bwake(?:\s+up)?\b", t, re.I):
        return True
    if re.search(r"\bscreen\s+on\b", t, re.I):
        return True
    if re.search(
        r"\bturn\s+on\s+(?:the\s+)?(?:screen|display|laptop|computer)\b",
        t,
        re.I,
    ):
        return True
    if re.search(r"\bturn\s+on\s*[.,!?]?\s*$", t, re.I):
        return True
    return False


def handle_transcript(text: str) -> None:
    t = (text or "").strip()
    if not t or not MIKE.search(t):
        return

    if TAKE_OFF_SUIT.search(t):
        print("→ Take off suit")
        stop_suit_up()
        speak(os.environ.get("MIKE_TAKE_OFF_REPLY", "Suit off."))
        return

    if DRESS_UP.search(t):
        print("→ Dress up: gauntlet camera")
        if request_suit_up():
            speak(os.environ.get("MIKE_SUIT_UP_REPLY", "Armor online."))
        return

    for pat in OFF_PATTERNS:
        if pat.search(t):
            off_reply = os.environ.get("MIKE_SCREEN_OFF_REPLY", "Take care, sir.")
            print("→ Screen off (display sleep)")
            speak(off_reply)
            display_sleep()
            return

    if _try_browser_type_and_url(t):
        return

    if _try_open_application(t):
        return

    if _should_wake_display(t):
        reply = os.environ.get("MIKE_WAKE_REPLY", "At your service, sir.")
        print("→ Wake system, then speak")
        display_wake()
        speak(reply)
        return


def _samplerate_for_device(device: int) -> int:
    info = sd.query_devices(device)
    rate = int(float(info.get("default_samplerate") or 48000))
    if rate < 8000 or rate > 192000:
        rate = 48000
    return rate


def resolve_input_device() -> int:
    """
    Pick a valid PortAudio input device index. Passing None to streams can
    trigger Core Audio -50 on some Macs; we always use an explicit index.
    """
    raw = os.environ.get("MIKE_MIC_INDEX")
    if raw not in (None, ""):
        try:
            idx = int(raw)
        except ValueError:
            idx = -1
        devs = sd.query_devices()
        if 0 <= idx < len(devs) and devs[idx]["max_input_channels"] > 0:
            return idx
        print(f"MIKE_MIC_INDEX={raw!r} invalid; choosing another mic.", file=sys.stderr)

    default_in, _ = sd.default.device
    if default_in is not None and int(default_in) >= 0:
        info = sd.query_devices(int(default_in))
        if info["max_input_channels"] > 0:
            return int(default_in)

    for i, info in enumerate(sd.query_devices()):
        if info["max_input_channels"] > 0:
            print(
                f"Using input device: {info['name']!r} (index {i})",
                file=sys.stderr,
            )
            return i

    print(
        "No microphone found. Enable mic access for Terminal in "
        "System Settings → Privacy & Security → Microphone.",
        file=sys.stderr,
    )
    sys.exit(1)


def listen_loop() -> None:
    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 0.8

    device = resolve_input_device()
    sample_rate = _samplerate_for_device(device)
    info = sd.query_devices(device)
    print(f"Microphone: {info['name']} (index {device}, {sample_rate} Hz)")

    print(
        'Mike is listening. Try: "Mike, browse google.com", "Mike, slack type Hi team", '
        '"Mike, type hello" (focused app), "Mike, open Slack", "Mike, wake up", '
        '"Mike, dress up", "Mike, take off". Ctrl+C to quit.'
    )

    mic = SoundDeviceMicrophone(
        device=device, sample_rate=sample_rate, chunk_size=1024
    )

    try:
        with mic as source:
            print("Calibrating for ambient noise (2s)…")
            recognizer.adjust_for_ambient_noise(source, duration=2)

        with mic as source:
            while True:
                audio = recognizer.listen(source, phrase_time_limit=12)
                try:
                    text = recognizer.recognize_google(audio)
                except sr.UnknownValueError:
                    continue
                except sr.RequestError as e:
                    print(f"Speech service error: {e}", file=sys.stderr)
                    time.sleep(2)
                    continue

                print(f"Heard: {text!r}")
                handle_transcript(text)
    except sd.PortAudioError as e:
        print(f"Microphone error: {e}", file=sys.stderr)
        print(
            "Try: python -c \"import sounddevice as sd; print(sd.query_devices())\" "
            "then MIKE_MIC_INDEX=<n> python mike.py",
            file=sys.stderr,
        )
        sys.exit(1)


def _four_fingers_extended(lm) -> int:
    """Index–pinky: extended if tip is above PIP in image (typical palm-facing webcam)."""
    n = 0
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        if lm[tip].y < lm[pip].y:
            n += 1
    return n


def _landmark_xy(lm, index: int, width: int, height: int) -> np.ndarray:
    return np.array(
        [int(lm[index].x * width), int(lm[index].y * height)],
        dtype=np.float64,
    )


def _unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.array([0.0, -1.0], dtype=np.float64)
    return v / norm


def _poly(points) -> np.ndarray:
    return np.array(points, dtype=np.int32)


class _SyntheticLandmark:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


def _synthetic_landmarks_from_box(
    x: int,
    y: int,
    w: int,
    h: int,
    frame_w: int,
    frame_h: int,
    target_hand: str,
):
    """Approximate landmarks for OpenCV fallback mode."""
    cx = x + w * 0.5
    top = y + h * 0.08
    palm_top = y + h * 0.42
    palm_mid = y + h * 0.58
    palm_bottom = y + h * 0.84
    wrist_y = y + h * 0.96
    thumb_dir = -1 if target_hand == "Left" else 1

    raw = [
        (cx, wrist_y),
        (cx + thumb_dir * w * 0.22, palm_bottom),
        (cx + thumb_dir * w * 0.42, palm_mid),
        (cx + thumb_dir * w * 0.50, palm_top),
        (cx + thumb_dir * w * 0.54, y + h * 0.24),
        (x + w * 0.24, palm_top),
        (x + w * 0.20, y + h * 0.28),
        (x + w * 0.18, y + h * 0.17),
        (x + w * 0.16, top),
        (x + w * 0.42, palm_top),
        (x + w * 0.40, y + h * 0.24),
        (x + w * 0.39, y + h * 0.12),
        (x + w * 0.38, y + h * 0.02),
        (x + w * 0.60, palm_top),
        (x + w * 0.61, y + h * 0.26),
        (x + w * 0.62, y + h * 0.16),
        (x + w * 0.63, y + h * 0.06),
        (x + w * 0.77, palm_top),
        (x + w * 0.80, y + h * 0.31),
        (x + w * 0.83, y + h * 0.22),
        (x + w * 0.86, y + h * 0.13),
    ]
    return [
        _SyntheticLandmark(
            min(max(px / frame_w, 0.0), 1.0),
            min(max(py / frame_h, 0.0), 1.0),
        )
        for px, py in raw
    ]


def _angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-6:
        return 180.0
    cosine = float(np.dot(ba, bc) / denom)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _cluster_fingertips(points: list[np.ndarray], min_dist: float) -> list[np.ndarray]:
    clustered: list[np.ndarray] = []
    for point in sorted(points, key=lambda p: p[1]):
        if all(float(np.linalg.norm(point - existing)) >= min_dist for existing in clustered):
            clustered.append(point)
    return sorted(clustered, key=lambda p: p[0])


def _hand_shape_from_contour(cv2, contour, frame_shape):
    area = float(cv2.contourArea(contour))
    frame_h, frame_w = frame_shape[:2]
    frame_area = frame_h * frame_w
    if area < frame_area * 0.012 or area > frame_area * 0.42:
        return None

    x, y, w, h = cv2.boundingRect(contour)
    if w < 55 or h < 70:
        return None

    hull_points = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull_points))
    if hull_area <= 1.0:
        return None

    solidity = area / hull_area
    extent = area / max(float(w * h), 1.0)
    aspect = h / max(float(w), 1.0)
    if not (0.34 <= solidity <= 0.96 and 0.16 <= extent <= 0.74 and aspect >= 0.62):
        return None

    moments = cv2.moments(contour)
    if abs(moments["m00"]) < 1e-6:
        return None
    center = np.array(
        [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
        dtype=np.float64,
    )

    hull_idx = cv2.convexHull(contour, returnPoints=False)
    defects = None
    if hull_idx is not None and len(hull_idx) >= 4:
        defects = cv2.convexityDefects(contour, hull_idx)

    valleys: list[np.ndarray] = []
    defect_count = 0
    if defects is not None:
        for defect in defects[:, 0]:
            start_i, end_i, far_i, depth_raw = defect
            start = contour[start_i][0].astype(np.float64)
            end = contour[end_i][0].astype(np.float64)
            far = contour[far_i][0].astype(np.float64)
            depth = depth_raw / 256.0
            angle = _angle_degrees(start, far, end)
            if depth > max(12.0, h * 0.035) and angle < 105 and far[1] < y + h * 0.82:
                defect_count += 1
                valleys.append(far)

    hull = hull_points.reshape(-1, 2).astype(np.float64)
    radius = max(w, h)
    candidate_tips: list[np.ndarray] = []
    for point in hull:
        distance = float(np.linalg.norm(point - center))
        if point[1] < center[1] + h * 0.12 and distance > radius * 0.22:
            candidate_tips.append(point)

    # Add the highest contour points; these help when one finger is moving fast.
    contour_points = contour.reshape(-1, 2).astype(np.float64)
    high_points = sorted(contour_points, key=lambda p: p[1])[: min(18, len(contour_points))]
    candidate_tips.extend(high_points)

    fingertips = _cluster_fingertips(candidate_tips, max(18.0, w * 0.11))
    fingertips = [
        tip
        for tip in fingertips
        if y - h * 0.04 <= tip[1] <= y + h * 0.78
        and x - w * 0.10 <= tip[0] <= x + w * 1.10
    ][:5]

    min_fingers = int(os.environ.get("MIKE_MIN_FINGERS", "2"))
    if len(fingertips) < min_fingers or defect_count < max(1, min_fingers - 1):
        return None

    wrist_candidates = contour_points[contour_points[:, 1].argsort()][-12:]
    wrist = wrist_candidates.mean(axis=0)
    score = area * (1.0 + defect_count * 0.18 + len(fingertips) * 0.10) * (1.0 - abs(solidity - 0.72))

    return {
        "box": (x, y, w, h),
        "contour": contour,
        "center": center,
        "wrist": wrist,
        "fingertips": fingertips,
        "valleys": valleys,
        "defect_count": defect_count,
        "score": score,
    }


def _landmarks_from_hand_shape(shape, frame_w: int, frame_h: int, target_hand: str):
    x, y, w, h = shape["box"]
    center = shape["center"]
    wrist = shape["wrist"]
    tips = sorted(shape["fingertips"], key=lambda p: p[0])

    slots = np.array([0.14, 0.31, 0.49, 0.67, 0.84], dtype=np.float64)
    assigned: list[np.ndarray] = []
    used: set[int] = set()
    for slot in slots:
        slot_point = np.array([x + w * slot, y + h * 0.10], dtype=np.float64)
        best_i = None
        best_dist = float("inf")
        for i, tip in enumerate(tips):
            if i in used:
                continue
            dist = float(np.linalg.norm(tip - slot_point))
            if dist < best_dist:
                best_i = i
                best_dist = dist
        if best_i is not None and best_dist < max(w * 0.34, 45.0):
            used.add(best_i)
            assigned.append(tips[best_i])
        else:
            assigned.append(slot_point)

    if target_hand == "Right":
        thumb_tip = assigned[-1]
        finger_tips = assigned[:-1]
    else:
        thumb_tip = assigned[0]
        finger_tips = assigned[1:]

    raw = [wrist]

    thumb_base = wrist * 0.48 + center * 0.52
    thumb_points = [
        thumb_base,
        thumb_base * 0.62 + thumb_tip * 0.38,
        thumb_base * 0.35 + thumb_tip * 0.65,
        thumb_tip,
    ]
    raw.extend(thumb_points)

    for tip in finger_tips:
        direction = _unit(tip - center)
        base = center + direction * min(max(h * 0.16, 34.0), h * 0.28)
        raw.extend(
            [
                base,
                base * 0.62 + tip * 0.38,
                base * 0.34 + tip * 0.66,
                tip,
            ]
        )

    return [
        _SyntheticLandmark(
            min(max(point[0] / frame_w, 0.0), 1.0),
            min(max(point[1] / frame_h, 0.0), 1.0),
        )
        for point in raw[:21]
    ]


def _find_skin_contour(cv2, frame):
    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
    mask_y = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))

    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask_h1 = cv2.inRange(hsv, (0, 25, 50), (25, 190, 255))
    mask_h2 = cv2.inRange(hsv, (160, 25, 50), (180, 190, 255))
    mask = cv2.bitwise_or(mask_y, cv2.bitwise_or(mask_h1, mask_h2))

    face_cascade = getattr(_find_skin_contour, "_face_cascade", None)
    if face_cascade is None:
        cascade_path = os.path.join(
            cv2.data.haarcascades,
            "haarcascade_frontalface_default.xml",
        )
        face_cascade = cv2.CascadeClassifier(cascade_path)
        _find_skin_contour._face_cascade = face_cascade
    if not face_cascade.empty():
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(70, 70))
        for fx, fy, fw, fh in faces:
            pad = int(max(fw, fh) * 0.18)
            x1 = max(fx - pad, 0)
            y1 = max(fy - pad, 0)
            x2 = min(fx + fw + pad, frame.shape[1])
            y2 = min(fy + fh + pad, frame.shape[0])
            mask[y1:y2, x1:x2] = 0

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = 0.0
    for contour in contours:
        shape = _hand_shape_from_contour(cv2, contour, frame.shape)
        if shape is None:
            continue
        score = shape["score"]
        if score > best_score:
            best = shape
            best_score = score

    return best, mask


def _run_suit_up_contour_loop(
    cv2,
    cap,
    target_hand: str,
    stop_event: threading.Event,
) -> None:
    """Fallback gauntlet overlay when this MediaPipe build has no classic Hands."""
    progress = 0.0
    print(
        "Dress up: classic MediaPipe Hands is unavailable, using OpenCV contour mode. "
        f"Show your {target_hand.lower()} hand clearly. Say 'Mike, take off' or press q/Esc.",
        file=sys.stderr,
    )

    detected_run = 0
    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        found, _mask = _find_skin_contour(cv2, frame)
        if found is not None:
            frame_h, frame_w = frame.shape[:2]
            lm = _landmarks_from_hand_shape(found, frame_w, frame_h, target_hand)
            detected_run = min(detected_run + 1, 8)
            progress = min(1.0, progress + 0.055)
            if detected_run >= 2:
                _draw_suit_up_gauntlet(
                    frame,
                    lm,
                    progress,
                    target_hand,
                    finger_count=len(found["fingertips"]),
                )
        else:
            detected_run = 0
            progress = max(0.0, progress - 0.08)

        _show_dress_frame(cv2, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            stop_event.set()
            break


def _smooth_landmarks(previous, current, current_weight: float = 0.55):
    if previous is None or len(previous) != len(current):
        return [_SyntheticLandmark(point.x, point.y) for point in current]

    prev_weight = 1.0 - current_weight
    return [
        _SyntheticLandmark(
            previous[i].x * prev_weight + current[i].x * current_weight,
            previous[i].y * prev_weight + current[i].y * current_weight,
        )
        for i in range(len(current))
    ]


def _run_suit_up_task_loop(
    cv2,
    cap,
    target_hand: str,
    stop_event: threading.Event,
    landmarker,
    image_cls,
    image_format,
) -> None:
    progress = 0.0
    stable_run = 0
    smoothed = None
    last_timestamp = 0

    print(
        f"Dress up: real MediaPipe hand tracking online for {target_hand.lower()} hand. "
        "Say 'Mike, take off' or press q/Esc.",
        file=sys.stderr,
    )

    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = image_cls(image_format=image_format.SRGB, data=rgb)
            timestamp = int(time.monotonic() * 1000)
            if timestamp <= last_timestamp:
                timestamp = last_timestamp + 1
            last_timestamp = timestamp

            result = landmarker.detect_for_video(mp_image, timestamp)
            landmarks, label = _select_task_hand(result, target_hand)

            if landmarks is not None:
                stable_run = min(stable_run + 1, 10)
                smoothed = _smooth_landmarks(smoothed, landmarks)
                progress = min(1.0, progress + 0.075)
                if stable_run >= 2:
                    _draw_suit_up_gauntlet(
                        frame,
                        smoothed,
                        progress,
                        label or target_hand,
                        finger_count=5,
                    )
            else:
                stable_run = 0
                smoothed = None
                progress = max(0.0, progress - 0.12)

            _show_dress_frame(cv2, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                stop_event.set()
                break
    finally:
        try:
            landmarker.close()
        except Exception:
            pass


def _draw_alpha_poly(
    frame,
    points,
    fill: tuple[int, int, int],
    border: tuple[int, int, int],
    alpha: float,
) -> None:
    import cv2

    pts = _poly(points)
    if len(pts) < 3:
        return
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], fill, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    cv2.polylines(frame, [pts], True, border, 2, cv2.LINE_AA)


def _show_dress_frame(cv2, frame) -> None:
    cv2.imshow(DRESS_WINDOW, frame)
    try:
        cv2.setWindowProperty(DRESS_WINDOW, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def _task_handedness_label(result, index: int) -> str | None:
    if index >= len(result.handedness):
        return None
    categories = result.handedness[index]
    if not categories:
        return None
    return getattr(categories[0], "category_name", None) or getattr(categories[0], "display_name", None)


def _select_task_hand(result, target_hand: str):
    if not result.hand_landmarks:
        return None, None

    labels = [_task_handedness_label(result, i) for i in range(len(result.hand_landmarks))]
    for i, label in enumerate(labels):
        if label == target_hand:
            return result.hand_landmarks[i], label

    if len(result.hand_landmarks) == 1:
        return result.hand_landmarks[0], labels[0]

    return None, None


def _draw_suit_up_gauntlet(
    frame,
    lm,
    progress: float,
    target_hand: str,
    finger_count: int | None = None,
) -> None:
    """Draw layered armor plates over the tracked hand landmarks."""
    import cv2

    height, width = frame.shape[:2]
    pts = [_landmark_xy(lm, i, width, height) for i in range(21)]
    palm_span = max(float(np.linalg.norm(pts[5] - pts[17])), 48.0)
    visible_fingers = 5 if finger_count is None else max(1, min(5, finger_count))

    red = (28, 32, 172)
    deep_red = (16, 18, 92)
    gold = (38, 178, 236)
    dark_gold = (18, 104, 156)
    white_hot = (230, 255, 255)
    cyan = (255, 235, 88)
    shadow = (4, 6, 18)

    wrist = pts[0]
    index_mcp = pts[5]
    middle_mcp = pts[9]
    pinky_mcp = pts[17]
    palm_center = (wrist + index_mcp + middle_mcp + pts[13] + pinky_mcp) / 5.0
    forward = _unit(middle_mcp - wrist)
    side = np.array([-forward[1], forward[0]], dtype=np.float64)

    def plate_segment(a, b, start_width, end_width):
        axis = _unit(b - a)
        cross = np.array([-axis[1], axis[0]], dtype=np.float64)
        return [
            a + cross * start_width,
            b + cross * end_width,
            b - cross * end_width,
            a - cross * start_width,
        ]

    def draw_glow_circle(center, radius, color, strength=0.25):
        glow = frame.copy()
        cv2.circle(glow, center, radius, color, -1, cv2.LINE_AA)
        cv2.addWeighted(glow, strength, frame, 1.0 - strength, 0, frame)

    hull_src = _poly([pts[i] for i in (0, 1, 5, 9, 13, 17)])
    hull = cv2.convexHull(hull_src).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(hull)

    if progress < 1.0:
        sweep = int(y + h * ((time.time() * 1.7) % 1.0))
        cv2.line(frame, (x, sweep), (x + w, sweep), cyan, 1, cv2.LINE_AA)

    if progress >= 0.12:
        cuff_len = palm_span * 0.72
        cuff_width = palm_span * 1.35
        cuff = [
            wrist + side * cuff_width * 0.43 + forward * palm_span * 0.06,
            wrist + side * cuff_width * 0.58 - forward * cuff_len,
            wrist - side * cuff_width * 0.58 - forward * cuff_len,
            wrist - side * cuff_width * 0.43 + forward * palm_span * 0.06,
        ]
        _draw_alpha_poly(frame, [p + np.array([3, 4]) for p in cuff], shadow, shadow, 0.34)
        _draw_alpha_poly(frame, cuff, deep_red, gold, 0.78)
        cuff_core = plate_segment(
            wrist - forward * palm_span * 0.17,
            wrist - forward * palm_span * 0.55,
            palm_span * 0.31,
            palm_span * 0.43,
        )
        _draw_alpha_poly(frame, cuff_core, red, dark_gold, 0.78)

    if progress >= 0.28:
        _draw_alpha_poly(frame, hull + np.array([3, 4]), shadow, shadow, 0.30)
        _draw_alpha_poly(frame, hull, deep_red, gold, 0.48)

        left_panel = [wrist, index_mcp, palm_center + side * palm_span * 0.10, palm_center]
        right_panel = [wrist, palm_center, palm_center - side * palm_span * 0.10, pinky_mcp]
        top_panel = [
            index_mcp,
            middle_mcp + side * palm_span * 0.18,
            pts[13] - side * palm_span * 0.18,
            pinky_mcp,
            palm_center,
        ]
        _draw_alpha_poly(frame, left_panel, red, gold, 0.70)
        _draw_alpha_poly(frame, right_panel, red, gold, 0.70)
        _draw_alpha_poly(frame, top_panel, deep_red, dark_gold, 0.58)
        cv2.line(frame, tuple(wrist.astype(int)), tuple(palm_center.astype(int)), gold, 2)
        cv2.line(frame, tuple(index_mcp.astype(int)), tuple(pinky_mcp.astype(int)), gold, 2)
        for rib in (pts[5], pts[9], pts[13], pts[17]):
            cv2.line(
                frame,
                tuple(palm_center.astype(int)),
                tuple(rib.astype(int)),
                dark_gold,
                1,
                cv2.LINE_AA,
            )

    reactor_radius = max(9, int(palm_span * 0.16))
    if progress >= 0.42:
        center = tuple(palm_center.astype(int))
        pulse = 1.0 + 0.18 * np.sin(time.time() * 7.0)
        draw_glow_circle(center, int((reactor_radius + 16) * pulse), cyan, 0.18)
        draw_glow_circle(center, int((reactor_radius + 7) * pulse), white_hot, 0.12)
        cv2.circle(frame, center, reactor_radius + 3, gold, 2, cv2.LINE_AA)
        cv2.circle(frame, center, reactor_radius, white_hot, 1, cv2.LINE_AA)
        cv2.circle(frame, center, max(3, reactor_radius // 2), cyan, -1, cv2.LINE_AA)
        cv2.circle(frame, center, max(2, reactor_radius // 4), white_hot, -1, cv2.LINE_AA)

    finger_chains = (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    )
    if visible_fingers < 5:
        if target_hand == "Right":
            drawable_chains = finger_chains[-visible_fingers:]
        else:
            drawable_chains = finger_chains[:visible_fingers]
    else:
        drawable_chains = finger_chains

    for finger_idx, chain in enumerate(drawable_chains):
        threshold = 0.48 + finger_idx * 0.07
        if progress < threshold:
            continue
        chain_pts = [pts[i] for i in chain]
        for i in range(len(chain_pts) - 1):
            width_a = max(5.0, palm_span * (0.085 - i * 0.012))
            width_b = max(4.0, palm_span * (0.073 - i * 0.012))
            inset_a = _unit(chain_pts[i + 1] - chain_pts[i]) * palm_span * 0.025
            inset_b = _unit(chain_pts[i] - chain_pts[i + 1]) * palm_span * 0.025
            plate = plate_segment(
                chain_pts[i] + inset_a,
                chain_pts[i + 1] + inset_b,
                width_a,
                width_b,
            )
            _draw_alpha_poly(frame, [p + np.array([2, 3]) for p in plate], shadow, shadow, 0.25)
            _draw_alpha_poly(frame, plate, red if i % 2 == 0 else deep_red, gold, 0.82)

            seam_mid = ((chain_pts[i] + chain_pts[i + 1]) / 2).astype(int)
            cv2.circle(frame, tuple(seam_mid), max(2, int(palm_span * 0.018)), cyan, -1, cv2.LINE_AA)

        joint_radius = max(4, int(palm_span * 0.04))
        for joint in chain_pts[1:-1]:
            cv2.circle(frame, tuple(joint.astype(int)), joint_radius + 2, dark_gold, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(joint.astype(int)), joint_radius, gold, 1, cv2.LINE_AA)

        tip = chain_pts[-1].astype(int)
        draw_glow_circle(tuple(tip), max(6, int(palm_span * 0.055)), cyan, 0.10)
        cv2.circle(frame, tuple(tip), max(3, int(palm_span * 0.028)), white_hot, -1, cv2.LINE_AA)

    if progress >= 0.88:
        t = time.time()
        for i in range(10):
            angle = t * 1.4 + i * 0.65
            radius = palm_span * (0.62 + 0.08 * np.sin(t + i))
            spark = palm_center + np.array([np.cos(angle), np.sin(angle)]) * radius
            if 0 <= spark[0] < width and 0 <= spark[1] < height:
                cv2.circle(frame, tuple(spark.astype(int)), 2, cyan, -1, cv2.LINE_AA)


def request_suit_up() -> bool:
    """Ask the main thread to open dress-up camera while voice keeps listening."""
    if SUIT_UP_LOCK.locked() or SUIT_REQUEST_EVENT.is_set():
        print("Dress-up camera is already online.", file=sys.stderr)
        return False

    SUIT_STOP_EVENT.clear()
    SUIT_REQUEST_EVENT.set()
    return True


def start_suit_up_background() -> bool:
    """Start dress-up camera in a worker when no main-thread controller exists."""
    global SUIT_THREAD

    if SUIT_THREAD is not None and SUIT_THREAD.is_alive():
        print("Dress-up camera is already online.", file=sys.stderr)
        return False

    SUIT_STOP_EVENT.clear()
    SUIT_THREAD = threading.Thread(
        target=run_suit_up_loop,
        args=(SUIT_STOP_EVENT,),
        daemon=True,
    )
    SUIT_THREAD.start()
    return True


def stop_suit_up() -> None:
    SUIT_REQUEST_EVENT.clear()
    SUIT_STOP_EVENT.set()


def run_suit_up_loop(stop_event: threading.Event | None = None) -> None:
    """Webcam: track the target hand and draw a sci-fi gauntlet overlay."""
    if stop_event is None:
        stop_event = threading.Event()

    if not SUIT_UP_LOCK.acquire(blocking=False):
        print("Dress-up camera is already running.", file=sys.stderr)
        return

    hands = None
    cap = None
    try:
        try:
            cv2, mp_hands = _load_classic_hands()
        except ImportError:
            print("Install hand deps: pip install opencv-python mediapipe", file=sys.stderr)
            return

        target_hand = os.environ.get("MIKE_SUIT_HAND", "Left").strip().title()
        if target_hand not in {"Left", "Right"}:
            target_hand = "Left"

        cam_idx = int(os.environ.get("MIKE_CAMERA_INDEX", "0"))
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            _print_camera_error(cam_idx)
            return

        if mp_hands is None:
            try:
                landmarker, image_cls, image_format, model_path = _create_task_hand_landmarker()
            except Exception as e:
                print(f"MediaPipe task tracker could not start: {e}", file=sys.stderr)
                landmarker = image_cls = image_format = model_path = None

            if landmarker is not None:
                print(f"Using MediaPipe task model: {model_path}", file=sys.stderr)
                _run_suit_up_task_loop(
                    cv2,
                    cap,
                    target_hand,
                    stop_event,
                    landmarker,
                    image_cls,
                    image_format,
                )
                return

            _run_suit_up_contour_loop(cv2, cap, target_hand, stop_event)
            return

        hands = mp_hands.Hands(
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.5,
        )

        progress = 0.0
        print(
            f"Dress up: show your {target_hand.lower()} hand. "
            "Say 'Mike, take off' or press q/Esc.",
            file=sys.stderr,
        )

        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            target_lm = None
            seen_labels: list[str] = []
            if results.multi_hand_landmarks:
                handedness = results.multi_handedness or []
                for i, hand_lm in enumerate(results.multi_hand_landmarks):
                    label = target_hand
                    if i < len(handedness) and handedness[i].classification:
                        label = handedness[i].classification[0].label
                    seen_labels.append(label)
                    if label == target_hand:
                        target_lm = hand_lm.landmark
                        break

            if target_lm is not None:
                progress = min(1.0, progress + 0.045)
                _draw_suit_up_gauntlet(frame, target_lm, progress, target_hand)
            else:
                progress = max(0.0, progress - 0.08)

            _show_dress_frame(cv2, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                stop_event.set()
                break
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        if hands is not None:
            hands.close()
        try:
            import cv2

            cv2.destroyWindow(DRESS_WINDOW)
        except Exception:
            pass
        stop_event.set()
        SUIT_UP_LOCK.release()
        print("\nDress up offline.", file=sys.stderr)


def run_hands_loop() -> None:
    """Webcam: open palm (4 fingers) → wake; fist (0 fingers) → screen off."""
    try:
        cv2, mp_hands = _load_classic_hands()
    except ImportError:
        print("Install hand deps: pip install opencv-python mediapipe", file=sys.stderr)
        sys.exit(1)

    if mp_hands is None:
        print(
            "This MediaPipe build does not include the classic Hands API needed "
            "for gesture commands. Dress-up mode will use OpenCV fallback, but "
            "--hands needs a MediaPipe build with mp.solutions.hands.",
            file=sys.stderr,
        )
        sys.exit(1)

    cam_idx = int(os.environ.get("MIKE_CAMERA_INDEX", "0"))
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        _print_camera_error(cam_idx)
        sys.exit(1)

    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.5,
    )

    stable_need = 14
    fist_run = 0
    palm_run = 0
    last_action = 0.0
    cooldown = 2.5

    wake_reply = os.environ.get("MIKE_WAKE_REPLY", "At your service, sir.")
    off_reply = os.environ.get("MIKE_SCREEN_OFF_REPLY", "Take care, sir.")

    print(
        "Hands: OPEN PALM ~0.5s → wake | FIST ~0.5s → screen off | "
        "SWIPE left/right in air → next/prev app (Cmd+Tab). "
        "Grant Terminal Accessibility for key simulation. q or Ctrl+C to quit.",
        file=sys.stderr,
    )

    x_hist: deque[float] = deque(maxlen=18)
    last_swipe = 0.0
    swipe_cooldown = 1.1
    swipe_dx = 0.11
    min_step = 0.018

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            label = "no hand"
            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0].landmark
                n = _four_fingers_extended(lm)
                label = f"fingers {n}/4"
                x_hist.append(lm[9].x)
                if n == 0:
                    fist_run += 1
                    palm_run = 0
                elif n == 4:
                    palm_run += 1
                    fist_run = 0
                else:
                    fist_run = palm_run = 0
            else:
                fist_run = palm_run = 0
                x_hist.clear()

            now = time.time()
            if now - last_action < cooldown:
                fist_run = palm_run = 0

            # horizontal swipe → app switch (skip while holding fist/palm pose)
            if (
                len(x_hist) >= 12
                and now - last_swipe > swipe_cooldown
                and palm_run < 6
                and fist_run < 6
            ):
                dx = x_hist[-1] - x_hist[0]
                steps = [x_hist[i + 1] - x_hist[i] for i in range(len(x_hist) - 1)]
                peak = max(abs(s) for s in steps) if steps else 0
                same_left = sum(1 for s in steps if s < 0)
                same_right = sum(1 for s in steps if s > 0)
                if peak >= min_step and abs(dx) >= swipe_dx:
                    if dx < 0 and same_left >= len(steps) * 0.55:
                        print("→ swipe: next app", file=sys.stderr)
                        macos_switch_app(True)
                        last_swipe = now
                        x_hist.clear()
                    elif dx > 0 and same_right >= len(steps) * 0.55:
                        print("→ swipe: previous app", file=sys.stderr)
                        macos_switch_app(False)
                        last_swipe = now
                        x_hist.clear()

            if fist_run >= stable_need:
                print("→ hand: screen off", file=sys.stderr)
                speak(off_reply)
                display_sleep()
                last_action = now
                fist_run = palm_run = 0

            if palm_run >= stable_need:
                print("→ hand: wake", file=sys.stderr)
                display_wake()
                speak(wake_reply)
                last_action = now
                fist_run = palm_run = 0

            cv2.putText(
                frame,
                label,
                (10, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Mike — hands", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
        print("\nHands off.", file=sys.stderr)


def run_voice_with_dress_controller() -> None:
    """Run voice in the background so dress-up camera can stay controllable."""
    listener = threading.Thread(target=listen_loop, daemon=True)
    listener.start()

    try:
        while listener.is_alive():
            if SUIT_REQUEST_EVENT.wait(0.1):
                SUIT_REQUEST_EVENT.clear()
                if not SUIT_UP_LOCK.locked():
                    run_suit_up_loop(SUIT_STOP_EVENT)
            time.sleep(0.02)
    except KeyboardInterrupt:
        stop_suit_up()
        print("\nBye.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mike voice / hand helper")
    parser.add_argument(
        "--hands",
        action="store_true",
        help="Use webcam hand gestures only (no voice)",
    )
    parser.add_argument(
        "--both",
        action="store_true",
        help="Voice + hand gestures (camera + mic)",
    )
    parser.add_argument(
        "--dress-up",
        "--suit-up",
        dest="dress_up",
        action="store_true",
        help="Use webcam armor overlay only (no voice)",
    )
    args = parser.parse_args()

    if sum((args.hands, args.both, args.dress_up)) > 1:
        print("Use only one of --hands, --both, or --dress-up.", file=sys.stderr)
        sys.exit(1)

    if args.hands:
        run_hands_loop()
        return

    if args.dress_up:
        run_suit_up_loop()
        return

    if args.both:
        # OpenCV window must run on main thread on many macOS setups
        threading.Thread(target=listen_loop, daemon=True).start()
        run_hands_loop()
        return

    run_voice_with_dress_controller()


if __name__ == "__main__":
    main()
