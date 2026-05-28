import argparse
import threading
import queue
import time
import tempfile
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Resolve all paths relative to this file — fixes Windows CWD issues
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.bin_router import BinRouter, BinResult


def find_weights() -> str:
    """Auto-locate best.pt from the runs folder."""
    standard = ROOT / "runs" / "detect" / "waste_v1" / "weights" / "best.pt"
    if standard.exists():
        return str(standard)
    detect_dir = ROOT / "runs" / "detect"
    if detect_dir.exists():
        candidates = sorted(
            detect_dir.rglob("best.pt"), key=lambda p: p.stat().st_mtime
        )
        if candidates:
            found = candidates[-1]
            print(f"[detect] Auto-found weights: {found}")
            return str(found)
    print("[detect] ERROR: No trained weights found. Run  python train.py  first.")
    sys.exit(1)


# Class names — must match dataset.yaml order
CLASS_NAMES = [
    "plastic_bottle",
    "plastic_bag",
    "plastic_container",
    "styrofoam_cup",
    "PET_bottle",
    "plastic_wrap",
    "glass_bottle",
    "glass_jar",
    "broken_glass",
    "aluminum_can",
    "tin_can",
    "metal_lid",
    "foil",
    "paper_cup",
    "newspaper",
    "cardboard_box",
    "carton",
    "food_waste",
    "fruit_peel",
    "leaves",
    "wood_scrap",
    "battery",
    "electronics",
    "lightbulb",
    "cable",
    "diaper",
    "rubber_glove",
    "cigarette",
    "mixed_waste",
    "textile",
]

# ── Bilingual bin phrases ─────────────────────────────────────────────────────
# Structure: bin_key → { lang_code: spoken_phrase }
# Add more languages by adding keys below.
BIN_PHRASES: dict[str, dict[str, str]] = {
    "recycling": {
        "en": "Recycling bin",
        "ar": "صندوق إعادة التدوير",
    },
    "paper": {
        "en": "Paper bin",
        "ar": "صندوق الورق",
    },
    "organic": {
        "en": "Organic waste bin",
        "ar": "صندوق النفايات العضوية",
    },
    "hazardous": {
        "en": "Hazardous waste bin",
        "ar": "صندوق النفايات الخطرة",
    },
    "general": {
        "en": "General waste bin",
        "ar": "صندوق النفايات العامة",
    },
}

# ── Voice engine ──────────────────────────────────────────────────────────────


class VoiceAnnouncer:
    """
    Async voice engine — runs in a background thread so audio never
    blocks the detection loop.
    Uses gTTS (online) with automatic fallback to pyttsx3 (offline).
    """

    def __init__(
        self,
        lang1: str = "en",
        lang2: str = "ar",
        cooldown: float = 5.0,
        enabled: bool = True,
    ):
        self.lang1 = lang1
        self.lang2 = lang2
        self.cooldown = cooldown
        self.enabled = enabled
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._last_bin: str = ""
        self._last_t: float = 0.0
        self._engine = self._detect_engine()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        if enabled:
            self._thread.start()

    def announce(self, bin_key: str) -> None:
        """Non-blocking — call from detection loop."""
        if not self.enabled:
            return
        now = time.time()
        if bin_key == self._last_bin and (now - self._last_t) < self.cooldown:
            return  # same bin, too soon
        self._last_bin = bin_key
        self._last_t = now
        self._queue.put(bin_key)

    def stop(self) -> None:
        self._queue.put(None)

    def _detect_engine(self) -> str:
        try:
            from gtts import gTTS  # noqa
            import pygame  # noqa

            return "gtts+pygame"
        except ImportError:
            pass
        try:
            from gtts import gTTS  # noqa

            return "gtts+subprocess"
        except ImportError:
            pass
        try:
            import pyttsx3  # noqa

            return "pyttsx3"
        except ImportError:
            pass
        print("[voice] No TTS engine found. Run:  pip install gtts pygame")
        return "none"

    def _worker(self) -> None:
        if self._engine == "none":
            return
        if self._engine == "gtts+pygame":
            import pygame

            pygame.mixer.init()

        while True:
            bin_key = self._queue.get()
            if bin_key is None:
                break
            self._speak(bin_key)

    def _speak(self, bin_key: str) -> None:
        for lang in (self.lang1, self.lang2):
            phrase = BIN_PHRASES.get(bin_key, {}).get(lang)
            if not phrase:
                phrase = BIN_PHRASES.get("general", {}).get(lang, "General waste bin")
            if self._engine.startswith("gtts"):
                self._speak_gtts(phrase, lang)
            elif self._engine == "pyttsx3":
                self._speak_pyttsx3(phrase)

    def _speak_gtts(self, text: str, lang: str) -> None:
        try:
            from gtts import gTTS

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                tmp = f.name
            gTTS(text=text, lang=lang, slow=False).save(tmp)
            self._play_audio(tmp)
            os.unlink(tmp)
        except Exception as e:
            print(f"[voice] gTTS error: {e}")

    def _play_audio(self, path: str) -> None:
        if self._engine == "gtts+pygame":
            try:
                import pygame

                pygame.mixer.music.load(path)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.05)
                return
            except Exception:
                pass
        # Fallback: system player
        for player in ["mpg123", "mpg321", "afplay", "aplay"]:
            if (
                os.system(
                    f"where {player} >nul 2>&1"
                    if os.name == "nt"
                    else f"which {player} >/dev/null 2>&1"
                )
                == 0
            ):
                os.system(
                    f"{player} {path} >nul 2>&1"
                    if os.name == "nt"
                    else f"{player} {path} >/dev/null 2>&1"
                )
                return

    def _speak_pyttsx3(self, text: str) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[voice] pyttsx3 error: {e}")


@dataclass
class DetectionResult:
    bin_res: BinResult
    bbox: tuple

    @property
    def bin_key(self):
        return self.bin_res.bin_key

    @property
    def bin_label(self):
        return self.bin_res.bin_label

    @property
    def bin_color(self):
        return self.bin_res.bin_color

    @property
    def class_name(self):
        return self.bin_res.class_name

    @property
    def confidence(self):
        return self.bin_res.confidence


def draw_box(frame: np.ndarray, bin_res: BinResult) -> np.ndarray:
    x1 = int(bin_res.bbox[0])
    y1 = int(bin_res.bbox[1])
    x2 = int(bin_res.bbox[2])
    y2 = int(bin_res.bbox[3])
    color = bin_res.bin_color

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    label1 = f"{bin_res.class_name} {bin_res.confidence:.0%}"
    label2 = bin_res.bin_label  # plain text, no emoji

    (_, h1), _ = cv2.getTextSize(label1, font, 0.52, 1)
    (_, h2), _ = cv2.getTextSize(label2, font, 0.52, 2)
    pad = 6
    top = max(y1 - h1 - h2 - pad * 3, 0)
    box_w = (
        max(
            cv2.getTextSize(label1, font, 0.52, 1)[0][0],
            cv2.getTextSize(label2, font, 0.52, 2)[0][0],
        )
        + pad * 2
    )

    cv2.rectangle(frame, (x1, top), (x1 + box_w, y1), color, -1)
    cv2.putText(
        frame,
        label1,
        (x1 + pad, top + h1 + pad),
        font,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        label2,
        (x1 + pad, top + h1 + h2 + pad * 2),
        font,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def draw_hud(
    frame: np.ndarray, fps: float, last_bin: str, lang1: str, lang2: str
) -> np.ndarray:
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (360, 85), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}   Stream Active",
        (10, 22),
        font,
        0.55,
        (180, 255, 180),
        1,
        cv2.LINE_AA,
    )

    if last_bin:
        phrase1 = BIN_PHRASES.get(last_bin, {}).get(lang1, "")
        phrase2 = BIN_PHRASES.get(last_bin, {}).get(lang2, "")
        # OpenCV can't render Arabic — show transliteration on screen
        if lang2 == "ar":
            phrase2 = {
                "recycling": "Sundooq e'aadat at-tadweer",
                "paper": "Sundooq al-waraq",
                "organic": "Sundooq an-nifayat al-'udwiya",
                "hazardous": "Sundooq an-nifayat al-khatira",
                "general": "Sundooq an-nifayat al-'amma",
            }.get(last_bin, phrase2)
        cv2.putText(
            frame,
            f"{lang1.upper()}: {phrase1}",
            (10, 50),
            font,
            0.52,
            (255, 255, 150),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"{lang2.upper()}: {phrase2}",
            (10, 72),
            font,
            0.52,
            (150, 220, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


def open_stream(source) -> cv2.VideoCapture:

    if isinstance(source, str) and source.startswith("rtsp"):

        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    else:

        cap = cv2.VideoCapture(source)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    # Stream optimization
    cap.set(cv2.CAP_PROP_FPS, 30)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)

    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    return cap


def run(args):
    weights_path = args.weights if args.weights != "_auto_" else find_weights()
    weights_path = str(Path(weights_path).resolve())
    print(f"[detect] Weights    : {weights_path}")

    model = YOLO(weights_path)
    config = str((ROOT / args.config).resolve())
    print(f"[detect] Config     : {config}")
    router = BinRouter(config)

    voice = VoiceAnnouncer(
        lang1=args.lang1,
        lang2=args.lang2,
        cooldown=args.cooldown,
        enabled=not args.no_voice,
    )

    source = int(args.source) if args.source.isdigit() else args.source
    cap = open_stream(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {source}")
        sys.exit(1)

    save_dir = (ROOT / args.output).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  Source      : {source}")
    print(f"  Languages   : {args.lang1} + {args.lang2}")
    print(f"  Voice conf  : {args.voice_conf:.0%}   Draw conf: {args.draw_conf:.0%}")
    print(f"  Cooldown    : {args.cooldown}s")
    print(f"  Press Q to quit\n")

    fps_timer = time.time()
    fps_count = 0
    fps_display = 0.0
    last_bin = ""
    frame_idx = 0
    PROCESS_EVERY_N_FRAMES = 2
    writer = None
    track_history = {}
    REQUIRED_FRAMES = 2
    announced_tracks = {}

    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(save_dir / "output.mp4"), fourcc, 20.0, (W, H))

    while True:
        ret, frame = cap.read()

        if frame_idx % PROCESS_EVERY_N_FRAMES != 0:
            frame_idx += 1
            continue
        expired = []
        for tid, t in announced_tracks.items():
            if time.time() - t > 20:
                expired.append(tid)
        for tid in expired:
            del announced_tracks[tid]
        if not ret:
            if str(source).startswith("rtsp"):
                print("[stream] Reconnecting in 2s...")
                time.sleep(2)
                cap.release()
                cap = open_stream(source)
                continue
            break

        results = model.track(
            frame,
            conf=args.draw_conf,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        frame_bins: list[DetectionResult] = []

        for result in results:
            for box in result.boxes:

                track_id = None

                if box.id is not None:
                    track_id = int(box.id[0])

                cls_id = int(box.cls[0])

                cls_name = (
                    CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "unknown"
                )

                # Stability voting
                if track_id is not None:

                    if track_id not in track_history:

                        track_history[track_id] = {"class": cls_name, "count": 1}

                    else:

                        if track_history[track_id]["class"] == cls_name:

                            track_history[track_id]["count"] += 1

                        else:

                            track_history[track_id] = {"class": cls_name, "count": 1}

                conf = float(box.conf[0])

                # Skip person/face — not a waste item
                if cls_name in ("person", "face") or cls_id >= len(CLASS_NAMES):
                    continue

                bin_res = router.route(cls_id, cls_name, conf)
                if bin_res:
                    xyxy = box.xyxy[0].tolist()
                    frame_bins.append(DetectionResult(bin_res=bin_res, bbox=xyxy))

        if frame_bins:
            best = max(frame_bins, key=lambda d: d.confidence)
            last_bin = best.bin_key

            # Voice only fires at >= voice_conf (default 95%)
            stable = (
                track_id is not None
                and track_history[track_id]["count"] >= REQUIRED_FRAMES
            )
            if best.confidence >= args.voice_conf and stable:
                if track_id is not None:
                    if track_id not in announced_tracks:
                        voice.announce(best.bin_key)
                        announced_tracks[track_id] = time.time()

            for det in frame_bins:
                det.bin_res.bbox = det.bbox
                frame = draw_box(frame, det.bin_res)
                status = "VOICE" if det.confidence >= args.voice_conf else "silent"
                print(
                    f"[{frame_idx:06d}] {det.class_name:20s}  "
                    f"{det.confidence:.2%}  {status}  ->  {det.bin_label}"
                )

        fps_count += 1
        if (elapsed := time.time() - fps_timer) >= 1.0:
            fps_display = fps_count / elapsed
            fps_count = 0
            fps_timer = time.time()

        frame = draw_hud(frame, fps_display, last_bin, args.lang1, args.lang2)

        if args.show:
            cv2.imshow("Waste Detector — Q to quit", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break

        if writer:
            writer.write(frame)

        frame_idx += 1

    voice.stop()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("\n[done]")


def main():
    p = argparse.ArgumentParser(description="Waste detector — bilingual voice")
    p.add_argument("--source", default="0", help="0=webcam | rtsp://... | video.mp4")
    p.add_argument(
        "--weights",
        default="_auto_",
        help="Path to best.pt  (auto-detected by default)",
    )
    p.add_argument("--config", default="configs/bin_routing.yaml")
    p.add_argument("--output", default="runs/output")
    p.add_argument("--lang1", default="en", help="Primary language")
    p.add_argument("--lang2", default="ar", help="Secondary language")
    p.add_argument(
        "--cooldown",
        type=float,
        default=3.0,
        help="Seconds between announcements (default 3)",
    )
    p.add_argument(
        "--voice-conf",
        type=float,
        default=0.80,
        dest="voice_conf",
        help="Confidence threshold for voice (default 0.80 = 80%%)",
    )
    p.add_argument(
        "--draw-conf",
        type=float,
        default=0.50,
        dest="draw_conf",
        help="Confidence threshold to draw box (default 0.50)",
    )
    p.add_argument("--show", action="store_true", help="Show live window")
    p.add_argument("--save-video", action="store_true", dest="save_video")
    p.add_argument("--no-voice", action="store_true", dest="no_voice")
    run(p.parse_args())


if __name__ == "__main__":
    main()
