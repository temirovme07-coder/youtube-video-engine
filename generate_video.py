#!/usr/bin/env python3
"""
Automated $0-Cost Cloud YouTube Video Generation Engine.

Pipeline:
  Step A: Cinematic Gemini Director scripting & multi-image beats (3-5 distinct visual prompts
          with emotion, camera_motion, and color_palette per block) + 3 high-CTR thumbnail prompts.
  Step B: Voiceover (.mp3) & word-level timing (.srt + pixel-accurate .ass) via Edge-TTS.
  Step C: Dual Free AI Image Engine — Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell)
          + Hugging Face Inference API (black-forest-labs/FLUX.1-schnell) with fast_fallback /
          best_of_both sharpness selection and safe 2-worker concurrency (zero watermarks).
  Step D: Smooth director-assigned Ken Burns assembly + ambient background music mixing
          (volume=0.14, 1.5s fade-in, 2s fade-out) + optional dynamic subtitle burning via FFmpeg.
  Step E: Delivery of 3 thumbnails + final_video.mp4 (auto-split if >50MB) via Telegram Bot API.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
import google.generativeai as genai
import requests
from mutagen.mp3 import MP3
from PIL import Image, ImageFilter, ImageOps, ImageStat

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("yt-auto-engine")

# ---------------------------------------------------------------------------
# Constants & Niche Definitions
# ---------------------------------------------------------------------------

DEFAULT_VOICE = "en-US-ChristopherNeural"
FPS = 30
TELEGRAM_MAX_BYTES = 48 * 1024 * 1024  # 48 MB safety margin below 50 MB Bot API limit
TELEGRAM_TIMEOUT = (15, 60)  # (connect_timeout, read_timeout) seconds
TELEGRAM_MAX_RETRIES = 2  # initial attempt + up to 2 retries
TELEGRAM_RETRY_PAUSE_SEC = 3.0
CF_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
HF_FLUX_MODEL = "black-forest-labs/FLUX.1-schnell"
HF_ROUTER_URL = f"https://router.huggingface.co/hf-inference/models/{HF_FLUX_MODEL}"
HF_LEGACY_URL = f"https://api-inference.huggingface.co/models/{HF_FLUX_MODEL}"
CF_REQUEST_TIMEOUT = 40
IMAGE_REQUEST_TIMEOUT = 15
IMAGE_MAX_RETRIES = 3
IMAGE_RETRY_PAUSE_SEC = 2.0
IMAGE_MAX_WORKERS = 2
VALID_IMAGE_MODES = ("fast_fallback", "best_of_both")
BGM_VOLUME = 0.14
BGM_FADE_IN_SEC = 1.5
BGM_FADE_OUT_SEC = 2.0
SFX_VOLUME = 0.22
HOOK_FAST_WINDOW_SEC = 3.5

VALID_NICHES = (
    "finance_all",
    "psychology",
    "stickman_history",
    "shorts_fitness_3d",
    "shorts_stoic_series",
)
VALID_MODES = ("auto", "custom_script")
VALID_FORMATS = ("long", "short")

STYLE_LOCK: Dict[str, Dict[str, Any]] = {
    "finance_all": {
        "label": "Personal, Career & Company Finance",
        "description": "Personal finance, career growth, investing, and corporate finance breakdowns.",
        "style": (
            "clean modern editorial financial illustration, sleek minimalist infographics, "
            "rich dark navy, emerald green, and gold accents, crisp geometric shapes, "
            "soft atmospheric lighting, high-contrast visual storytelling, ultra sharp vector-editorial look"
        ),
        "palette": ((10, 20, 42), (16, 85, 65), (212, 175, 55)),
        "tone": "authoritative, insightful, practical, data-driven, and engaging",
        "extra_rule": (
            "Translate abstract money concepts into concrete visual metaphors "
            "(rising gold bars, sleek skyline silhouettes, minimalist charts without unreadable text, "
            "vault doors, chess pieces, compasses, balance scales)."
        ),
    },
    "psychology": {
        "label": "Human Nature & Psychology",
        "description": "Deep dives into human behavior, cognitive biases, persuasion, and dark psychology.",
        "style": (
            "moody dark chiaroscuro oil painting, surreal psychological symbolism, "
            "dramatic shadows, rich brushwork texture, warm amber candlelight against deep indigo-black voids, "
            "museum-grade fine art composition"
        ),
        "palette": ((16, 14, 24), (48, 30, 36), (205, 145, 78)),
        "tone": "captivating, introspective, thought-provoking, and slightly mysterious",
        "extra_rule": (
            "Use evocative psychological metaphors such as cracked porcelain masks, mirrors, "
            "silhouettes in corridors, chessboards in shadow, golden threads, hourglasses, and labyrinths."
        ),
    },
    "stickman_history": {
        "label": "Historical Facts & Stories",
        "description": "Fast-paced, witty, and vivid historical explainer stories.",
        "style": (
            "expressive 2D stickman explainer cartoon, bold clean black ink outlines, "
            "vintage textured parchment and muted colored backgrounds, humorous clear silhouettes, "
            "hand-drawn editorial comic illustration aesthetic, high readability"
        ),
        "palette": ((236, 222, 194), (176, 132, 86), (48, 38, 30)),
        "tone": "witty, fast-paced, curious, accessible, and story-driven",
        "extra_rule": (
            "Keep stickman characters expressive with iconic period props (helmets, scrolls, crowns, "
            "swords, ships, old maps) on clean vintage parchment backgrounds."
        ),
    },
    "shorts_fitness_3d": {
        "label": "3D Fitness Form & Anatomy Guide",
        "description": "Exact exercise execution guide showing proper posture and target muscles.",
        "style": (
            "sleek 3D anatomical character render in a dark studio gym, "
            "glowing red and orange highlighted target muscle groups demonstrating proper posture, "
            "clean matte charcoal floor, dramatic overhead studio rim light, photorealistic biomechanics visualization"
        ),
        "palette": ((14, 16, 22), (46, 22, 20), (255, 92, 34)),
        "tone": "energetic, precise, motivating, coaching-style, and crystal clear",
        "extra_rule": (
            "Show exact joint angles, spine alignment, foot placement, and highlighted glowing "
            "red/orange primary muscle fibers across setup, peak contraction, eccentric phase, and common mistake comparison."
        ),
    },
    "shorts_stoic_series": {
        "label": "Daily Stoicism Series (Cliffhanger)",
        "description": "Daily Stoic philosophy storytelling ending on a cliffhanger for Part 2.",
        "style": (
            "cinematic ancient Roman historical drama photography, obsidian shadows, warm golden rim lighting, "
            "drifting subtle dust motes in moody shaft of light, atmospheric stone and bronze textures, "
            "ultra-detailed film grain aesthetic — vary scenes across Roman senators, emperors in armor, "
            "candlelit scroll desks, storm-swept Mediterranean cliffs, rain-soaked courtyards, and human characters "
            "acting out the story (NEVER repeat generic marble busts or statues across consecutive scenes)"
        ),
        "palette": ((12, 12, 14), (36, 32, 28), (222, 178, 92)),
        "tone": "calm, resonant, timeless, authoritative, and suspenseful at the ending",
        "extra_rule": (
            "CRITICAL VISUAL VARIETY: Depict REAL living historical scenes and distinct symbolic moments "
            "(emperors writing by oil lamp, soldiers standing firm in rain, roaring senate halls, cracked hourglasses, "
            "hand gripping a wooden sword hilt, stormy harbor ships) — do NOT output repetitive marble busts or statues. "
            "CRITICAL NARRATION: End the final narration block with a compelling cliffhanger hook such as "
            "'Follow for Part 2.' or 'Continued in the next part.' leaving the viewer eager to hear the conclusion."
        ),
    },
}

DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
]

KEN_BURNS_EFFECTS = ("zoom_in", "pan_right", "zoom_out", "pan_left")

# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class Config:
    niche: str
    mode: str
    video_format: str
    topic: str
    voice: str
    subtitles: bool
    chat_id: str
    gemini_api_key: str
    telegram_bot_token: str
    output_dir: Path
    image_mode: str = "fast_fallback"
    target_minutes: Optional[float] = None
    cf_account_id: Optional[str] = None
    cf_api_token: Optional[str] = None
    hf_token: Optional[str] = None
    gemini_model_override: Optional[str] = None
    bgm_path: Optional[Path] = None

    @property
    def has_cloudflare(self) -> bool:
        return bool(self.cf_account_id and self.cf_api_token)

    @property
    def has_huggingface(self) -> bool:
        return bool(self.hf_token)

    @property
    def width(self) -> int:
        return 1920 if self.video_format == "long" else 1080

    @property
    def height(self) -> int:
        return 1080 if self.video_format == "long" else 1920

    @property
    def aspect_phrase(self) -> str:
        return (
            "widescreen 16:9 cinematic composition"
            if self.video_format == "long"
            else "vertical 9:16 mobile portrait composition, centered subject"
        )

    @property
    def is_short(self) -> bool:
        return self.video_format == "short"


@dataclass
class NarrationBlock:
    index: int
    narration: str
    image_prompts: List[str]
    chapter: str = ""
    emotion: str = ""
    color_palette: str = ""
    camera_motion: List[str] = field(default_factory=list)
    audio_path: Optional[Path] = None
    duration: float = 0.0
    segment_path: Optional[Path] = None
    segment_duration: float = 0.0
    word_timings: List[Tuple[float, float, str]] = field(default_factory=list)
    image_paths: List[Path] = field(default_factory=list)


@dataclass
class VideoPlan:
    title: str
    description: str
    tags: List[str]
    thumbnail_prompts: List[str]
    blocks: List[NarrationBlock]


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def load_config() -> Config:
    parser = argparse.ArgumentParser(
        description="Automated $0-cost YouTube Video Generation Engine"
    )
    parser.add_argument("--niche", default=os.getenv("NICHE", "finance_all"))
    parser.add_argument("--mode", default=os.getenv("MODE", "auto"))
    parser.add_argument("--format", dest="video_format", default=os.getenv("FORMAT", "short"))
    parser.add_argument("--topic", default=os.getenv("TOPIC", ""))
    parser.add_argument("--voice", default=os.getenv("VOICE", DEFAULT_VOICE))
    parser.add_argument("--subtitles", default=os.getenv("SUBTITLES", "true"))
    parser.add_argument("--chat-id", dest="chat_id", default=os.getenv("CHAT_ID", ""))
    parser.add_argument("--output-dir", dest="output_dir", default=os.getenv("OUTPUT_DIR", "output"))
    parser.add_argument(
        "--image-mode",
        dest="image_mode",
        default=os.getenv("IMAGE_MODE", "fast_fallback"),
    )
    parser.add_argument(
        "--target-minutes",
        dest="target_minutes",
        default=os.getenv("TARGET_MINUTES", "auto"),
    )
    parser.add_argument("--bgm-path", dest="bgm_path", default=os.getenv("BGM_PATH", ""))
    args = parser.parse_args()

    niche = (args.niche or "").strip().lower()
    mode = (args.mode or "").strip().lower()
    video_format = (args.video_format or "").strip().lower()
    image_mode = (args.image_mode or "fast_fallback").strip().lower()
    target_minutes_raw = str(args.target_minutes or "").strip().lower()
    target_minutes: Optional[float] = None
    if video_format == "long" and target_minutes_raw and target_minutes_raw != "auto":
        try:
            parsed_mins = float(target_minutes_raw)
            if parsed_mins > 0:
                target_minutes = parsed_mins
        except ValueError:
            log.warning("Ignoring invalid TARGET_MINUTES='%s'; using auto long duration.", target_minutes_raw)
    topic = (args.topic or "").strip()
    voice = (args.voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    subtitles = parse_bool(args.subtitles, default=True)
    chat_id = (args.chat_id or "").strip()
    gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    telegram_bot_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    gemini_model_override = (os.getenv("GEMINI_MODEL") or "").strip() or None
    cf_account_id = (os.getenv("CF_ACCOUNT_ID") or "").strip() or None
    cf_api_token = (os.getenv("CF_API_TOKEN") or "").strip() or None
    hf_token = (os.getenv("HF_TOKEN") or "").strip() or None
    bgm_raw = (args.bgm_path or "").strip()
    bgm_path = Path(bgm_raw).resolve() if bgm_raw else None

    if niche not in VALID_NICHES:
        raise ValueError(f"Invalid NICHE '{niche}'. Must be one of: {', '.join(VALID_NICHES)}")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid MODE '{mode}'. Must be one of: {', '.join(VALID_MODES)}")
    if video_format not in VALID_FORMATS:
        raise ValueError(f"Invalid FORMAT '{video_format}'. Must be one of: {', '.join(VALID_FORMATS)}")
    if image_mode not in VALID_IMAGE_MODES:
        raise ValueError(f"Invalid IMAGE_MODE '{image_mode}'. Must be one of: {', '.join(VALID_IMAGE_MODES)}")
    if not topic:
        raise ValueError("TOPIC is required (or custom script text when MODE=custom_script).")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required.")
    if not (cf_account_id and cf_api_token) and not hf_token:
        raise ValueError(
            "At least one image provider secret is required: "
            "CF_ACCOUNT_ID + CF_API_TOKEN (Cloudflare Workers AI) and/or HF_TOKEN (Hugging Face)."
        )

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    return Config(
        niche=niche,
        mode=mode,
        video_format=video_format,
        topic=topic,
        voice=voice,
        subtitles=subtitles,
        chat_id=chat_id,
        gemini_api_key=gemini_api_key,
        telegram_bot_token=telegram_bot_token,
        output_dir=output_dir,
        image_mode=image_mode,
        target_minutes=target_minutes,
        cf_account_id=cf_account_id,
        cf_api_token=cf_api_token,
        hf_token=hf_token,
        gemini_model_override=gemini_model_override,
        bgm_path=bgm_path,
    )


def check_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Required binary '{tool}' not found in PATH.")


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, label: str = "command") -> subprocess.CompletedProcess:
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-25:])
        raise RuntimeError(f"{label} failed (exit {result.returncode}):\n{tail}")
    return result


def probe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = run_cmd(cmd, label=f"ffprobe {path.name}")
    return float(result.stdout.strip())


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_ass_timestamp(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hours, rem = divmod(cs_total, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def normalize_visual_prompt(
    raw: str,
    style_lock: str,
    aspect_phrase: str,
    color_palette: str = "",
    emotion: str = "",
    max_len: int = 1500,
) -> str:
    prompt = clean_text(raw)
    prompt = prompt.replace('"', "").replace("`", "")
    parts = [prompt]
    if emotion and emotion.lower() not in prompt.lower():
        parts.append(f"emotional mood: {emotion}")
    if color_palette and color_palette.lower()[:12] not in prompt.lower():
        parts.append(f"color palette & lighting: {color_palette}")
    style_snippet = style_lock.split(",")[0].strip().lower()
    if style_snippet not in prompt.lower():
        parts.append(style_lock)
    parts.append(aspect_phrase)
    parts.append("photorealistic rich detail, no watermark, no logo, no gibberish text, crisp sharp focus")
    full = ", ".join(p for p in parts if p)
    if len(full) > max_len:
        tail = f", {style_lock}, {aspect_phrase}, no watermark, no logo, crisp focus"
        allowed_head = max(200, max_len - len(tail))
        head = prompt[:allowed_head].rsplit(" ", 1)[0].rstrip(",.;:")
        full = f"{head}{tail}"
    return full


def normalize_camera_motions(raw_motions: List[str], beat_count: int, prev_motion: str = "") -> List[str]:
    """Ensure every image frame gets an alternating valid Ken Burns camera motion."""
    valid = set(KEN_BURNS_EFFECTS)
    result: List[str] = []
    last = prev_motion
    fallback_idx = 0

    for i in range(beat_count):
        candidate = clean_text(raw_motions[i]).lower() if i < len(raw_motions) else ""
        if candidate not in valid or candidate == last:
            # Pick next motion in rotation different from last
            for step in range(len(KEN_BURNS_EFFECTS)):
                pick = KEN_BURNS_EFFECTS[(fallback_idx + step) % len(KEN_BURNS_EFFECTS)]
                if pick != last:
                    candidate = pick
                    fallback_idx = (fallback_idx + step + 1) % len(KEN_BURNS_EFFECTS)
                    break
        result.append(candidate)
        last = candidate
    return result


def extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        data = json.loads(candidate)
        if isinstance(data, dict):
            return data
    raise ValueError("No valid JSON object found in Gemini response.")


def split_custom_script_into_blocks(script_text: str, is_short: bool) -> List[str]:
    """Split a user-provided custom script verbatim into balanced narration blocks."""
    target_words = 19 if is_short else 29
    max_words = 25 if is_short else 38
    min_words = 10 if is_short else 16

    paragraphs = [clean_text(p) for p in re.split(r"\n+", script_text.strip()) if clean_text(p)]
    sentences: List[str] = []
    for p in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+", p)
        sentences.extend(s.strip() for s in parts if s.strip())

    if not sentences:
        sentences = [clean_text(script_text)]

    blocks: List[str] = []
    current_words: List[str] = []

    for sent in sentences:
        sent_words = sent.split()
        if len(sent_words) > max_words:
            # Flush existing block if substantive
            if len(current_words) >= min_words:
                blocks.append(" ".join(current_words))
                current_words = []
            # Split long sentence on commas/semicolons or evenly
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
            for clause in clauses:
                cw = clause.split()
                if current_words and len(current_words) + len(cw) > max_words:
                    blocks.append(" ".join(current_words))
                    current_words = []
                if len(cw) > max_words:
                    # Hard chunk long unpunctuated clause
                    for i in range(0, len(cw), target_words):
                        chunk = cw[i : i + target_words]
                        if current_words:
                            blocks.append(" ".join(current_words))
                            current_words = []
                        blocks.append(" ".join(chunk))
                else:
                    current_words.extend(cw)
            continue

        if current_words and len(current_words) + len(sent_words) > max_words:
            blocks.append(" ".join(current_words))
            current_words = list(sent_words)
        else:
            current_words.extend(sent_words)
            if len(current_words) >= target_words:
                blocks.append(" ".join(current_words))
                current_words = []

    if current_words:
        if blocks and len(current_words) < min_words // 2 and len(blocks[-1].split()) + len(current_words) <= max_words + 6:
            blocks[-1] = f"{blocks[-1]} {' '.join(current_words)}"
        else:
            blocks.append(" ".join(current_words))

    return [b for b in blocks if clean_text(b)]


def enforce_image_beat_count(prompts: List[str], narration: str, min_beats: int = 3, max_beats: int = 5) -> List[str]:
    """Guarantee every narration block has 3 to 5 distinct sequential visual prompts."""
    cleaned: List[str] = []
    seen = set()
    for p in prompts:
        cp = clean_text(p)
        if cp and cp.lower() not in seen:
            cleaned.append(cp)
            seen.add(cp.lower())

    if len(cleaned) > max_beats:
        return cleaned[:max_beats]

    fallback_angles = [
        "wide establishing angle revealing the full dramatic scene",
        "tight cinematic close-up focusing on the key symbolic detail",
        "dynamic low-angle perspective creating strong visual momentum",
        "over-the-shoulder viewpoint emphasizing depth and contrast",
    ]
    base = cleaned[-1] if cleaned else f"dramatic visual metaphor illustrating: {narration[:180]}"
    i = 0
    while len(cleaned) < min_beats:
        variant = f"{base}, {fallback_angles[i % len(fallback_angles)]}"
        cleaned.append(variant)
        i += 1
    return cleaned


def enforce_stoic_cliffhanger(blocks: List[NarrationBlock]) -> None:
    if not blocks:
        return
    last_text = blocks[-1].narration.strip()
    lower = last_text.lower()
    if any(k in lower for k in ("part 2", "next part", "continued", "follow for")):
        return
    if not last_text.endswith((".", "!", "?")):
        last_text += "."
    blocks[-1].narration = f"{last_text} But what happened next changed everything. Follow for Part 2."


# ---------------------------------------------------------------------------
# Step A: Gemini Scripting & Multi-Image Beats
# ---------------------------------------------------------------------------


class GeminiClient:
    def __init__(self, api_key: str, model_override: Optional[str] = None) -> None:
        genai.configure(api_key=api_key)
        self.model_override = model_override
        self._active_model_name: Optional[str] = None
        self._active_model: Optional[genai.GenerativeModel] = None

    def _candidate_model_names(self) -> List[str]:
        if self._active_model_name:
            return [self._active_model_name]

        candidates: List[str] = []
        if self.model_override:
            candidates.append(self.model_override)
        for m in DEFAULT_GEMINI_MODELS:
            if m not in candidates:
                candidates.append(m)

        # Dynamically discover any active generateContent models on the user's key
        try:
            discovered = []
            for model_info in genai.list_models():
                methods = getattr(model_info, "supported_generation_methods", []) or []
                if "generateContent" in methods:
                    name = getattr(model_info, "name", "").replace("models/", "")
                    if name and name not in candidates:
                        discovered.append(name)
            # Prefer flash / lite models first to stay on free tier
            discovered.sort(
                key=lambda n: (
                    0 if "flash-lite" in n else 1 if "flash" in n else 2 if "gemma" in n else 3,
                    n,
                )
            )
            candidates.extend(discovered)
        except Exception as exc:
            log.warning("Could not list Gemini models dynamically: %s", exc)

        return candidates

    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.75) -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        models_to_try = self._candidate_model_names()

        for model_name in models_to_try:
            generation_config = {
                "temperature": temperature,
                "response_mime_type": "application/json",
            }
            for attempt in range(1, 4):
                try:
                    model = (
                        self._active_model
                        if self._active_model_name == model_name and self._active_model is not None
                        else genai.GenerativeModel(
                            model_name=model_name,
                            system_instruction=system_prompt,
                        )
                    )
                    response = model.generate_content(
                        user_prompt,
                        generation_config=generation_config,
                    )
                    text = getattr(response, "text", None)
                    if not text:
                        raise ValueError("Empty response text from Gemini.")
                    parsed = extract_json_object(text)
                    if self._active_model_name != model_name:
                        self._active_model_name = model_name
                        self._active_model = model
                        log.info("Using Gemini model: %s", model_name)
                    return parsed
                except Exception as exc:
                    last_error = exc
                    msg = str(exc).lower()
                    # If model doesn't exist / is retired / unsupported, skip straight to next model
                    if any(
                        token in msg
                        for token in (
                            "not found",
                            "404",
                            "not supported",
                            "deprecated",
                            "invalid argument",
                            "permission denied",
                        )
                    ):
                        log.warning("Gemini model '%s' unavailable (%s); trying fallback...", model_name, exc)
                        self._active_model_name = None
                        self._active_model = None
                        break
                    # If MIME type json not supported (e.g. older/gemma model), retry without it
                    if "response_mime_type" in msg or "mime" in msg:
                        generation_config.pop("response_mime_type", None)
                    wait_s = (6 if "429" in msg or "quota" in msg or "rate" in msg else 2) * attempt
                    log.warning(
                        "Gemini call failed on '%s' (attempt %d/3): %s. Retrying in %ds...",
                        model_name, attempt, exc, wait_s,
                    )
                    time.sleep(wait_s)

        raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


def build_video_plan(cfg: Config) -> VideoPlan:
    log.info("Step A: Generating cinematic director script & multi-image beats with Gemini...")
    niche_cfg = STYLE_LOCK[cfg.niche]
    style_desc = niche_cfg["style"]
    client = GeminiClient(cfg.gemini_api_key, cfg.gemini_model_override)

    system_prompt = (
        "You are an award-winning film director, cinematographer, and elite YouTube retention scriptwriter. "
        "STRICT REQUIREMENT: Output strictly in English and return ONLY valid JSON with no commentary. "
        f"Niche: {niche_cfg['label']} ({niche_cfg['description']}). "
        f"Tone: {niche_cfg['tone']}. "
        f"Visual STYLE_LOCK: {style_desc}. "
        f"Niche rule: {niche_cfg['extra_rule']} "
        "CRITICAL CINEMATIC DIRECTOR RULES for every single image_prompt:\n"
        "1) Exact subject & specific action/event happening in that moment — NEVER repeat generic busts, statues, or static portraits across scenes!\n"
        "2) Facial expression and body language reflecting the block's exact emotion.\n"
        "3) Rich, concrete, detailed background environment (architecture, weather, props, depth).\n"
        "4) Specific lighting, shadows, and color palette matching the mood.\n"
        "5) Camera composition & lens framing (extreme close-up, wide establishing shot, over-the-shoulder, low-angle hero shot, dutch angle, etc.).\n"
        "NO gibberish text, NO captions, NO watermarks, and NO vague keyword lists — write each prompt as a vivid, self-contained film still description."
    )

    if cfg.mode == "custom_script":
        plan = _build_plan_from_custom_script(cfg, client, system_prompt, niche_cfg)
    elif cfg.is_short:
        plan = _build_short_auto_plan(cfg, client, system_prompt, niche_cfg)
    else:
        plan = _build_long_auto_plan(cfg, client, system_prompt, niche_cfg)

    # Post-validate & normalize everything
    if cfg.niche == "shorts_stoic_series":
        enforce_stoic_cliffhanger(plan.blocks)

    prev_motion = ""
    min_beats = 3
    max_beats = 5 if cfg.is_short else 3
    for idx, block in enumerate(plan.blocks, start=1):
        block.index = idx
        block.narration = clean_text(block.narration)
        block.emotion = clean_text(block.emotion) or "focused intensity"
        block.color_palette = clean_text(block.color_palette)
        raw_beats = enforce_image_beat_count(
            block.image_prompts, block.narration, min_beats=min_beats, max_beats=max_beats
        )
        block.image_prompts = [
            normalize_visual_prompt(
                p,
                style_desc,
                cfg.aspect_phrase,
                color_palette=block.color_palette,
                emotion=block.emotion,
            )
            for p in raw_beats
        ]
        block.camera_motion = normalize_camera_motions(
            block.camera_motion, len(block.image_prompts), prev_motion=prev_motion
        )
        prev_motion = block.camera_motion[-1]

    # Ensure strictly 3 distinct high-CTR thumbnail prompts
    raw_thumbs = [clean_text(t) for t in plan.thumbnail_prompts if clean_text(t)]
    thumb_angles = [
        "dramatic high-contrast heroic close-up composition, central focal point, intense rim light, viral YouTube thumbnail art",
        "split-contrast visual tension showing dramatic conflict and consequence, bold depth of field, striking color contrast",
        "mysterious extreme close-up symbolic object in dramatic storm/candle light, glowing accents, click-worthy composition",
    ]
    while len(raw_thumbs) < 3:
        angle = thumb_angles[len(raw_thumbs) % len(thumb_angles)]
        raw_thumbs.append(f"{plan.title}, {angle}")
    plan.thumbnail_prompts = [
        normalize_visual_prompt(t, style_desc, cfg.aspect_phrase) for t in raw_thumbs[:3]
    ]

    total_words = sum(len(b.narration.split()) for b in plan.blocks)
    total_images = sum(len(b.image_prompts) for b in plan.blocks)
    log.info(
        "Step A complete: '%s' | %d blocks | ~%d words (~%.1f min est.) | %d scene images | %d thumbnails",
        plan.title, len(plan.blocks), total_words, total_words / 148.0, total_images, len(plan.thumbnail_prompts),
    )
    return plan


def _build_short_auto_plan(
    cfg: Config,
    client: GeminiClient,
    system_prompt: str,
    niche_cfg: Dict[str, Any],
) -> VideoPlan:
    stoic_line = (
        "Because this is shorts_stoic_series, the FINAL block MUST end on a suspenseful cliffhanger "
        "saying 'Follow for Part 2.' or 'Continued in the next part.'\n"
        if cfg.niche == "shorts_stoic_series"
        else ""
    )
    user_prompt = f"""Direct a high-retention vertical YouTube Short (9:16, target 48-58 seconds total) on the topic:
"{cfg.topic}"

Structure requirements:
- Produce 6 to 8 narration blocks.
- Each block MUST be 16 to 24 spoken words (~6-10 seconds at natural pace). Total script ~120-150 words.
- Open with an explosive scroll-stopping hook in Block 1 (first 2 seconds matter!).
- EVERY block MUST specify:
  * "narration": punchy spoken English text.
  * "emotion": exact emotional beat (e.g., "controlled rage", "shocked realization", "cold determination").
  * "color_palette": exact lighting & colors matching the niche and emotion (e.g., "obsidian dark shadows, warm golden rim light, crimson embers").
  * "camera_motion": array matching image_prompts length using strictly alternating values from ["zoom_in", "zoom_out", "pan_left", "pan_right"].
  * "image_prompts": 3 to 5 DISTINCT sequential cinematic descriptions (cutting every 2.5-3.5 seconds). EACH prompt MUST specify: (1) exact subject & concrete action happening, (2) facial expression/body language, (3) rich detailed environment/background, (4) lighting, shadows & color palette, (5) camera composition (close-up, wide establishing shot, over-the-shoulder, etc.). NEVER repeat generic busts or statues!
- Also provide 3 DISTINCT high-CTR vertical thumbnail prompts.
{stoic_line}
Return EXACTLY this JSON schema:
{{
  "title": "Catchy high-CTR title under 70 chars",
  "description": "Engaging 2-3 sentence English description with 4-6 relevant hashtags including #Shorts",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "shorts"],
  "thumbnail_prompts": ["vivid thumbnail scene 1", "vivid thumbnail scene 2", "vivid thumbnail scene 3"],
  "blocks": [
    {{
      "chapter": "Hook",
      "narration": "Exact punchy spoken English narration for this block...",
      "emotion": "cold determination",
      "color_palette": "obsidian dark shadows, warm golden rim light, drifting crimson embers",
      "camera_motion": ["zoom_in", "pan_right", "zoom_out"],
      "image_prompts": [
        "Wide establishing shot of [specific subject performing specific action], [body language & expression], inside [detailed environment], lit by [specific lighting & colors]",
        "Extreme close-up of [different subject/object/moment showing emotional reaction], [texture & posture], [background depth], [lighting & shadows]",
        "Over-the-shoulder dramatic shot of [next concrete story event], [tension & movement], [rich setting details], [color palette & atmosphere]"
      ]
    }}
  ]
}}"""

    data = client.generate_json(system_prompt, user_prompt, temperature=0.82)
    blocks_raw = data.get("blocks") or []
    if not blocks_raw:
        raise ValueError("Gemini returned zero narration blocks for Short.")

    blocks = [
        NarrationBlock(
            index=i + 1,
            narration=clean_text(b.get("narration", "")),
            image_prompts=list(b.get("image_prompts") or []),
            chapter=clean_text(b.get("chapter", "")),
            emotion=clean_text(b.get("emotion", "")),
            color_palette=clean_text(b.get("color_palette", "")),
            camera_motion=list(b.get("camera_motion") or []),
        )
        for i, b in enumerate(blocks_raw)
        if clean_text(b.get("narration", ""))
    ]
    return VideoPlan(
        title=clean_text(data.get("title") or cfg.topic[:65]),
        description=clean_text(data.get("description") or f"Deep dive into {cfg.topic}. #Shorts"),
        tags=[clean_text(t) for t in (data.get("tags") or []) if clean_text(t)],
        thumbnail_prompts=list(data.get("thumbnail_prompts") or []),
        blocks=blocks,
    )


def compute_long_video_targets(target_minutes: Optional[float]) -> Dict[str, Any]:
    """Scale chapters, blocks, word count (~150 WPM), and image beats to match TARGET_MINUTES."""
    minutes = float(target_minutes) if (target_minutes and target_minutes > 0) else 8.0
    minutes = max(1.0, min(minutes, 25.0))
    target_words = int(round(minutes * 150))  # ~145-155 WPM midpoint
    # ~2.5 narration blocks per minute x 3 beats/block => ~63 imgs @ 8m, ~72 imgs @ 10m, ~90 imgs @ 12m
    est_blocks = max(6, int(round(minutes * 2.5)))
    beats_per_block = 3
    num_chapters = max(3, min(12, int(round(est_blocks / 3.0))))
    blocks_per_chapter = max(2, int(round(est_blocks / float(num_chapters))))
    total_blocks = num_chapters * blocks_per_chapter
    words_per_block = max(28, int(round(target_words / total_blocks)))
    min_wpb = max(24, words_per_block - 6)
    max_wpb = words_per_block + 6
    disp_mins = int(round(minutes)) if abs(minutes - round(minutes)) < 1e-6 else round(minutes, 1)
    return {
        "minutes": disp_mins,
        "target_words": target_words,
        "num_chapters": num_chapters,
        "blocks_per_chapter": blocks_per_chapter,
        "total_blocks": total_blocks,
        "words_per_block": words_per_block,
        "min_wpb": min_wpb,
        "max_wpb": max_wpb,
        "beats_per_block": beats_per_block,
        "est_images": total_blocks * beats_per_block,
    }


def _build_long_auto_plan(
    cfg: Config,
    client: GeminiClient,
    system_prompt: str,
    niche_cfg: Dict[str, Any],
) -> VideoPlan:
    targets = compute_long_video_targets(cfg.target_minutes)
    log.info(
        "  Long-form duration target: %s min | ~%d words (~150 WPM) | %d chapters x %d blocks = %d blocks | ~%d images",
        targets["minutes"], targets["target_words"],
        targets["num_chapters"], targets["blocks_per_chapter"],
        targets["total_blocks"], targets["est_images"],
    )

    # Step A1: Outline & Metadata scaled to target duration
    outline_prompt = f"""Plan a high-retention long-form widescreen YouTube video (16:9, target EXACTLY {targets["minutes"]} minutes total, ~{targets["target_words"]} spoken words at ~150 WPM) on:
"{cfg.topic}"

Plan requirements:
- Design EXACTLY {targets["num_chapters"]} logical, tightly paced chapters progressing from a riveting Hook through escalating insights, stories, or frameworks to a memorable Conclusion.
- Each chapter will later be expanded into {targets["blocks_per_chapter"]} narration blocks (~{targets["min_wpb"]}-{targets["max_wpb"]} words each), totaling ~{targets["total_blocks"]} blocks (~{targets["target_words"]} words, ~{targets["minutes"]} minutes).
- Provide 3 DISTINCT high-CTR 16:9 YouTube thumbnail prompts (completely different concepts/angles).

Return EXACTLY this JSON schema:
{{
  "title": "High-CTR curiosity-driven YouTube title under 75 chars",
  "description": "Compelling 3-4 sentence SEO-friendly English description with relevant hashtags",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "thumbnail_prompts": ["concept 1", "concept 2", "concept 3"],
  "chapters": [
    {{
      "number": 1,
      "title": "Chapter title",
      "summary": "2-sentence description of the key narrative beats, facts, or stories covered here",
      "target_blocks": {targets["blocks_per_chapter"]}
    }}
  ]
}}"""

    outline = client.generate_json(system_prompt, outline_prompt, temperature=0.75)
    chapters = outline.get("chapters") or []
    if len(chapters) < 2:
        raise ValueError(f"Gemini returned too few chapters ({len(chapters)}) for long video.")

    title = clean_text(outline.get("title") or cfg.topic[:70])
    description = clean_text(outline.get("description") or f"Full breakdown of {cfg.topic}.")
    tags = [clean_text(t) for t in (outline.get("tags") or []) if clean_text(t)]
    thumb_prompts = list(outline.get("thumbnail_prompts") or [])

    # Step A2: Generate narration blocks in batches of 2 chapters for high quality & no truncation
    all_blocks: List[NarrationBlock] = []
    recap = "Video just starting. Begin with a gripping hook immediately."
    batch_size = 2

    for batch_start in range(0, len(chapters), batch_size):
        batch = chapters[batch_start : batch_start + batch_size]
        batch_desc = "\n".join(
            f"- Chapter {c.get('number', batch_start + i + 1)}: {c.get('title')} "
            f"({int(c.get('target_blocks') or targets['blocks_per_chapter'])} blocks) — {c.get('summary')}"
            for i, c in enumerate(batch)
        )
        expected_blocks = sum(int(c.get("target_blocks") or targets["blocks_per_chapter"]) for c in batch)
        expected_words = expected_blocks * targets["words_per_block"]
        is_final_batch = (batch_start + batch_size) >= len(chapters)
        ending_note = (
            "This is the FINAL batch — close cleanly with a memorable takeaway and subtle subscribe prompt."
            if is_final_batch
            else "Build strong forward momentum and open loops leading naturally into the next chapter."
        )

        batch_prompt = f"""Write narration blocks for a {targets["minutes"]}-minute YouTube video (~{targets["target_words"]} total spoken words at ~150 WPM) titled "{title}" (topic: "{cfg.topic}").

Previous narrative context:
{recap}

Write these chapters now ({expected_blocks} blocks total, ~{expected_words} words for this batch):
{batch_desc}

Strict requirements:
- Each block MUST be {targets["min_wpb"]} to {targets["max_wpb"]} spoken English words so the full video hits ~{targets["minutes"]} minutes accurately (~{targets["target_words"]} words total).
- No markdown headers, no stage directions, no "[Narrator]" labels inside "narration".
- EVERY block MUST specify:
  * "emotion": exact emotional beat (e.g., "shocked realization", "cold determination", "quiet awe").
  * "color_palette": specific lighting and color atmosphere matching niche & emotion.
  * "camera_motion": alternating values from ["zoom_in", "zoom_out", "pan_left", "pan_right"] matching image_prompts length.
  * "image_prompts": EXACTLY {targets["beats_per_block"]} DISTINCT sequential cinematic descriptions distributed evenly across the block so there are NO long static stretches. EACH prompt MUST specify: (1) exact subject & concrete action happening, (2) facial expression/body language, (3) rich detailed environment/background, (4) lighting, shadows & color palette, (5) camera composition (close-up, wide establishing shot, over-the-shoulder, etc.). NEVER repeat generic busts or statues!
- Keep smooth conversational transitions. {ending_note}

Return EXACTLY this JSON schema:
{{
  "recap_for_next_batch": "1-2 sentences summarizing the last thought for seamless continuity",
  "blocks": [
    {{
      "chapter": "Chapter title",
      "narration": "Exact spoken English text ({targets["min_wpb"]}-{targets["max_wpb"]} words)...",
      "emotion": "shocked realization",
      "color_palette": "deep navy shadows, crisp emerald glow, warm gold key light",
      "camera_motion": ["zoom_in", "pan_left", "zoom_out"],
      "image_prompts": [
        "Beat 1 vivid cinematic scene with subject, action, emotion, environment, lighting, composition...",
        "Beat 2 vivid cinematic scene...",
        "Beat 3 vivid cinematic scene..."
      ]
    }}
  ]
}}"""

        log.info(
            "  Generating script batch %d-%d of %d chapters...",
            batch_start + 1,
            min(batch_start + batch_size, len(chapters)),
            len(chapters),
        )
        batch_data = client.generate_json(system_prompt, batch_prompt, temperature=0.78)
        batch_blocks = batch_data.get("blocks") or []
        if not batch_blocks:
            raise ValueError(f"Gemini returned empty blocks for batch starting at chapter {batch_start + 1}.")

        for b in batch_blocks:
            narr = clean_text(b.get("narration", ""))
            if narr:
                all_blocks.append(
                    NarrationBlock(
                        index=len(all_blocks) + 1,
                        narration=narr,
                        image_prompts=list(b.get("image_prompts") or []),
                        chapter=clean_text(b.get("chapter", "")),
                        emotion=clean_text(b.get("emotion", "")),
                        color_palette=clean_text(b.get("color_palette", "")),
                        camera_motion=list(b.get("camera_motion") or []),
                    )
                )
        recap = clean_text(batch_data.get("recap_for_next_batch") or (all_blocks[-1].narration if all_blocks else recap))

    return VideoPlan(
        title=title,
        description=description,
        tags=tags,
        thumbnail_prompts=thumb_prompts,
        blocks=all_blocks,
    )


def _build_plan_from_custom_script(
    cfg: Config,
    client: GeminiClient,
    system_prompt: str,
    niche_cfg: Dict[str, Any],
) -> VideoPlan:
    raw_blocks = split_custom_script_into_blocks(cfg.topic, cfg.is_short)
    log.info("Custom script split into %d narration blocks (preserving exact spoken words).", len(raw_blocks))

    title = "Untitled Video"
    description = ""
    tags: List[str] = []
    thumb_prompts: List[str] = []
    all_blocks: List[NarrationBlock] = []

    chunk_size = 10
    for start in range(0, len(raw_blocks), chunk_size):
        chunk = raw_blocks[start : start + chunk_size]
        numbered = "\n".join(f"{start + i + 1}. {text}" for i, text in enumerate(chunk))
        include_meta = start == 0

        meta_schema = (
            '  "title": "Catchy high-CTR YouTube title under 75 chars",\n'
            '  "description": "2-3 sentence SEO description with hashtags",\n'
            '  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],\n'
            '  "thumbnail_prompts": ["thumb 1", "thumb 2", "thumb 3"],\n'
            if include_meta
            else ""
        )
        beats_count = "3 to 4" if not cfg.is_short else "3 to 5"

        prompt = f"""You are directing visuals for a custom voiceover script. Do NOT rewrite the narration.
For EACH numbered narration block below, generate:
- "emotion": exact emotional beat (e.g., "controlled rage", "shocked realization", "cold determination")
- "color_palette": specific lighting and color palette matching the niche & emotion
- "camera_motion": alternating values from ["zoom_in", "zoom_out", "pan_left", "pan_right"] matching image_prompts length
- "image_prompts": {beats_count} DISTINCT sequential cinematic descriptions (cutting every 2.5-3.5 seconds). EACH prompt MUST specify: (1) exact subject & concrete action happening, (2) facial expression/body language, (3) rich detailed environment/background, (4) lighting, shadows & color palette, (5) camera composition (close-up, wide establishing shot, over-the-shoulder, etc.). NEVER repeat generic busts or statues!
{"Also provide a viral YouTube title, description, tags, and 3 DISTINCT high-CTR thumbnail prompts." if include_meta else ""}

Blocks:
{numbered}

Return EXACTLY this JSON schema:
{{
{meta_schema}  "visual_blocks": [
    {{
      "number": {start + 1},
      "emotion": "cold determination",
      "color_palette": "obsidian shadows, warm golden rim light, deep amber highlights",
      "camera_motion": ["zoom_in", "pan_right", "zoom_out"],
      "image_prompts": ["Beat 1 vivid cinematic scene...", "Beat 2...", "Beat 3..."]
    }}
  ]
}}"""

        data = client.generate_json(system_prompt, prompt, temperature=0.72)
        if include_meta:
            title = clean_text(data.get("title") or "Custom Script Video")
            description = clean_text(data.get("description") or "")
            tags = [clean_text(t) for t in (data.get("tags") or []) if clean_text(t)]
            thumb_prompts = list(data.get("thumbnail_prompts") or [])

        visual_map: Dict[int, Dict[str, Any]] = {}
        for vb in data.get("visual_blocks") or []:
            try:
                num = int(vb.get("number", -1))
                visual_map[num] = vb
            except (TypeError, ValueError):
                continue

        for i, text in enumerate(chunk):
            block_num = start + i + 1
            vb = visual_map.get(block_num, {})
            all_blocks.append(
                NarrationBlock(
                    index=block_num,
                    narration=text,
                    image_prompts=list(vb.get("image_prompts") or []),
                    emotion=clean_text(vb.get("emotion", "")),
                    color_palette=clean_text(vb.get("color_palette", "")),
                    camera_motion=list(vb.get("camera_motion") or []),
                )
            )

    return VideoPlan(
        title=title,
        description=description,
        tags=tags,
        thumbnail_prompts=thumb_prompts,
        blocks=all_blocks,
    )


# ---------------------------------------------------------------------------
# Step B: Voiceover & Subtitle Timestamps (Edge-TTS + Mutagen)
# ---------------------------------------------------------------------------


def measure_audio_duration(audio_path: Path) -> float:
    try:
        info = MP3(str(audio_path)).info
        if info and info.length and info.length > 0.05:
            return float(info.length)
    except Exception:
        pass
    return probe_duration(audio_path)


async def _synthesize_block_async(
    text: str,
    voice: str,
    audio_path: Path,
) -> Tuple[List[Tuple[float, float, str]], str]:
    """Generate MP3 audio + WordBoundary timings using Edge-TTS SubMaker."""
    communicate = edge_tts.Communicate(text, voice, boundary="WordBoundary")
    submaker = edge_tts.SubMaker()
    word_timings: List[Tuple[float, float, str]] = []
    use_feed = hasattr(submaker, "feed")

    with open(audio_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_file.write(chunk["data"])
            elif ctype == "WordBoundary":
                offset_sec = float(chunk.get("offset", 0)) / 10_000_000.0
                dur_sec = max(0.05, float(chunk.get("duration", 0)) / 10_000_000.0)
                word_text = clean_text(chunk.get("text", ""))
                if word_text:
                    word_timings.append((offset_sec, offset_sec + dur_sec, word_text))
                if use_feed:
                    try:
                        submaker.feed(chunk)
                    except Exception:
                        pass
                elif hasattr(submaker, "create_sub"):
                    try:
                        submaker.create_sub((chunk["offset"], chunk["duration"]), chunk["text"])
                    except Exception:
                        pass

    raw_srt = ""
    if hasattr(submaker, "get_srt"):
        try:
            raw_srt = submaker.get_srt()
        except Exception:
            raw_srt = ""
    elif hasattr(submaker, "generate_subs"):
        try:
            raw_srt = submaker.generate_subs()
        except Exception:
            raw_srt = ""

    return word_timings, raw_srt


def fallback_word_timings(text: str, duration: float) -> List[Tuple[float, float, str]]:
    words = [w for w in text.split() if w.strip()]
    if not words:
        return []
    weights = [max(1, len(re.sub(r"[^A-Za-z0-9]", "", w))) for w in words]
    total_w = float(sum(weights))
    cursor = 0.0
    result: List[Tuple[float, float, str]] = []
    for w, wt in zip(words, weights):
        seg = max(0.05, duration * (wt / total_w))
        result.append((cursor, min(duration, cursor + seg), w))
        cursor += seg
    return result


def generate_voiceovers(cfg: Config, plan: VideoPlan, audio_dir: Path) -> None:
    log.info("Step B: Synthesizing voiceover & timing with Edge-TTS (%s)...", cfg.voice)
    audio_dir.mkdir(parents=True, exist_ok=True)
    sub_dir = audio_dir / "block_subs"
    sub_dir.mkdir(exist_ok=True)

    for block in plan.blocks:
        audio_path = audio_dir / f"block_{block.index:04d}.mp3"
        raw_srt_path = sub_dir / f"block_{block.index:04d}.srt"
        last_err: Optional[Exception] = None

        for attempt in range(1, 5):
            try:
                word_timings, raw_srt = asyncio.run(
                    _synthesize_block_async(block.narration, cfg.voice, audio_path)
                )
                if not audio_path.exists() or audio_path.stat().st_size < 500:
                    raise RuntimeError("Generated audio file is empty or too small.")
                dur = measure_audio_duration(audio_path)
                if not word_timings:
                    word_timings = fallback_word_timings(block.narration, dur)
                block.audio_path = audio_path
                block.duration = dur
                block.word_timings = word_timings
                if raw_srt:
                    raw_srt_path.write_text(raw_srt, encoding="utf-8")
                break
            except Exception as exc:
                last_err = exc
                wait_s = 2 * attempt
                log.warning(
                    "Edge-TTS block %d failed (attempt %d/4): %s. Retrying in %ds...",
                    block.index, attempt, exc, wait_s,
                )
                time.sleep(wait_s)
        else:
            raise RuntimeError(f"Edge-TTS failed permanently on block {block.index}: {last_err}")

        if block.index % 10 == 0 or block.index == len(plan.blocks):
            log.info("  Synthesized %d/%d blocks (last: %.2fs)", block.index, len(plan.blocks), block.duration)

    total_dur = sum(b.duration for b in plan.blocks)
    log.info("Step B complete: total audio duration %.1fs (%.2f min).", total_dur, total_dur / 60.0)


def group_word_timings_into_cues(
    blocks: List[NarrationBlock],
    is_short: bool,
) -> List[Dict[str, Any]]:
    """Group WordBoundary events into punchy phrase cues preserving exact per-word timings."""
    max_words = 3 if is_short else 6
    max_chars = 20 if is_short else 42
    max_gap = 0.35

    cues: List[Dict[str, Any]] = []
    global_offset = 0.0

    for block in blocks:
        seg_len = block.segment_duration if block.segment_duration > 0 else block.duration
        words = block.word_timings or fallback_word_timings(block.narration, block.duration)
        phrase: List[Tuple[float, float, str]] = []

        def flush() -> None:
            nonlocal phrase
            if not phrase:
                return
            text = clean_text(" ".join(w[2] for w in phrase))
            if text:
                start_t = global_offset + max(0.0, phrase[0][0])
                end_t = global_offset + min(seg_len, max(phrase[0][0] + 0.12, phrase[-1][1]))
                if end_t > start_t:
                    global_words = [
                        (
                            global_offset + max(0.0, ws),
                            global_offset + min(seg_len, max(ws + 0.05, we)),
                            wt,
                        )
                        for ws, we, wt in phrase
                    ]
                    cues.append({
                        "start": start_t,
                        "end": end_t,
                        "text": text,
                        "words": global_words,
                    })
            phrase = []

        for w_start, w_end, w_text in words:
            if not w_text:
                continue
            projected_len = len(" ".join([p[2] for p in phrase] + [w_text]))
            gap = (w_start - phrase[-1][1]) if phrase else 0.0
            if phrase and (len(phrase) >= max_words or projected_len > max_chars or gap > max_gap):
                flush()
            phrase.append((w_start, w_end, w_text))
            if w_text.endswith((".", "!", "?", ";", ":")):
                flush()

        flush()
        global_offset += seg_len

    # Ensure non-overlapping monotonically ordered cues
    cleaned_cues: List[Dict[str, Any]] = []
    for cue in cues:
        start_t = cue["start"]
        end_t = max(start_t + 0.12, cue["end"])
        if cleaned_cues and start_t < cleaned_cues[-1]["end"]:
            prev = cleaned_cues[-1]
            prev["end"] = max(prev["start"] + 0.08, start_t - 0.01)
        cleaned_cues.append({
            "start": start_t,
            "end": end_t,
            "text": cue["text"],
            "words": cue["words"],
        })
    return cleaned_cues


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def write_srt_and_ass(
    cues: List[Dict[str, Any]],
    srt_path: Path,
    ass_path: Path,
    cfg: Config,
) -> None:
    """Write standard .srt and viral active-word-highlight pop .ass matching native resolution."""
    srt_lines: List[str] = []
    for idx, cue in enumerate(cues, start=1):
        srt_lines.append(
            f"{idx}\n{format_srt_timestamp(cue['start'])} --> {format_srt_timestamp(cue['end'])}\n{cue['text']}\n"
        )
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Pixel-accurate ASS styling using native PlayResX x PlayResY
    # ASS colors use &HAABBGGRR& — gold-yellow (#FFD700) = &H0000D7FF&, white = &H00FFFFFF&
    highlight_color = r"&H0000D7FF&"
    base_color = r"&H00FFFFFF&"
    if cfg.is_short:
        font_size = 84
        outline = 8
        shadow = 4
        margin_v = 680  # Centered slightly below exact vertical midpoint (y~1190 on 1920h)
        margin_lr = 60
        pop_tag = r"\fscx110\fscy110\t(0,110,\fscx100\fscy100)"
    else:
        font_size = 58
        outline = 5
        shadow = 3
        margin_v = 115
        margin_lr = 120
        pop_tag = r"\fscx108\fscy108\t(0,100,\fscx100\fscy100)"

    ass_header = f"""[Script Info]
Title: Generated YouTube Subtitles (Dynamic Word Highlight)
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {cfg.width}
PlayResY: {cfg.height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,{font_size},&H00FFFFFF,&H0000D7FF,&H00000000,&H96000000,-1,0,0,0,100,100,1.5,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []
    for cue in cues:
        cue_start = cue["start"]
        cue_end = cue["end"]
        raw_words = cue.get("words") or []
        if not raw_words:
            display = _escape_ass_text(cue["text"].upper() if cfg.is_short else cue["text"])
            events.append(
                f"Dialogue: 0,{format_ass_timestamp(cue_start)},{format_ass_timestamp(cue_end)},"
                f"Default,,0,0,0,,{{{pop_tag}}}{display}"
            )
            continue

        # Emit one contiguous Dialogue event per spoken word with active gold-yellow highlight + pop
        n_words = len(raw_words)
        for active_idx, (w_start, w_end, _) in enumerate(raw_words):
            ev_start = cue_start if active_idx == 0 else max(cue_start, w_start)
            if active_idx < n_words - 1:
                next_ws = raw_words[active_idx + 1][0]
                ev_end = min(cue_end, max(ev_start + 0.04, next_ws))
            else:
                ev_end = max(ev_start + 0.04, cue_end)

            if ev_end <= ev_start:
                continue

            parts: List[str] = []
            for j, (_, _, wt) in enumerate(raw_words):
                shown = _escape_ass_text(wt.upper() if cfg.is_short else wt)
                if j == active_idx:
                    parts.append(
                        f"{{\\c{highlight_color}{pop_tag}}}{shown}{{\\c{base_color}\\fscx100\\fscy100}}"
                    )
                else:
                    parts.append(f"{{\\c{base_color}\\fscx100\\fscy100}}{shown}")

            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{format_ass_timestamp(ev_start)},{format_ass_timestamp(ev_end)},"
                f"Default,,0,0,0,,{line_text}"
            )

    ass_path.write_text(ass_header + "\n".join(events) + "\n", encoding="utf-8")
    log.info(
        "Wrote %d phrase cues (%d word-highlight ASS events) -> %s & %s",
        len(cues), len(events), srt_path.name, ass_path.name,
    )


# ---------------------------------------------------------------------------
# Step C: Dual Free AI Image Engine (Cloudflare Workers AI + Hugging Face)
# ---------------------------------------------------------------------------

_LAPLACIAN_KERNEL = ImageFilter.Kernel(
    (3, 3),
    (-1, -1, -1, -1, 8, -1, -1, -1, -1),
    scale=1,
    offset=128,
)

# Subtle dark cinematic chord frequencies (Hz) per niche for synthesized ambient BGM fallback
NICHE_BGM_CHORDS: Dict[str, Tuple[float, ...]] = {
    "shorts_stoic_series": (73.42, 110.00, 146.83, 174.61),   # D2 minor drone
    "psychology": (73.42, 110.00, 130.81, 174.61),            # Dm7 atmospheric pad
    "finance_all": (82.41, 110.00, 164.81, 220.00),           # A2/E3 sleek focus drone
    "stickman_history": (98.00, 146.83, 196.00, 246.94),      # G major warm muted pad
    "shorts_fitness_3d": (65.41, 98.00, 130.81, 164.81),      # C2/G2 deep driving pulse
}


def _verify_image_bytes(raw_bytes: bytes) -> None:
    with Image.open(BytesIO(raw_bytes)) as img:
        img.verify()


def _image_sharpness_score(raw_bytes: bytes) -> float:
    """Compute a fast Laplacian-like edge variance sharpness score using Pillow."""
    with Image.open(BytesIO(raw_bytes)) as img:
        gray = img.convert("L")
        gray.thumbnail((512, 512), Image.Resampling.BILINEAR)
        edges = gray.filter(_LAPLACIAN_KERNEL)
        variance = float(ImageStat.Stat(edges).var[0])
    return variance + (len(raw_bytes) / 500_000.0)


def _save_fitted_image(raw_bytes: bytes, out_path: Path, width: int, height: int) -> None:
    with Image.open(BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        fitted = ImageOps.fit(
            rgb, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5)
        )
        fitted.save(out_path, format="JPEG", quality=92, optimize=True)


def _simplify_prompt(prompt: str, style_lock: str) -> str:
    """Shorten a prompt for retry #2 to dodge overly strict filters or prompt length issues."""
    parts = [p.strip() for p in clean_text(prompt).split(",") if p.strip()]
    head = ", ".join(parts[:3])[:300]
    style_short = ", ".join(s.strip() for s in style_lock.split(",")[:3])
    return f"{head}, {style_short}, cinematic lighting, ultra detailed, no text, no watermark"


def _call_cloudflare_flux(prompt: str, cfg: Config) -> bytes:
    url = f"https://api.cloudflare.com/client/v4/accounts/{cfg.cf_account_id}/ai/run/{CF_FLUX_MODEL}"
    headers = {
        "Authorization": f"Bearer {cfg.cf_api_token}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt[:1800], "steps": 4}
    resp = requests.post(url, headers=headers, json=payload, timeout=CF_REQUEST_TIMEOUT)
    if resp.status_code != 200:
        snippet = resp.text[:300].replace("\n", " ").strip()
        raise RuntimeError(f"Cloudflare HTTP {resp.status_code}: {snippet}")
    data = resp.json()
    if not data.get("success"):
        raise RuntimeError(f"Cloudflare API error: {data.get('errors')}")
    b64_img = (data.get("result") or {}).get("image")
    if not b64_img:
        raise RuntimeError("Cloudflare response missing result.image base64 payload")
    raw = base64.b64decode(b64_img)
    if len(raw) <= 4096:
        raise ValueError(f"Cloudflare returned tiny image payload ({len(raw)} bytes)")
    _verify_image_bytes(raw)
    return raw


def _call_huggingface_flux(prompt: str, cfg: Config) -> bytes:
    hf_w, hf_h = (1024, 576) if cfg.video_format == "long" else (576, 1024)
    headers = {
        "Authorization": f"Bearer {cfg.hf_token}",
        "Content-Type": "application/json",
        "Accept": "image/png, image/jpeg, */*",
    }
    payload_params = {
        "inputs": prompt[:1800],
        "parameters": {"width": hf_w, "height": hf_h, "num_inference_steps": 4},
    }
    payload_minimal = {"inputs": prompt[:1800]}

    last_err = "unknown Hugging Face error"
    for url in (HF_ROUTER_URL, HF_LEGACY_URL):
        for payload in (payload_params, payload_minimal):
            resp = requests.post(url, headers=headers, json=payload, timeout=IMAGE_REQUEST_TIMEOUT)
            ctype = resp.headers.get("Content-Type", "").lower()
            if resp.status_code == 200 and ctype.startswith("image/") and len(resp.content) > 4096:
                _verify_image_bytes(resp.content)
                return resp.content
            snippet = resp.text[:300].replace("\n", " ").strip()
            last_err = f"HuggingFace HTTP {resp.status_code} (ctype='{ctype}'): {snippet}"
            if resp.status_code in (400, 422) and payload is payload_params:
                continue
            if resp.status_code in (404, 410):
                break
            raise RuntimeError(last_err)
    raise RuntimeError(last_err)


def _fetch_from_provider(
    provider: str,
    prompt: str,
    cfg: Config,
    label: str,
) -> bytes:
    style_lock = STYLE_LOCK[cfg.niche]["style"]
    caller = _call_cloudflare_flux if provider == "cloudflare" else _call_huggingface_flux
    last_err = "unknown error"

    for attempt in range(1, IMAGE_MAX_RETRIES + 1):
        use_prompt = prompt if attempt == 1 else _simplify_prompt(prompt, style_lock)
        try:
            return caller(use_prompt, cfg)
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            log.warning(
                "  [%s] %s attempt %d/%d FAILED -> %s",
                label, provider, attempt, IMAGE_MAX_RETRIES, last_err,
            )
            if attempt < IMAGE_MAX_RETRIES:
                time.sleep(IMAGE_RETRY_PAUSE_SEC)
    raise RuntimeError(f"{provider} failed after {IMAGE_MAX_RETRIES} attempts: {last_err}")


def _fetch_single_image(
    prompt: str,
    out_path: Path,
    cfg: Config,
    label: str,
) -> Tuple[Path, str]:
    """Fetch a crisp watermark-free image using Cloudflare + Hugging Face dual engine."""
    if cfg.image_mode == "best_of_both" and cfg.has_cloudflare and cfg.has_huggingface:
        results: Dict[str, bytes] = {}
        errors: Dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=2) as inner:
            futures = {
                inner.submit(_fetch_from_provider, "cloudflare", prompt, cfg, label): "cloudflare",
                inner.submit(_fetch_from_provider, "huggingface", prompt, cfg, label): "huggingface",
            }
            for fut in as_completed(futures):
                pname = futures[fut]
                try:
                    results[pname] = fut.result()
                except Exception as exc:
                    errors[pname] = str(exc)

        if not results:
            raise RuntimeError(
                f"Image [{label}] FAILED on BOTH providers (best_of_both): {errors}"
            )

        if len(results) == 2:
            scored = {p: _image_sharpness_score(b) for p, b in results.items()}
            winner = max(scored, key=scored.get)
            _save_fitted_image(results[winner], out_path, cfg.width, cfg.height)
            log.info(
                "  [%s] best_of_both winner=%s (cf=%.1f, hf=%.1f)",
                label, winner, scored["cloudflare"], scored["huggingface"],
            )
            return out_path, winner

        winner = next(iter(results))
        _save_fitted_image(results[winner], out_path, cfg.width, cfg.height)
        log.info("  [%s] best_of_both used %s (other failed: %s)", label, winner, errors)
        return out_path, winner

    # fast_fallback mode (or single configured provider)
    providers: List[str] = []
    if cfg.has_cloudflare:
        providers.append("cloudflare")
    if cfg.has_huggingface:
        providers.append("huggingface")

    errors_list: List[str] = []
    for pname in providers:
        try:
            raw = _fetch_from_provider(pname, prompt, cfg, label)
            _save_fitted_image(raw, out_path, cfg.width, cfg.height)
            log.info("  [%s] OK via %s (%d bytes)", label, pname, len(raw))
            return out_path, pname
        except Exception as exc:
            errors_list.append(str(exc))
            if pname != providers[-1]:
                log.warning("  [%s] Switching immediately to fallback provider...", label)

    raise RuntimeError(
        f"Image [{label}] FAILED across all providers ({' | '.join(errors_list)}). "
        "Refusing to insert blank gradient frame."
    )


def generate_all_images(
    cfg: Config,
    plan: VideoPlan,
    images_dir: Path,
    thumbs_dir: Path,
) -> List[Path]:
    images_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, str, Path]] = []
    thumb_paths: List[Path] = []
    for i, t_prompt in enumerate(plan.thumbnail_prompts, start=1):
        tp = thumbs_dir / f"thumbnail_{i}.jpg"
        thumb_paths.append(tp)
        tasks.append((f"thumb_{i}", t_prompt, tp))

    for block in plan.blocks:
        block.image_paths = []
        for j, img_prompt in enumerate(block.image_prompts, start=1):
            ip = images_dir / f"b{block.index:04d}_i{j:02d}.jpg"
            block.image_paths.append(ip)
            tasks.append((f"b{block.index:04d}_i{j:02d}", img_prompt, ip))

    active_providers = []
    if cfg.has_cloudflare:
        active_providers.append(f"Cloudflare({CF_FLUX_MODEL})")
    if cfg.has_huggingface:
        active_providers.append(f"HuggingFace({HF_FLUX_MODEL})")

    log.info(
        "Step C: Generating %d images (%d scene beats + %d thumbnails) at %dx%d | "
        "mode=%s | providers=%s | workers=%d | cf_timeout=%ds | hf_timeout=%ds | retries=%d",
        len(tasks), len(tasks) - len(thumb_paths), len(thumb_paths),
        cfg.width, cfg.height, cfg.image_mode, " -> ".join(active_providers),
        IMAGE_MAX_WORKERS, CF_REQUEST_TIMEOUT, IMAGE_REQUEST_TIMEOUT, IMAGE_MAX_RETRIES,
    )

    stats: Dict[str, int] = {"cloudflare": 0, "huggingface": 0}
    stats_lock = threading.Lock()
    failures: List[str] = []
    done_count = 0

    with ThreadPoolExecutor(max_workers=IMAGE_MAX_WORKERS) as pool:
        future_map = {
            pool.submit(_fetch_single_image, prompt, out_path, cfg, label): label
            for label, prompt, out_path in tasks
        }
        for future in as_completed(future_map):
            label = future_map[future]
            done_count += 1
            try:
                _, provider_used = future.result()
                with stats_lock:
                    stats[provider_used] = stats.get(provider_used, 0) + 1
            except Exception as exc:
                err_msg = f"{label}: {exc}"
                failures.append(err_msg)
                log.error("  Image FAILED permanently: %s", err_msg)

            if done_count % 5 == 0 or done_count == len(tasks):
                log.info(
                    "  Images progress: %d/%d (cf=%d, hf=%d, failed=%d)",
                    done_count, len(tasks),
                    stats.get("cloudflare", 0), stats.get("huggingface", 0), len(failures),
                )

    if failures:
        raise RuntimeError(
            f"{len(failures)}/{len(tasks)} images failed across all AI providers "
            f"(first error: {failures[0]}). No blank fallback frames were used."
        )

    log.info(
        "Step C complete: %d/%d crisp watermark-free images (cf=%d, hf=%d).",
        len(tasks), len(tasks), stats.get("cloudflare", 0), stats.get("huggingface", 0),
    )
    return thumb_paths


# ---------------------------------------------------------------------------
# Step D: FFmpeg Ken Burns Assembly & Subtitle Burning
# ---------------------------------------------------------------------------


def _build_ken_burns_expr(
    effect: str,
    frames: int,
    width: int,
    height: int,
    is_hook: bool = False,
) -> str:
    denom = max(frames, 1)
    # Oversample before zoompan to prevent integer stair-step jitter
    up_w = int(width * 1.40)
    up_h = int(height * 1.40)
    up_w += up_w % 2
    up_h += up_h % 2

    # Punchier hook zoom (1.0 -> 1.22) and stronger dynamic motion (1.0 -> 1.16)
    zoom_delta = 0.22 if is_hook else 0.16
    pan_zoom = 1.22 if is_hook else 1.16
    ease_out = f"(1-(1-on/{denom})*(1-on/{denom}))"

    if effect == "zoom_in":
        # Snap zoom-in using quadratic ease-out (fast initial punch, smooth settle)
        z = f"1+{zoom_delta:.2f}*{ease_out}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif effect == "zoom_out":
        # Smooth pull-back zoom-out
        z = f"{1.0 + zoom_delta:.2f}-{zoom_delta:.2f}*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif effect == "pan_right":
        # Fast horizontal pan left -> right across oversampled frame
        z = f"{pan_zoom:.2f}"
        x = f"(iw-iw/zoom)*{ease_out}"
        y = "ih/2-(ih/zoom/2)"
    else:  # pan_left
        # Fast horizontal pan right -> left across oversampled frame
        z = f"{pan_zoom:.2f}"
        x = f"(iw-iw/zoom)*(1-{ease_out})"
        y = "ih/2-(ih/zoom/2)"

    return (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={width}x{height}:fps={FPS},"
        f"setsar=1,format=yuv420p"
    )


def _distribute_frames(total_frames: int, n_images: int, is_hook_block: bool = False) -> List[int]:
    """Allocate frames evenly, except accelerate the first ~3s hook to ~1.5-2.0s per cut."""
    if n_images <= 0:
        return []
    if n_images == 1:
        return [total_frames]

    if is_hook_block and total_frames >= int(4.8 * FPS):
        min_clip = int(0.5 * FPS)
        allocs: List[int] = []
        remaining = total_frames

        # First image: fast ~1.6s hook punch
        hook_1 = min(int(1.6 * FPS), max(min_clip, remaining // max(n_images, 2)))
        allocs.append(hook_1)
        remaining -= hook_1

        if n_images >= 4:
            # Second image: fast ~1.8s follow-up cut so the entire 3.4s hook moves rapidly
            hook_2 = min(int(1.8 * FPS), max(min_clip, remaining // (n_images - 1)))
            allocs.append(hook_2)
            remaining -= hook_2
        elif n_images == 3:
            hook_2 = min(int(1.9 * FPS), max(min_clip, int(remaining * 0.42)))
            allocs.append(hook_2)
            remaining -= hook_2

        rest_n = n_images - len(allocs)
        base, rem = divmod(remaining, rest_n)
        allocs.extend(base + (1 if i < rem else 0) for i in range(rest_n))
        return allocs

    base, rem = divmod(total_frames, n_images)
    return [base + (1 if i < rem else 0) for i in range(n_images)]


def prepare_sfx_assets(work_dir: Path) -> Tuple[Path, Path]:
    """Synthesize clean procedural bass boom & cinematic whoosh WAV assets via FFmpeg."""
    boom_path = work_dir / "sfx_boom.wav"
    whoosh_path = work_dir / "sfx_whoosh.wav"

    # Deep pitch-dropping sub bass boom (64 Hz -> 38 Hz exponential drop)
    try:
        run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi",
                "-i", "aevalsrc=0.92*exp(-4.2*t)*sin(2*PI*(38*t+26*(1-exp(-9*t))/9)):s=44100:d=0.9",
                "-af", "lowpass=f=185,aformat=channel_layouts=stereo,afade=t=in:st=0:d=0.008,afade=t=out:st=0.58:d=0.32",
                "-ar", "44100",
                "-ac", "2",
                str(boom_path),
            ],
            label="ffmpeg synthesize sfx boom",
        )
    except Exception as exc:
        log.warning("aevalsrc boom failed (%s); using layered sine boom fallback...", exc)
        run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=frequency=50:sample_rate=44100:duration=0.9",
                "-f", "lavfi", "-i", "sine=frequency=96:sample_rate=44100:duration=0.28",
                "-filter_complex",
                "[0:a]afade=t=in:st=0:d=0.01,afade=t=out:st=0.1:d=0.8[sub];"
                "[1:a]volume=0.55,afade=t=out:st=0.02:d=0.26[punch];"
                "[sub][punch]amix=inputs=2:duration=first:normalize=0,lowpass=f=190,aformat=channel_layouts=stereo[out]",
                "-map", "[out]",
                "-ar", "44100",
                "-ac", "2",
                str(boom_path),
            ],
            label="ffmpeg synthesize sfx boom fallback",
        )

    # Crisp airy transition whoosh shaped from pink noise
    run_cmd(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.72:sample_rate=44100:duration=0.45",
            "-af",
            "bandpass=f=900:width_type=h:w=1400,aformat=channel_layouts=stereo,"
            "afade=t=in:st=0:d=0.16:curve=esin,afade=t=out:st=0.16:d=0.29:curve=esin,volume=0.88",
            "-ar", "44100",
            "-ac", "2",
            str(whoosh_path),
        ],
        label="ffmpeg synthesize sfx whoosh",
    )
    log.info("  Synthesized procedural SFX assets (sfx_boom.wav, sfx_whoosh.wav)")
    return boom_path, whoosh_path


def build_sfx_track(
    work_dir: Path,
    total_duration: float,
    boom_times: List[float],
    whoosh_times: List[float],
    is_short: bool,
) -> Path:
    """Place bass hits & whooshes at exact transition timestamps into a single balanced SFX track."""
    boom_path, whoosh_path = prepare_sfx_assets(work_dir)
    sfx_out = work_dir / "sfx_track.wav"

    # Cap & de-clutter events so SFX punch without ever crowding the voiceover
    max_booms = 10 if is_short else 18
    max_whooshes = 14 if is_short else 24

    clean_booms: List[float] = []
    for t in sorted(boom_times):
        if 0.0 <= t < max(0.0, total_duration - 0.35):
            if not clean_booms or (t - clean_booms[-1]) >= 3.5:
                clean_booms.append(t)
        if len(clean_booms) >= max_booms:
            break

    clean_whooshes: List[float] = []
    for t in sorted(whoosh_times):
        if 0.4 <= t < max(0.4, total_duration - 0.3):
            if any(abs(t - b) < 0.8 for b in clean_booms):
                continue
            if not clean_whooshes or (t - clean_whooshes[-1]) >= 2.2:
                clean_whooshes.append(t)
        if len(clean_whooshes) >= max_whooshes:
            break

    events: List[Tuple[str, float, Path]] = []
    for t in clean_booms:
        events.append(("boom", t, boom_path))
    for t in clean_whooshes:
        events.append(("whoosh", t, whoosh_path))

    cmd: List[str] = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={total_duration:.4f}",
    ]
    filter_parts: List[str] = []
    mix_labels: List[str] = ["[0:a]"]

    for idx, (kind, ts, asset_path) in enumerate(events, start=1):
        cmd.extend(["-i", str(asset_path)])
        delay_ms = max(0, int(round(ts * 1000)))
        gain = 1.0 if kind == "boom" else 0.72
        if delay_ms > 0:
            filter_parts.append(
                f"[{idx}:a]volume={gain:.2f},adelay={delay_ms}|{delay_ms}[s{idx}]"
            )
        else:
            filter_parts.append(f"[{idx}:a]volume={gain:.2f}[s{idx}]")
        mix_labels.append(f"[s{idx}]")

    if events:
        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:"
            f"dropout_transition=0:normalize=0,volume={SFX_VOLUME:.2f},alimiter=limit=0.95[sfxout]"
        )
    else:
        filter_parts.append("[0:a]anull[sfxout]")

    cmd.extend([
        "-filter_complex", ";".join(filter_parts),
        "-map", "[sfxout]",
        "-t", f"{total_duration:.4f}",
        "-ar", "44100",
        "-ac", "2",
        str(sfx_out),
    ])
    run_cmd(cmd, label="ffmpeg build sfx track")
    log.info(
        "  Built SFX track: %d bass boom(s), %d whoosh(es) at vol=%.2f",
        len(clean_booms), len(clean_whooshes), SFX_VOLUME,
    )
    return sfx_out


def prepare_ambient_bgm(cfg: Config, work_dir: Path) -> Path:
    """Use repo/configured bgm.mp3 if present, otherwise synthesize a subtle dark cinematic ambient drone."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        cfg.bgm_path,
        script_dir / "bgm.mp3",
        script_dir / "assets" / "bgm.mp3",
    ]
    for cand in candidates:
        if cand and cand.is_file() and cand.stat().st_size > 1024:
            log.info("  Using background music asset: %s", cand.name)
            return cand

    bgm_out = work_dir / "bgm_ambient.wav"
    freqs = NICHE_BGM_CHORDS.get(cfg.niche, NICHE_BGM_CHORDS["shorts_stoic_series"])
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for f in freqs:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={f}:sample_rate=44100:duration=30"])

    # Soft harmonic ambient bed with slow breathing tremolo & warm stereo echo
    mix_inputs = "".join(f"[{i}:a]" for i in range(len(freqs)))
    fc = (
        f"{mix_inputs}amix=inputs={len(freqs)}:duration=shortest:normalize=0,"
        "lowpass=f=680,highpass=f=45,"
        "tremolo=f=0.16:d=0.35,"
        "aformat=channel_layouts=stereo,"
        "aecho=0.8:0.88:70|110:0.25|0.18,"
        "volume=0.55[bgm]"
    )
    cmd.extend([
        "-filter_complex", fc,
        "-map", "[bgm]",
        "-ar", "44100",
        "-ac", "2",
        str(bgm_out),
    ])
    run_cmd(cmd, label="ffmpeg synthesize ambient bgm")
    log.info("  Synthesized dark cinematic ambient BGM drone (%s, 30s seamless loop)", cfg.niche)
    return bgm_out


def assemble_video(
    cfg: Config,
    plan: VideoPlan,
    segments_dir: Path,
    final_video_path: Path,
    srt_path: Path,
    ass_path: Path,
) -> float:
    log.info(
        "Step D: Assembling dynamic Ken Burns segments + film grain/vignette (%dx%d @ %dfps)...",
        cfg.width, cfg.height, FPS,
    )
    segments_dir.mkdir(parents=True, exist_ok=True)
    global_img_idx = 0
    timeline_cursor = 0.0
    boom_times: List[float] = [0.0]  # Deep bass hit right on the 0.0s hook
    whoosh_times: List[float] = []
    prev_chapter = ""

    for block in plan.blocks:
        if not block.audio_path or not block.image_paths:
            raise RuntimeError(f"Block {block.index} missing audio or images.")

        is_hook_block = block.index == 1
        total_frames = max(len(block.image_paths) * 15, int(round(block.duration * FPS)))
        frame_allocs = _distribute_frames(total_frames, len(block.image_paths), is_hook_block=is_hook_block)
        seg_duration = total_frames / float(FPS)

        # Schedule subtle booms on major scene/chapter transitions and whooshes on dramatic cuts
        if block.index > 1:
            chapter_changed = bool(block.chapter and block.chapter != prev_chapter)
            is_major_beat = (
                chapter_changed
                or (cfg.is_short and block.index % 2 == 1)
                or (not cfg.is_short and block.index % 4 == 1)
            )
            if is_major_beat:
                boom_times.append(timeline_cursor)
            else:
                whoosh_times.append(timeline_cursor)
        prev_chapter = block.chapter

        cmd: List[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        filter_parts: List[str] = []
        concat_inputs: List[str] = []
        clip_cursor = timeline_cursor

        for idx, (img_path, n_frames) in enumerate(zip(block.image_paths, frame_allocs)):
            cmd.extend(["-i", str(img_path)])
            if idx < len(block.camera_motion) and block.camera_motion[idx] in KEN_BURNS_EFFECTS:
                effect = block.camera_motion[idx]
            else:
                effect = KEN_BURNS_EFFECTS[global_img_idx % len(KEN_BURNS_EFFECTS)]
            is_hook_clip = clip_cursor < HOOK_FAST_WINDOW_SEC
            kb = _build_ken_burns_expr(effect, n_frames, cfg.width, cfg.height, is_hook=is_hook_clip)
            filter_parts.append(f"[{idx}:v]{kb}[v{idx}]")
            concat_inputs.append(f"[v{idx}]")

            if idx > 0 and (global_img_idx % 2 == 1 or is_hook_clip):
                # Slight anticipation before the visual cut
                whoosh_times.append(max(0.4, clip_cursor - 0.12))

            clip_cursor += n_frames / float(FPS)
            global_img_idx += 1

        audio_input_idx = len(block.image_paths)
        cmd.extend(["-i", str(block.audio_path)])

        # Subtle film grain, cinematic vignette & contrast enhancement on every frame
        grade = "eq=contrast=1.06:saturation=1.08:brightness=-0.01,vignette=PI/4.8,noise=alls=7:allf=t+u"
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(block.image_paths)}:v=1:a=0,{grade}[vout]")
        filter_parts.append(f"[{audio_input_idx}:a]aresample=44100,aformat=channel_layouts=stereo,apad[aout]")

        seg_path = segments_dir / f"seg_{block.index:04d}.mp4"
        cmd.extend([
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]",
            "-map", "[aout]",
            "-t", f"{seg_duration:.4f}",
            "-r", str(FPS),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ar", "44100",
            "-ac", "2",
            str(seg_path),
        ])
        run_cmd(cmd, label=f"ffmpeg segment block {block.index}")

        block.segment_path = seg_path
        block.segment_duration = probe_duration(seg_path)
        timeline_cursor += block.segment_duration

        if block.index % 10 == 0 or block.index == len(plan.blocks):
            log.info("  Rendered %d/%d video segments", block.index, len(plan.blocks))

    # Concatenate all segments cleanly with zero re-encode
    concat_list_path = segments_dir / "concat_list.txt"
    lines = []
    for block in plan.blocks:
        safe_p = str(block.segment_path.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{safe_p}'")
    concat_list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    merged_path = segments_dir / "merged.mp4"
    run_cmd(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list_path),
            "-c", "copy",
            "-movflags", "+faststart",
            str(merged_path),
        ],
        label="ffmpeg concat segments",
    )

    merged_dur = probe_duration(merged_path)
    bgm_path = prepare_ambient_bgm(cfg, segments_dir.parent)
    sfx_path = build_sfx_track(segments_dir.parent, merged_dur, boom_times, whoosh_times, cfg.is_short)
    fade_out_start = max(0.0, merged_dur - BGM_FADE_OUT_SEC)
    # 3-layer mix: untouched Edge-TTS voiceover (100%) + ambient BGM (14%) + procedural SFX (22%)
    audio_mix_filter = (
        f"[1:a]aresample=44100,aformat=channel_layouts=stereo,"
        f"atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS,"
        f"volume={BGM_VOLUME:.2f},"
        f"afade=t=in:st=0:d={BGM_FADE_IN_SEC:.1f},"
        f"afade=t=out:st={fade_out_start:.3f}:d={BGM_FADE_OUT_SEC:.1f}[bgm];"
        f"[2:a]aresample=44100,aformat=channel_layouts=stereo,"
        f"atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS[sfx];"
        "[0:a][bgm][sfx]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95[aout]"
    )

    # Always write global synced SRT & active-word-highlight ASS using exact segment durations
    cues = group_word_timings_into_cues(plan.blocks, cfg.is_short)
    write_srt_and_ass(cues, srt_path, ass_path, cfg)

    if cfg.subtitles and cues:
        log.info(
            "Burning word-highlight pop ASS subtitles + mixing BGM (vol=%.2f) & SFX (vol=%.2f)...",
            BGM_VOLUME, SFX_VOLUME,
        )
        sub_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(merged_path),
            "-stream_loop", "-1", "-i", str(bgm_path),
            "-i", str(sfx_path),
            "-filter_complex", f"[0:v]ass={ass_path.name}[vout];{audio_mix_filter}",
            "-map", "[vout]",
            "-map", "[aout]",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22" if cfg.is_short else "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "160k",
            "-ar", "44100",
            "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            str(final_video_path),
        ]
        try:
            run_cmd(sub_cmd, cwd=ass_path.parent, label="ffmpeg burn ass subtitles + bgm + sfx")
        except Exception as exc:
            log.warning("ASS subtitle burn failed (%s); falling back to FFmpeg SRT filter + BGM + SFX...", exc)
            font_size = 12 if cfg.is_short else 15
            margin_v = 80 if cfg.is_short else 26
            primary = "&H0000D7FF" if cfg.is_short else "&H00FFFFFF"
            force_style = (
                f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,"
                f"PrimaryColour={primary},OutlineColour=&H00000000,"
                f"BackColour=&H96000000,BorderStyle=1,Outline=2,Shadow=1,"
                f"Alignment=2,MarginV={margin_v}"
            )
            srt_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(merged_path),
                "-stream_loop", "-1", "-i", str(bgm_path),
                "-i", str(sfx_path),
                "-filter_complex",
                f"[0:v]subtitles={srt_path.name}:force_style='{force_style}'[vout];{audio_mix_filter}",
                "-map", "[vout]",
                "-map", "[aout]",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "22" if cfg.is_short else "23",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "160k",
                "-ar", "44100",
                "-ac", "2",
                "-shortest",
                "-movflags", "+faststart",
                str(final_video_path),
            ]
            run_cmd(srt_cmd, cwd=srt_path.parent, label="ffmpeg burn srt subtitles + bgm + sfx")
    else:
        log.info(
            "Mixing ambient BGM (vol=%.2f) + procedural SFX (vol=%.2f) with stream-copied video...",
            BGM_VOLUME, SFX_VOLUME,
        )
        mix_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(merged_path),
            "-stream_loop", "-1", "-i", str(bgm_path),
            "-i", str(sfx_path),
            "-filter_complex", audio_mix_filter,
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "160k",
            "-ar", "44100",
            "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            str(final_video_path),
        ]
        run_cmd(mix_cmd, label="ffmpeg mix ambient bgm + sfx")

    final_duration = probe_duration(final_video_path)
    size_mb = final_video_path.stat().st_size / (1024 * 1024)
    log.info("Step D complete: %s | %.1fs (%.2f min) | %.2f MB", final_video_path.name, final_duration, final_duration / 60.0, size_mb)
    return final_duration


# ---------------------------------------------------------------------------
# Step E: Telegram Bot API Delivery
# ---------------------------------------------------------------------------


def _github_run_url() -> Optional[str]:
    server = os.getenv("GITHUB_SERVER_URL")
    repo = os.getenv("GITHUB_REPOSITORY")
    run_id = os.getenv("GITHUB_RUN_ID")
    if server and repo and run_id:
        return f"{server}/{repo}/actions/runs/{run_id}"
    return None


def _tg_post(
    bot_token: str,
    method: str,
    data: Dict[str, Any],
    files: Optional[Dict[str, Any]] = None,
    timeout: Tuple[int, int] = TELEGRAM_TIMEOUT,
) -> Dict[str, Any]:
    url = f"https://api.telegram.org/bot{bot_token}/{method}"
    total_attempts = 1 + TELEGRAM_MAX_RETRIES
    last_err: Optional[Exception] = None

    for attempt in range(1, total_attempts + 1):
        try:
            # Rewind any file objects before retry
            if files:
                for val in files.values():
                    if isinstance(val, tuple) and hasattr(val[1], "seek"):
                        val[1].seek(0)
                    elif hasattr(val, "seek"):
                        val.seek(0)

            log.info(
                "  Telegram %s attempt %d/%d (timeout=%s)...",
                method, attempt, total_attempts, timeout,
            )
            resp = requests.post(url, data=data, files=files, timeout=timeout)
            body_preview = resp.text[:400].replace("\n", " ").strip()
            ctype = resp.headers.get("Content-Type", "").lower()
            payload = resp.json() if ctype.startswith("application/json") else {}

            if resp.status_code == 200 and payload.get("ok"):
                log.info(
                    "  Telegram %s OK (HTTP %d): %s",
                    method, resp.status_code, body_preview,
                )
                return payload

            raise RuntimeError(f"HTTP {resp.status_code}: {body_preview}")
        except Exception as exc:
            last_err = exc
            log.warning(
                "  Telegram %s attempt %d/%d FAILED -> %s: %s",
                method, attempt, total_attempts, type(exc).__name__, exc,
            )
            if attempt < total_attempts:
                time.sleep(TELEGRAM_RETRY_PAUSE_SEC)

    raise RuntimeError(f"Telegram {method} failed after {total_attempts} attempts: {last_err}")


def _split_video_for_telegram(video_path: Path, total_duration: float, parts_dir: Path) -> List[Path]:
    """Split video losslessly into MP4 parts guaranteed to stay below TELEGRAM_MAX_BYTES."""
    parts_dir.mkdir(parents=True, exist_ok=True)
    file_size = video_path.stat().st_size
    n_parts = max(2, int(math.ceil(file_size / (42 * 1024 * 1024))))

    for _ in range(4):
        for old in parts_dir.glob("part_*.mp4"):
            old.unlink()
        seg_time = max(15, int(math.floor(total_duration / n_parts)))
        pattern = str(parts_dir / "part_%02d.mp4")
        run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_path),
                "-c", "copy",
                "-map", "0",
                "-f", "segment",
                "-segment_time", str(seg_time),
                "-reset_timestamps", "1",
                "-movflags", "+faststart",
                pattern,
            ],
            label="ffmpeg split video for telegram",
        )
        parts = sorted(parts_dir.glob("part_*.mp4"))
        if parts and all(p.stat().st_size <= TELEGRAM_MAX_BYTES for p in parts):
            return parts
        n_parts += 1

    return sorted(parts_dir.glob("part_*.mp4"))


def deliver_to_telegram(
    cfg: Config,
    plan: VideoPlan,
    thumb_paths: List[Path],
    final_video_path: Path,
    duration_sec: float,
    work_dir: Path,
) -> None:
    if not cfg.telegram_bot_token or not cfg.chat_id:
        log.warning("Step E skipped: TELEGRAM_BOT_TOKEN or CHAT_ID not configured.")
        return

    log.info("Step E: Delivering outputs to Telegram chat %s...", cfg.chat_id)
    run_url = _github_run_url()
    size_mb = final_video_path.stat().st_size / (1024 * 1024)
    total_images = sum(len(b.image_prompts) for b in plan.blocks)
    tags_str = " ".join(f"#{re.sub(r'[^A-Za-z0-9_]', '', t)}" for t in plan.tags[:10] if t.strip())

    summary_lines = [
        f"🎬 {plan.title}",
        "",
        f"Niche: {cfg.niche} | Format: {cfg.video_format} ({cfg.width}x{cfg.height})",
        f"Duration: {duration_sec / 60.0:.2f} min ({duration_sec:.0f}s) | Size: {size_mb:.1f} MB",
        f"Blocks: {len(plan.blocks)} | Scene Images: {total_images} | Subtitles: {cfg.subtitles}",
        "",
        plan.description[:500] if plan.description else "",
    ]
    if tags_str:
        summary_lines.extend(["", tags_str])
    if run_url:
        summary_lines.extend(["", f"Full artifacts: {run_url}"])
    summary_text = "\n".join(summary_lines).strip()[:4000]

    try:
        _tg_post(
            cfg.telegram_bot_token,
            "sendMessage",
            {"chat_id": cfg.chat_id, "text": summary_text},
            timeout=TELEGRAM_TIMEOUT,
        )
    except Exception as exc:
        log.error("Telegram sendMessage (summary) failed: %s. Continuing...", exc)

    # Send 3 thumbnail variants
    existing_thumbs = [p for p in thumb_paths if p.exists()]
    if existing_thumbs:
        try:
            media = []
            files_dict: Dict[str, Any] = {}
            open_handles = []
            try:
                for idx, tp in enumerate(existing_thumbs, start=1):
                    attach_name = f"thumb_{idx}"
                    fh = open(tp, "rb")
                    open_handles.append(fh)
                    files_dict[attach_name] = (tp.name, fh, "image/jpeg")
                    item: Dict[str, Any] = {"type": "photo", "media": f"attach://{attach_name}"}
                    if idx == 1:
                        item["caption"] = f"3 Thumbnail Variants — {plan.title[:160]}"
                    media.append(item)
                _tg_post(
                    cfg.telegram_bot_token,
                    "sendMediaGroup",
                    {"chat_id": cfg.chat_id, "media": json.dumps(media)},
                    files=files_dict,
                    timeout=TELEGRAM_TIMEOUT,
                )
            finally:
                for fh in open_handles:
                    fh.close()
        except Exception as exc:
            log.warning("sendMediaGroup failed (%s); sending thumbnails individually via sendPhoto...", exc)
            for idx, tp in enumerate(existing_thumbs, start=1):
                try:
                    with open(tp, "rb") as fh:
                        _tg_post(
                            cfg.telegram_bot_token,
                            "sendPhoto",
                            {"chat_id": cfg.chat_id, "caption": f"Thumbnail #{idx} — {plan.title[:160]}"},
                            files={"photo": (tp.name, fh, "image/jpeg")},
                            timeout=TELEGRAM_TIMEOUT,
                        )
                except Exception as photo_exc:
                    log.error("Telegram sendPhoto (thumbnail #%d) failed: %s. Continuing...", idx, photo_exc)

    # Deliver final video (single upload or auto-split if >48MB) without crashing the workflow
    thumb_for_video: Optional[Path] = existing_thumbs[0] if existing_thumbs else None
    try:
        if final_video_path.stat().st_size <= TELEGRAM_MAX_BYTES:
            _send_single_video(
                cfg, final_video_path, duration_sec, f"{plan.title[:180]}", thumb_for_video, work_dir
            )
        else:
            log.info("final_video.mp4 is %.1f MB (>48 MB limit). Splitting cleanly for Telegram delivery...", size_mb)
            parts_dir = work_dir / "telegram_parts"
            parts = _split_video_for_telegram(final_video_path, duration_sec, parts_dir)
            oversized = [p for p in parts if p.stat().st_size > TELEGRAM_MAX_BYTES]
            if oversized or not parts:
                msg = (
                    f"Video is {size_mb:.1f} MB (exceeds Telegram Bot API 50 MB limit) and could not be cleanly split."
                    + (f"\nDownload the full unsplit 1080p master here:\n{run_url}" if run_url else "")
                )
                _tg_post(
                    cfg.telegram_bot_token,
                    "sendMessage",
                    {"chat_id": cfg.chat_id, "text": msg},
                    timeout=TELEGRAM_TIMEOUT,
                )
            else:
                notice = f"Sending {len(parts)} lossless parts (master is {size_mb:.1f} MB > Telegram 50 MB limit)."
                if run_url:
                    notice += f"\nUnsplit master artifact: {run_url}"
                _tg_post(
                    cfg.telegram_bot_token,
                    "sendMessage",
                    {"chat_id": cfg.chat_id, "text": notice},
                    timeout=TELEGRAM_TIMEOUT,
                )
                for idx, part_path in enumerate(parts, start=1):
                    part_dur = probe_duration(part_path)
                    _send_single_video(
                        cfg,
                        part_path,
                        part_dur,
                        f"Part {idx}/{len(parts)} — {plan.title[:160]}",
                        thumb_for_video if idx == 1 else None,
                        work_dir,
                    )
        log.info("Step E complete: Telegram delivery finished.")
    except Exception as exc:
        log.error(
            "Step E Telegram video delivery FAILED (%s). "
            "Not crashing workflow because final_video.mp4 is safely saved for GitHub Artifacts.",
            exc,
        )


def _send_single_video(
    cfg: Config,
    video_path: Path,
    duration_sec: float,
    caption: str,
    thumb_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
) -> bool:
    """Send MP4 via sendVideo; on failure/timeout fall back cleanly to sendDocument."""
    data = {
        "chat_id": cfg.chat_id,
        "caption": caption[:1000],
        "supports_streaming": "true",
        "width": str(cfg.width),
        "height": str(cfg.height),
        "duration": str(int(round(duration_sec))),
    }
    open_handles = []
    try:
        vf = open(video_path, "rb")
        open_handles.append(vf)
        files: Dict[str, Any] = {"video": (video_path.name, vf, "video/mp4")}
        if thumb_path and thumb_path.exists():
            # Telegram expects thumbnail <= 200KB; resize cleanly inside work_dir
            thumb_dir = work_dir if work_dir else video_path.parent
            thumb_dir.mkdir(parents=True, exist_ok=True)
            tg_thumb = thumb_dir / "tg_thumb.jpg"
            try:
                with Image.open(thumb_path) as im:
                    im.thumbnail((320, 320))
                    im.convert("RGB").save(tg_thumb, format="JPEG", quality=82)
                tf = open(tg_thumb, "rb")
                open_handles.append(tf)
                files["thumbnail"] = ("thumbnail.jpg", tf, "image/jpeg")
            except Exception:
                pass
        _tg_post(cfg.telegram_bot_token, "sendVideo", data, files=files, timeout=TELEGRAM_TIMEOUT)
        return True
    except Exception as exc:
        log.warning(
            "sendVideo failed for %s (%s). Falling back to sendDocument...",
            video_path.name, exc,
        )
    finally:
        for fh in open_handles:
            fh.close()

    # Fallback: upload as a plain MP4 document
    try:
        with open(video_path, "rb") as df:
            _tg_post(
                cfg.telegram_bot_token,
                "sendDocument",
                {"chat_id": cfg.chat_id, "caption": caption[:1000]},
                files={"document": (video_path.name, df, "video/mp4")},
                timeout=TELEGRAM_TIMEOUT,
            )
        return True
    except Exception as doc_exc:
        log.error(
            "sendDocument fallback also failed for %s (%s). "
            "Continuing without crashing workflow (video saved as GitHub Artifact).",
            video_path.name, doc_exc,
        )
        return False


# ---------------------------------------------------------------------------
# Persistence & Entrypoint
# ---------------------------------------------------------------------------


def save_plan_artifacts(cfg: Config, plan: VideoPlan, duration_sec: float, final_video_path: Path) -> None:
    script_data = {
        "title": plan.title,
        "description": plan.description,
        "tags": plan.tags,
        "niche": cfg.niche,
        "mode": cfg.mode,
        "format": cfg.video_format,
        "target_minutes": cfg.target_minutes if cfg.video_format == "long" else None,
        "image_mode": cfg.image_mode,
        "voice": cfg.voice,
        "subtitles": cfg.subtitles,
        "duration_seconds": round(duration_sec, 2),
        "file_size_mb": round(final_video_path.stat().st_size / (1024 * 1024), 2) if final_video_path.exists() else 0.0,
        "thumbnail_prompts": plan.thumbnail_prompts,
        "blocks": [
            {
                "index": b.index,
                "chapter": b.chapter,
                "emotion": b.emotion,
                "color_palette": b.color_palette,
                "camera_motion": b.camera_motion,
                "narration": b.narration,
                "duration_seconds": round(b.duration, 2),
                "image_prompts": b.image_prompts,
            }
            for b in plan.blocks
        ],
    }
    (cfg.output_dir / "script.json").write_text(json.dumps(script_data, indent=2), encoding="utf-8")

    meta_text = (
        f"TITLE:\n{plan.title}\n\n"
        f"DESCRIPTION:\n{plan.description}\n\n"
        f"TAGS:\n{', '.join(plan.tags)}\n\n"
        f"FORMAT: {cfg.video_format} ({cfg.width}x{cfg.height})\n"
        f"DURATION: {duration_sec:.1f}s ({duration_sec / 60.0:.2f} min)\n"
    )
    (cfg.output_dir / "metadata.txt").write_text(meta_text, encoding="utf-8")


def main() -> int:
    start_time = time.monotonic()
    cfg = load_config()
    check_ffmpeg()

    log.info("=" * 68)
    log.info("YouTube Automated Video Generation Engine")
    target_label = (
        f"{cfg.target_minutes:g}m" if (cfg.video_format == "long" and cfg.target_minutes) else "auto"
    )
    log.info(
        "NICHE=%s | MODE=%s | FORMAT=%s (%dx%d) | TARGET_MINUTES=%s | IMAGE_MODE=%s | VOICE=%s | SUBTITLES=%s",
        cfg.niche, cfg.mode, cfg.video_format, cfg.width, cfg.height,
        target_label, cfg.image_mode, cfg.voice, cfg.subtitles,
    )
    log.info("=" * 68)

    work_dir = cfg.output_dir / "_work"
    audio_dir = work_dir / "audio"
    images_dir = work_dir / "images"
    segments_dir = work_dir / "segments"
    thumbs_dir = cfg.output_dir / "thumbnails"
    final_video_path = cfg.output_dir / "final_video.mp4"
    srt_path = cfg.output_dir / "subtitles.srt"
    ass_path = cfg.output_dir / "subtitles.ass"

    # Step A: Scripting & Multi-Image Beats
    plan = build_video_plan(cfg)

    # Save initial script draft early for debugging/inspection
    save_plan_artifacts(cfg, plan, 0.0, final_video_path)

    # Step B: Voiceover & Timing
    generate_voiceovers(cfg, plan, audio_dir)

    # Step C: Parallel Image & Thumbnail Generation
    thumb_paths = generate_all_images(cfg, plan, images_dir, thumbs_dir)

    # Step D: FFmpeg Ken Burns Assembly + Optional Subtitles
    final_duration = assemble_video(cfg, plan, segments_dir, final_video_path, srt_path, ass_path)

    # Update final metadata JSON/TXT with actual duration & file size
    save_plan_artifacts(cfg, plan, final_duration, final_video_path)

    # Step E: Telegram Delivery
    deliver_to_telegram(cfg, plan, thumb_paths, final_video_path, final_duration, work_dir)

    elapsed = time.monotonic() - start_time
    log.info("=" * 68)
    log.info("ALL DONE in %.1fs (%.2f min)! Output: %s", elapsed, elapsed / 60.0, final_video_path)
    log.info("=" * 68)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as fatal_exc:
        log.exception("Fatal error: %s", fatal_exc)
        sys.exit(1)
