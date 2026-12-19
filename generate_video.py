#!/usr/bin/env python3
"""
Automated $0-Cost Cloud YouTube Video Generation Engine.

Pipeline:
  Step A: Scripting & multi-image beats (3-5 distinct visual prompts per block)
          + 3 high-CTR thumbnail prompts via Gemini API (google-generativeai).
  Step B: Voiceover (.mp3) & word-level timing (.srt + pixel-accurate .ass) via Edge-TTS.
  Step C: Sequential image & thumbnail generation via Pollinations.ai (Flux/Turbo, nologo=true).
  Step D: Smooth alternating Ken Burns assembly + optional dynamic subtitle burning via FFmpeg.
  Step E: Delivery of 3 thumbnails + final_video.mp4 (auto-split if >50MB) via Telegram Bot API.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import edge_tts
import google.generativeai as genai
import requests
from mutagen.mp3 import MP3
from PIL import Image, ImageDraw, ImageFilter, ImageOps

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
POLLINATIONS_BASE_URL = "https://image.pollinations.ai/prompt/"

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
            "dramatic classical marble statue, obsidian shadows, warm golden rim lighting, "
            "drifting subtle dust motes in moody shaft of light, cinematic dark minimal stone background, "
            "ultra-detailed carved marble texture"
        ),
        "palette": ((12, 12, 14), (36, 32, 28), (222, 178, 92)),
        "tone": "calm, resonant, timeless, authoritative, and suspenseful at the ending",
        "extra_rule": (
            "CRITICAL: End the final narration block with a compelling cliffhanger hook such as "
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
    gemini_model_override: Optional[str] = None
    pollinations_api_key: Optional[str] = None
    min_request_interval: float = 3.0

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
        "--min-request-interval",
        dest="min_request_interval",
        type=float,
        default=float(os.getenv("POLLINATIONS_MIN_INTERVAL", "3.0")),
    )
    args = parser.parse_args()

    niche = (args.niche or "").strip().lower()
    mode = (args.mode or "").strip().lower()
    video_format = (args.video_format or "").strip().lower()
    topic = (args.topic or "").strip()
    voice = (args.voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    subtitles = parse_bool(args.subtitles, default=True)
    chat_id = (args.chat_id or "").strip()
    gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    telegram_bot_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    gemini_model_override = (os.getenv("GEMINI_MODEL") or "").strip() or None
    pollinations_api_key = (os.getenv("POLLINATIONS_API_KEY") or "").strip() or None

    if niche not in VALID_NICHES:
        raise ValueError(f"Invalid NICHE '{niche}'. Must be one of: {', '.join(VALID_NICHES)}")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid MODE '{mode}'. Must be one of: {', '.join(VALID_MODES)}")
    if video_format not in VALID_FORMATS:
        raise ValueError(f"Invalid FORMAT '{video_format}'. Must be one of: {', '.join(VALID_FORMATS)}")
    if not topic:
        raise ValueError("TOPIC is required (or custom script text when MODE=custom_script).")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required.")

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
        gemini_model_override=gemini_model_override,
        pollinations_api_key=pollinations_api_key,
        min_request_interval=max(0.0, args.min_request_interval),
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


def normalize_visual_prompt(raw: str, style_lock: str, aspect_phrase: str, max_len: int = 760) -> str:
    prompt = clean_text(raw)
    prompt = prompt.replace('"', "").replace("`", "")
    # Avoid duplicating STYLE_LOCK if Gemini already pasted part of it
    style_snippet = style_lock.split(",")[0].strip().lower()
    parts = [prompt]
    if style_snippet not in prompt.lower():
        parts.append(style_lock)
    parts.append(aspect_phrase)
    parts.append("no watermark, no logo, no gibberish text, crisp sharp focus")
    full = ", ".join(p for p in parts if p)
    if len(full) > max_len:
        # Preserve style & composition tail by trimming scene description first
        tail = f", {style_lock}, {aspect_phrase}, no watermark, no logo, crisp focus"
        allowed_head = max(120, max_len - len(tail))
        head = prompt[:allowed_head].rsplit(" ", 1)[0].rstrip(",.;:")
        full = f"{head}{tail}"
    return full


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
    log.info("Step A: Generating English script & multi-image beats with Gemini...")
    niche_cfg = STYLE_LOCK[cfg.niche]
    style_desc = niche_cfg["style"]
    client = GeminiClient(cfg.gemini_api_key, cfg.gemini_model_override)

    system_prompt = (
        "You are an elite YouTube retention scriptwriter and cinematic art director. "
        "STRICT REQUIREMENT: Output strictly in English and return ONLY valid JSON with no commentary. "
        f"Niche: {niche_cfg['label']} ({niche_cfg['description']}). "
        f"Tone: {niche_cfg['tone']}. "
        f"Visual STYLE_LOCK to reflect in every image prompt: {style_desc}. "
        f"Niche rule: {niche_cfg['extra_rule']} "
        "Visual prompts must describe concrete, filmable scenes (subject, action, camera angle, lighting, setting, mood) "
        "with NO gibberish text, NO captions, and NO watermarks."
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

    for idx, block in enumerate(plan.blocks, start=1):
        block.index = idx
        block.narration = clean_text(block.narration)
        raw_beats = enforce_image_beat_count(block.image_prompts, block.narration, min_beats=3, max_beats=5)
        block.image_prompts = [
            normalize_visual_prompt(p, style_desc, cfg.aspect_phrase) for p in raw_beats
        ]

    # Ensure strictly 3 distinct high-CTR thumbnail prompts
    raw_thumbs = [clean_text(t) for t in plan.thumbnail_prompts if clean_text(t)]
    thumb_angles = [
        "dramatic high-contrast heroic composition, central focal point, intense rim light, viral YouTube thumbnail style",
        "split-contrast visual tension showing cause and effect, bold depth of field, striking color contrast",
        "mysterious extreme close-up focal object with glowing accents, dramatic negative space, click-worthy composition",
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
    user_prompt = f"""Create a high-retention vertical YouTube Short (9:16, target 48-58 seconds total) on the topic:
"{cfg.topic}"

Structure requirements:
- Produce 6 to 8 narration blocks.
- Each block MUST be 16 to 24 spoken words (~6-10 seconds at natural pace). Total script ~120-150 words.
- Open with an explosive scroll-stopping hook in Block 1 (first 2 seconds matter!).
- CRITICAL FOR RETENTION: Each narration block MUST contain 3 to 5 DISTINCT sequential "image_prompts" (so the visual cuts every 2-3 seconds in sync with the narration — NEVER repeat the same shot).
- Also provide 3 DISTINCT high-CTR vertical thumbnail prompts.
{stoic_line}
Return EXACTLY this JSON schema:
{{
  "title": "Catchy high-CTR title under 70 chars",
  "description": "Engaging 2-3 sentence English description with 4-6 relevant hashtags including #Shorts",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "shorts"],
  "thumbnail_prompts": ["prompt 1", "prompt 2", "prompt 3"],
  "blocks": [
    {{
      "chapter": "Hook",
      "narration": "Exact spoken English narration for this block...",
      "image_prompts": [
        "Beat 1 visual scene...",
        "Beat 2 visual scene...",
        "Beat 3 visual scene..."
      ]
    }}
  ]
}}"""

    data = client.generate_json(system_prompt, user_prompt, temperature=0.8)
    blocks_raw = data.get("blocks") or []
    if not blocks_raw:
        raise ValueError("Gemini returned zero narration blocks for Short.")

    blocks = [
        NarrationBlock(
            index=i + 1,
            narration=clean_text(b.get("narration", "")),
            image_prompts=list(b.get("image_prompts") or []),
            chapter=clean_text(b.get("chapter", "")),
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


def _build_long_auto_plan(
    cfg: Config,
    client: GeminiClient,
    system_prompt: str,
    niche_cfg: Dict[str, Any],
) -> VideoPlan:
    # Step A1: Outline & Metadata (8 chapters -> ~48-52 blocks -> ~1,400-1,600 words -> ~9.5-11 min)
    outline_prompt = f"""Plan a high-retention long-form widescreen YouTube video (16:9, target 9-11 minutes total) on:
"{cfg.topic}"

Plan requirements:
- Design 8 logical, tightly paced chapters progressing from a riveting Hook through escalating insights, stories, or frameworks to a memorable Conclusion.
- Each chapter will later be expanded into 6 narration blocks (~26-32 words each, ~11-14s each), totaling ~48 blocks (~1,450 words, ~10 minutes).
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
      "target_blocks": 6
    }}
  ]
}}"""

    outline = client.generate_json(system_prompt, outline_prompt, temperature=0.75)
    chapters = outline.get("chapters") or []
    if len(chapters) < 4:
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
            f"({int(c.get('target_blocks') or 6)} blocks) — {c.get('summary')}"
            for i, c in enumerate(batch)
        )
        expected_blocks = sum(int(c.get("target_blocks") or 6) for c in batch)
        is_final_batch = (batch_start + batch_size) >= len(chapters)
        ending_note = (
            "This is the FINAL batch — close cleanly with a memorable takeaway and subtle subscribe prompt."
            if is_final_batch
            else "Build strong forward momentum and open loops leading naturally into the next chapter."
        )

        batch_prompt = f"""Write narration blocks for a 10-minute YouTube video titled "{title}" (topic: "{cfg.topic}").

Previous narrative context:
{recap}

Write these chapters now ({expected_blocks} blocks total):
{batch_desc}

Strict requirements:
- Each block MUST be 26 to 34 spoken English words (~11-14 seconds when read aloud).
- No markdown headers, no stage directions, no "[Narrator]" labels inside "narration".
- CRITICAL FOR RETENTION: EVERY single block MUST have 3 to 4 DISTINCT sequential "image_prompts" describing evolving visuals that shift every 3-4 seconds in exact sync with the words spoken in that block.
- Keep smooth conversational transitions. {ending_note}

Return EXACTLY this JSON schema:
{{
  "recap_for_next_batch": "1-2 sentences summarizing the last thought for seamless continuity",
  "blocks": [
    {{
      "chapter": "Chapter title",
      "narration": "Exact spoken English text (26-34 words)...",
      "image_prompts": [
        "Beat 1 visual...",
        "Beat 2 visual...",
        "Beat 3 visual..."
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
        batch_data = client.generate_json(system_prompt, batch_prompt, temperature=0.75)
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

        prompt = f"""You are visualizing a custom voiceover script. Do NOT rewrite the narration.
For EACH numbered narration block below, generate {beats_count} DISTINCT sequential visual "image_prompts" synced to the phrases inside that block (so visuals change every 3-4 seconds).
{"Also provide a viral YouTube title, description, tags, and 3 DISTINCT high-CTR thumbnail prompts." if include_meta else ""}

Blocks:
{numbered}

Return EXACTLY this JSON schema:
{{
{meta_schema}  "visual_blocks": [
    {{
      "number": {start + 1},
      "image_prompts": ["Beat 1...", "Beat 2...", "Beat 3..."]
    }}
  ]
}}"""

        data = client.generate_json(system_prompt, prompt, temperature=0.7)
        if include_meta:
            title = clean_text(data.get("title") or "Custom Script Video")
            description = clean_text(data.get("description") or "")
            tags = [clean_text(t) for t in (data.get("tags") or []) if clean_text(t)]
            thumb_prompts = list(data.get("thumbnail_prompts") or [])

        visual_map: Dict[int, List[str]] = {}
        for vb in data.get("visual_blocks") or []:
            try:
                num = int(vb.get("number", -1))
                visual_map[num] = list(vb.get("image_prompts") or [])
            except (TypeError, ValueError):
                continue

        for i, text in enumerate(chunk):
            block_num = start + i + 1
            all_blocks.append(
                NarrationBlock(
                    index=block_num,
                    narration=text,
                    image_prompts=visual_map.get(block_num, []),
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
) -> List[Tuple[float, float, str]]:
    """Group WordBoundary events into punchy, high-retention phrase cues synced to segment offsets."""
    max_words = 3 if is_short else 6
    max_chars = 22 if is_short else 42
    max_gap = 0.35

    cues: List[Tuple[float, float, str]] = []
    global_offset = 0.0

    for block in blocks:
        seg_len = block.segment_duration if block.segment_duration > 0 else block.duration
        words = block.word_timings or fallback_word_timings(block.narration, block.duration)
        phrase: List[str] = []
        phrase_start = 0.0
        phrase_end = 0.0

        def flush() -> None:
            nonlocal phrase
            if not phrase:
                return
            text = clean_text(" ".join(phrase))
            if text:
                start_t = global_offset + max(0.0, phrase_start)
                end_t = global_offset + min(seg_len, max(phrase_start + 0.12, phrase_end))
                if end_t > start_t:
                    cues.append((start_t, end_t, text))
            phrase = []

        for w_start, w_end, w_text in words:
            if not w_text:
                continue
            projected_len = len(" ".join(phrase + [w_text]))
            gap = (w_start - phrase_end) if phrase else 0.0
            if phrase and (len(phrase) >= max_words or projected_len > max_chars or gap > max_gap):
                flush()
            if not phrase:
                phrase_start = w_start
            phrase.append(w_text)
            phrase_end = w_end
            if w_text.endswith((".", "!", "?", ";", ":")):
                flush()

        flush()
        global_offset += seg_len

    # Ensure non-overlapping monotonically ordered cues
    cleaned_cues: List[Tuple[float, float, str]] = []
    for start_t, end_t, text in cues:
        if cleaned_cues and start_t < cleaned_cues[-1][1]:
            prev_s, _, prev_t = cleaned_cues[-1]
            cleaned_cues[-1] = (prev_s, max(prev_s + 0.08, start_t - 0.01), prev_t)
        cleaned_cues.append((start_t, max(start_t + 0.1, end_t), text))
    return cleaned_cues


def write_srt_and_ass(
    cues: List[Tuple[float, float, str]],
    srt_path: Path,
    ass_path: Path,
    cfg: Config,
) -> None:
    """Write standard .srt and pixel-accurate stylized .ass matching video resolution."""
    srt_lines: List[str] = []
    for idx, (s, e, text) in enumerate(cues, start=1):
        srt_lines.append(f"{idx}\n{format_srt_timestamp(s)} --> {format_srt_timestamp(e)}\n{text}\n")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Pixel-accurate ASS style using video's native PlayResX x PlayResY
    if cfg.is_short:
        font_size = 78
        outline = 7
        shadow = 3
        margin_v = 420  # Safely above YouTube Shorts UI chrome
        margin_lr = 70
        primary_color = "&H0000EAFF"  # Vibrant retention yellow-gold (ASS uses &HAABBGGRR)
    else:
        font_size = 56
        outline = 5
        shadow = 2
        margin_v = 85
        margin_lr = 120
        primary_color = "&H00FFFFFF"  # Crisp bright white

    ass_header = f"""[Script Info]
Title: Generated YouTube Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {cfg.width}
PlayResY: {cfg.height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,{font_size},{primary_color},&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []
    for s, e, text in cues:
        display = text.upper() if cfg.is_short else text
        safe = display.replace("{", "(").replace("}", ")").replace("\n", " ")
        # Subtle snappy pop-in fade for Shorts feel
        anim = r"{\fad(40,40)\fscx106\fscy106\t(0,90,\fscx100\fscy100)}" if cfg.is_short else r"{\fad(60,60)}"
        events.append(
            f"Dialogue: 0,{format_ass_timestamp(s)},{format_ass_timestamp(e)},Default,,0,0,0,,{anim}{safe}"
        )

    ass_path.write_text(ass_header + "\n".join(events) + "\n", encoding="utf-8")
    log.info("Wrote %d dynamic subtitle cues -> %s & %s", len(cues), srt_path.name, ass_path.name)


# ---------------------------------------------------------------------------
# Step C: Sequential Image & Thumbnail Generation (Pollinations.ai Flux/Turbo)
# ---------------------------------------------------------------------------

POLLINATIONS_RETRY_BACKOFFS = (5, 10, 15, 20)
POLLINATIONS_MODELS = ("flux", "turbo")


def _deterministic_seed(label: str, attempt: int = 0) -> int:
    digest = hashlib.sha256(f"{label}:{attempt}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 2_147_483_647


def _validate_and_save_image(raw_bytes: bytes, out_path: Path, width: int, height: int) -> None:
    from io import BytesIO

    with Image.open(BytesIO(raw_bytes)) as img:
        img.verify()
    with Image.open(BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        fitted = ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        fitted.save(out_path, format="JPEG", quality=92, optimize=True)


def _create_niche_fallback_image(out_path: Path, cfg: Config, seed: int) -> None:
    """Create a sleek moody niche-colored gradient vignette if remote image host fails permanently."""
    c1, c2, accent = STYLE_LOCK[cfg.niche]["palette"]
    w, h = cfg.width, cfg.height
    rng = random.Random(seed)

    # Low-res gradient upscaled smoothly for speed
    small_w, small_h = 160, 90 if w > h else 160
    grad = Image.new("RGB", (small_w, small_h))
    px = grad.load()
    for y in range(small_h):
        ty = y / max(small_h - 1, 1)
        for x in range(small_w):
            tx = x / max(small_w - 1, 1)
            mix = 0.65 * ty + 0.35 * tx
            r = int(c1[0] * (1 - mix) + c2[0] * mix)
            g = int(c1[1] * (1 - mix) + c2[1] * mix)
            b = int(c1[2] * (1 - mix) + c2[2] * mix)
            px[x, y] = (r, g, b)

    img = grad.resize((w, h), resample=Image.Resampling.BICUBIC)
    glow = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(glow)
    cx = int(w * rng.uniform(0.35, 0.65))
    cy = int(h * rng.uniform(0.35, 0.65))
    radius = int(min(w, h) * 0.42)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=accent)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=int(min(w, h) * 0.22)))

    blended = Image.blend(img, glow, alpha=0.28)
    blended.save(out_path, format="JPEG", quality=90)


def _fetch_single_image(
    prompt: str,
    out_path: Path,
    cfg: Config,
    label: str,
    max_attempts: int = 5,
) -> Tuple[Path, bool]:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; YTAutoEngine/1.0)",
        "Accept": "image/*",
    }
    if cfg.pollinations_api_key:
        headers["Authorization"] = f"Bearer {cfg.pollinations_api_key}"

    encoded_prompt = urllib.parse.quote(prompt, safe="")
    last_error = "unknown error"

    for attempt in range(max_attempts):
        seed = _deterministic_seed(label, attempt)
        model_choice = POLLINATIONS_MODELS[attempt % len(POLLINATIONS_MODELS)]
        params: Dict[str, Any] = {
            "model": model_choice,
            "width": cfg.width,
            "height": cfg.height,
            "seed": seed,
            "safe": "true",
            "enhance": "false",
            "nologo": "true",
        }
        url = f"{POLLINATIONS_BASE_URL}{encoded_prompt}?{urllib.parse.urlencode(params)}"
        if "nologo=true" not in url:
            url += "&nologo=true"

        try:
            resp = requests.get(url, headers=headers, timeout=60)
            ctype = resp.headers.get("Content-Type", "").lower()

            if resp.status_code != 200:
                snippet = resp.text[:300].replace("\n", " ").strip()
                raise RuntimeError(
                    f"HTTP {resp.status_code} | Content-Type='{ctype}' | "
                    f"bytes={len(resp.content)} | body='{snippet}'"
                )

            if not ctype.startswith("image/"):
                snippet = resp.text[:300].replace("\n", " ").strip()
                raise ValueError(
                    f"HTTP {resp.status_code} returned non-image Content-Type='{ctype}' | "
                    f"bytes={len(resp.content)} | body='{snippet}'"
                )

            if not resp.content or len(resp.content) <= 4096:
                raise ValueError(
                    f"HTTP {resp.status_code} image payload too small ({len(resp.content)} bytes)"
                )

            _validate_and_save_image(resp.content, out_path, cfg.width, cfg.height)
            log.info(
                "  Image [%s] OK (model=%s, attempt=%d/%d, %d bytes, nologo=true)",
                label, model_choice, attempt + 1, max_attempts, len(resp.content),
            )
            return out_path, True
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts - 1:
                backoff = POLLINATIONS_RETRY_BACKOFFS[
                    min(attempt, len(POLLINATIONS_RETRY_BACKOFFS) - 1)
                ]
                next_model = POLLINATIONS_MODELS[(attempt + 1) % len(POLLINATIONS_MODELS)]
                log.warning(
                    "  Image [%s] attempt %d/%d FAILED (model=%s) -> %s. "
                    "Retrying in %ds with model=%s...",
                    label, attempt + 1, max_attempts, model_choice, last_error, backoff, next_model,
                )
                time.sleep(backoff)
            else:
                log.error(
                    "  Image [%s] attempt %d/%d FAILED (model=%s) -> %s. No retries remaining.",
                    label, attempt + 1, max_attempts, model_choice, last_error,
                )

    log.error(
        "Image [%s] FAILED all %d retries (last error: %s). Falling back to niche-styled gradient frame.",
        label, max_attempts, last_error,
    )
    _create_niche_fallback_image(out_path, cfg, _deterministic_seed(label))
    return out_path, False


def generate_all_images(
    cfg: Config,
    plan: VideoPlan,
    images_dir: Path,
    thumbs_dir: Path,
) -> List[Path]:
    images_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, str, Path, int]] = []
    # 3 thumbnails first
    thumb_paths: List[Path] = []
    for i, t_prompt in enumerate(plan.thumbnail_prompts, start=1):
        tp = thumbs_dir / f"thumbnail_{i}.jpg"
        thumb_paths.append(tp)
        tasks.append((f"thumb_{i}", t_prompt, tp, 5))

    # All scene beat images
    for block in plan.blocks:
        block.image_paths = []
        for j, img_prompt in enumerate(block.image_prompts, start=1):
            ip = images_dir / f"b{block.index:04d}_i{j:02d}.jpg"
            block.image_paths.append(ip)
            tasks.append((f"b{block.index:04d}_i{j:02d}", img_prompt, ip, 5))

    delay = cfg.min_request_interval
    log.info(
        "Step C: Fetching %d images sequentially (%d scene beats + %d thumbnails) at %dx%d "
        "via Pollinations.ai (flux/turbo, nologo=true, delay=%.1fs, timeout=60s)...",
        len(tasks), len(tasks) - len(thumb_paths), len(thumb_paths), cfg.width, cfg.height, delay,
    )

    ok_count = 0
    fallback_count = 0

    for idx, (label, prompt, out_path, max_tries) in enumerate(tasks, start=1):
        if idx > 1 and delay > 0:
            time.sleep(delay)
        log.info("  [%d/%d] Fetching %s...", idx, len(tasks), label)
        try:
            _, ok = _fetch_single_image(prompt, out_path, cfg, label, max_tries)
            if ok:
                ok_count += 1
            else:
                fallback_count += 1
        except Exception as exc:
            fallback_count += 1
            log.error(
                "  Unexpected error generating image [%s]: %s: %s. Falling back to niche gradient frame.",
                label, type(exc).__name__, exc,
            )
            _create_niche_fallback_image(out_path, cfg, _deterministic_seed(label))

    log.info("Step C complete: %d live images, %d fallback frames.", ok_count, fallback_count)
    return thumb_paths


# ---------------------------------------------------------------------------
# Step D: FFmpeg Ken Burns Assembly & Subtitle Burning
# ---------------------------------------------------------------------------


def _build_ken_burns_expr(effect: str, frames: int, width: int, height: int) -> str:
    denom = max(frames, 1)
    # Oversample before zoompan to prevent integer stair-step jitter
    up_w = int(width * 1.35)
    up_h = int(height * 1.35)
    # Make even
    up_w += up_w % 2
    up_h += up_h % 2

    if effect == "zoom_in":
        z = f"1+0.15*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif effect == "zoom_out":
        z = f"1.15-0.15*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif effect == "pan_right":
        z = "1.14"
        x = f"(iw-iw/zoom)*on/{denom}"
        y = "ih/2-(ih/zoom/2)"
    else:  # pan_left
        z = "1.14"
        x = f"(iw-iw/zoom)*(1-on/{denom})"
        y = "ih/2-(ih/zoom/2)"

    return (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={width}x{height}:fps={FPS},"
        f"setsar=1,format=yuv420p"
    )


def _distribute_frames(total_frames: int, n_images: int) -> List[int]:
    base, rem = divmod(total_frames, n_images)
    return [base + (1 if i < rem else 0) for i in range(n_images)]


def assemble_video(
    cfg: Config,
    plan: VideoPlan,
    segments_dir: Path,
    final_video_path: Path,
    srt_path: Path,
    ass_path: Path,
) -> float:
    log.info("Step D: Assembling Ken Burns segments with FFmpeg (%dx%d @ %dfps)...", cfg.width, cfg.height, FPS)
    segments_dir.mkdir(parents=True, exist_ok=True)
    global_img_idx = 0

    for block in plan.blocks:
        if not block.audio_path or not block.image_paths:
            raise RuntimeError(f"Block {block.index} missing audio or images.")

        total_frames = max(len(block.image_paths) * 15, int(round(block.duration * FPS)))
        frame_allocs = _distribute_frames(total_frames, len(block.image_paths))
        seg_duration = total_frames / float(FPS)

        cmd: List[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        filter_parts: List[str] = []
        concat_inputs: List[str] = []

        for idx, (img_path, n_frames) in enumerate(zip(block.image_paths, frame_allocs)):
            cmd.extend(["-i", str(img_path)])
            effect = KEN_BURNS_EFFECTS[global_img_idx % len(KEN_BURNS_EFFECTS)]
            global_img_idx += 1
            kb = _build_ken_burns_expr(effect, n_frames, cfg.width, cfg.height)
            filter_parts.append(f"[{idx}:v]{kb}[v{idx}]")
            concat_inputs.append(f"[v{idx}]")

        audio_input_idx = len(block.image_paths)
        cmd.extend(["-i", str(block.audio_path)])

        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(block.image_paths)}:v=1:a=0[vout]")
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

    # Always write global synced SRT & ASS using exact measured segment durations
    cues = group_word_timings_into_cues(plan.blocks, cfg.is_short)
    write_srt_and_ass(cues, srt_path, ass_path, cfg)

    if cfg.subtitles and cues:
        log.info("Burning dynamic stylized subtitles into final video...")
        # Run with cwd=output_dir using bare filename so libass never trips on colons/spaces
        sub_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(merged_path),
            "-vf", f"ass={ass_path.name}",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22" if cfg.is_short else "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(final_video_path),
        ]
        try:
            run_cmd(sub_cmd, cwd=ass_path.parent, label="ffmpeg burn ass subtitles")
        except Exception as exc:
            log.warning("ASS subtitle burn failed (%s); falling back to FFmpeg SRT subtitles filter...", exc)
            font_size = 12 if cfg.is_short else 15
            margin_v = 66 if cfg.is_short else 22
            primary = "&H0000EAFF" if cfg.is_short else "&H00FFFFFF"
            force_style = (
                f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,"
                f"PrimaryColour={primary},OutlineColour=&H00000000,"
                f"BackColour=&H80000000,BorderStyle=1,Outline=2,Shadow=1,"
                f"Alignment=2,MarginV={margin_v}"
            )
            srt_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(merged_path),
                "-vf", f"subtitles={srt_path.name}:force_style='{force_style}'",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "22" if cfg.is_short else "23",
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(final_video_path),
            ]
            run_cmd(srt_cmd, cwd=srt_path.parent, label="ffmpeg burn srt subtitles")
    else:
        shutil.copy2(merged_path, final_video_path)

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


def _tg_post(bot_token: str, method: str, data: Dict[str, Any], files: Optional[Dict[str, Any]] = None, timeout: int = 120) -> Dict[str, Any]:
    url = f"https://api.telegram.org/bot{bot_token}/{method}"
    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            # Rewind any file objects before retry
            if files:
                for val in files.values():
                    if isinstance(val, tuple) and hasattr(val[1], "seek"):
                        val[1].seek(0)
                    elif hasattr(val, "seek"):
                        val.seek(0)
            resp = requests.post(url, data=data, files=files, timeout=timeout)
            payload = resp.json() if resp.headers.get("Content-Type", "").startswith("application/json") else {}
            if resp.status_code == 200 and payload.get("ok"):
                return payload
            raise RuntimeError(f"Telegram {method} failed (HTTP {resp.status_code}): {resp.text[:400]}")
        except Exception as exc:
            last_err = exc
            time.sleep(3 * attempt)
    raise RuntimeError(str(last_err))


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

    _tg_post(cfg.telegram_bot_token, "sendMessage", {"chat_id": cfg.chat_id, "text": summary_text})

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
                    timeout=120,
                )
            finally:
                for fh in open_handles:
                    fh.close()
        except Exception as exc:
            log.warning("sendMediaGroup failed (%s); sending thumbnails individually...", exc)
            for idx, tp in enumerate(existing_thumbs, start=1):
                with open(tp, "rb") as fh:
                    _tg_post(
                        cfg.telegram_bot_token,
                        "sendPhoto",
                        {"chat_id": cfg.chat_id, "caption": f"Thumbnail #{idx} — {plan.title[:160]}"},
                        files={"photo": (tp.name, fh, "image/jpeg")},
                        timeout=120,
                    )

    # Deliver final video (single upload or auto-split if >48MB)
    thumb_for_video: Optional[Path] = existing_thumbs[0] if existing_thumbs else None
    if final_video_path.stat().st_size <= TELEGRAM_MAX_BYTES:
        _send_single_video(cfg, final_video_path, duration_sec, f"{plan.title[:180]}", thumb_for_video, work_dir)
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
            _tg_post(cfg.telegram_bot_token, "sendMessage", {"chat_id": cfg.chat_id, "text": msg})
        else:
            notice = f"Sending {len(parts)} lossless parts (master is {size_mb:.1f} MB > Telegram 50 MB limit)."
            if run_url:
                notice += f"\nUnsplit master artifact: {run_url}"
            _tg_post(cfg.telegram_bot_token, "sendMessage", {"chat_id": cfg.chat_id, "text": notice})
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


def _send_single_video(
    cfg: Config,
    video_path: Path,
    duration_sec: float,
    caption: str,
    thumb_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
) -> None:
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
        _tg_post(cfg.telegram_bot_token, "sendVideo", data, files=files, timeout=300)
    finally:
        for fh in open_handles:
            fh.close()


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
        "voice": cfg.voice,
        "subtitles": cfg.subtitles,
        "duration_seconds": round(duration_sec, 2),
        "file_size_mb": round(final_video_path.stat().st_size / (1024 * 1024), 2) if final_video_path.exists() else 0.0,
        "thumbnail_prompts": plan.thumbnail_prompts,
        "blocks": [
            {
                "index": b.index,
                "chapter": b.chapter,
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
    log.info(
        "NICHE=%s | MODE=%s | FORMAT=%s (%dx%d) | VOICE=%s | SUBTITLES=%s",
        cfg.niche, cfg.mode, cfg.video_format, cfg.width, cfg.height, cfg.voice, cfg.subtitles,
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
