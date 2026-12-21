#!/usr/bin/env python3
"""
Long-Form Automated YouTube Video Generation Engine (16:9 Only | $0 Cloud Build).

Evergreen Niches:
  - finance_all
  - psychology

Pipeline:
  Step A: Gemini Director scripting (~150 WPM, 8-10 min) with literal, meaning-driven
          visual prompts (no generic filler) + 4 sequential beats per block (~3.8-4.8s/image)
          + 3 high-CTR 16:9 thumbnail prompts.
  Step B: Edge-TTS voiceover (.mp3) & exact WordBoundary timestamps (.srt + .ass).
  Step C: Zero-crash 4-provider free AI image chain (Cloudflare 3 accounts ->
          SiliconFlow -> Hugging Face -> Pollinations.ai) with 2.5s safe pacing & stats.
  Step D: Smooth varied Ken Burns motion + vignette/contrast/grain + ambient BGM (14%)
          + procedural SFX (22%) + 1s master audio fade-out + word-highlight pop .ass
          subtitles via FFmpeg -> 1280x720 16:9 final_video.mp4.
  Step E: Telegram delivery (<47 MB auto second-pass compression if needed) with
          summary caption, 3 thumbnails, sendVideo->sendDocument fallback, & strict timeouts.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import edge_tts
import google.generativeai as genai
import requests
from mutagen.mp3 import MP3
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("yt-long-engine")

# ---------------------------------------------------------------------------
# Constants (Hard-Locked 16:9 Long-Form)
# ---------------------------------------------------------------------------

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
AI_IMG_WIDTH = 1024
AI_IMG_HEIGHT = 576
FPS = 30
DEFAULT_VOICE = "en-US-ChristopherNeural"
ASPECT_PHRASE = "widescreen 16:9 cinematic composition, crisp balanced framing"

VALID_NICHES = ("finance_all", "psychology")
VALID_MODES = ("auto", "custom_script")
WORDS_PER_MINUTE = 150

# Provider endpoints & limits
CF_FLUX_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CF_REQUEST_TIMEOUT = 35

SILICONFLOW_URL = "https://api.siliconflow.com/v1/images/generations"
SILICONFLOW_MODEL = "black-forest-labs/FLUX.1-schnell"
SILICONFLOW_TIMEOUT = 35
SILICONFLOW_BACKOFFS = (3, 6, 10)

HF_FLUX_MODEL = "black-forest-labs/FLUX.1-schnell"
HF_ROUTER_URL = f"https://router.huggingface.co/hf-inference/models/{HF_FLUX_MODEL}"
HF_TIMEOUT = 35

POLLINATIONS_BASE_URL = "https://image.pollinations.ai/prompt/"
POLLINATIONS_TIMEOUT = 50
POLLINATIONS_MAX_RETRIES = 2
POLLINATIONS_COOLDOWN_SEC = 45.0
NO_TEXT_SUFFIX = "no text, no letters, no numbers, no gibberish words, no watermarks"

IMAGE_MAX_WORKERS = 1
IMAGE_REQUEST_DELAY_SEC = 2.5
MIN_VALID_IMAGE_BYTES = 5000

# Audio mixing constants
BGM_VOLUME = 0.14
BGM_FADE_IN_SEC = 1.5
BGM_FADE_OUT_SEC = 2.0
SFX_VOLUME = 0.22
MASTER_AUDIO_FADE_OUT_SEC = 1.0

# Telegram Bot API safety
TELEGRAM_MAX_MB = 47.0
TELEGRAM_TARGET_MB = 43.0
TELEGRAM_TIMEOUT = (15, 60)  # (connect, read) seconds
TELEGRAM_MAX_RETRIES = 2
TELEGRAM_RETRY_PAUSE_SEC = 3.0

KEN_BURNS_EFFECTS = ("zoom_in", "pan_right", "zoom_out", "pan_left")

DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
]

# ---------------------------------------------------------------------------
# Niche Definitions (Strict Literal Meaning-Driven Visuals — Zero Filler)
# ---------------------------------------------------------------------------

STYLE_LOCK: Dict[str, Dict[str, Any]] = {
    "finance_all": {
        "label": "Personal, Career & Company Finance",
        "description": "High-retention analytical finance storytelling covering money, investing, economics, and corporate power.",
        "style": (
            "clean ultra-sharp editorial financial visualization and sleek 3D infographic render, "
            "rich dark navy obsidian background, glowing emerald green and brushed gold accents, "
            "crimson red contrast for losses and crashes, crisp geometric precision, dramatic volumetric rim lighting, "
            "Bloomberg-meets-cinema visual polish"
        ),
        "tone": "sharp, authoritative, analytical, urgent, curiosity-driven, and practical",
        "forbidden": (
            "businessman in office, person at laptop, coffee shop, shaking hands, happy family, "
            "smiling executive, generic desk selfie, generic city skyline with no concept, "
            "dollar bills with text, dashboards with numbers or labels, random crypto coins (unless topic is crypto)"
        ),
        "visual_rule": (
            "EVERY single image prompt MUST literally visualize the EXACT financial concept, number, or mechanism "
            "spoken at that moment WITHOUT printed text or numbers: glowing abstract inflation erosion graphs "
            "(no axis labels or digits), exponential compound-interest curves, red vs. green market crashes and "
            "vertical spikes, heavy iron debt chains vs. soaring emerald-and-gold asset towers, cash-flow pipe diagrams, "
            "stark wealth-gap scale comparisons, minimalist 3D financial infographics, vault gears, blank gold bars, "
            "and balance scales tilting violently. NEVER include dollar bills with text, dashboards with numbers, "
            "or random crypto coins unless the video topic is specifically about crypto."
        ),
        "bgm_chords": (82.41, 110.00, 164.81, 220.00),  # Sleek dark A-minor focus drone
    },
    "psychology": {
        "label": "Human Nature & Psychology",
        "description": "Deep, gripping storytelling into human behavior, cognitive biases, persuasion, and emotional patterns.",
        "style": (
            "dramatic expressive cinematic photography and dark chiaroscuro fine art atmosphere, "
            "deep obsidian shadows, warm amber and golden rim light against cold slate-blue darkness, "
            "shallow depth of field, rich skin and environmental texture, visceral psychological storytelling"
        ),
        "tone": "hypnotic, deeply insightful, empathetic yet razor-sharp, mysterious, and emotionally resonant",
        "forbidden": (
            "vague generic portrait, person staring blankly at wall, random marble bust or statue, "
            "empty silhouette with no action, generic smiling face, repetitive stock headshot"
        ),
        "visual_rule": (
            "EVERY single image prompt MUST literally visualize the EXACT psychological mechanism or emotion "
            "spoken at that moment: sharp micro-expressions, tense eye contact across a dim table, "
            "glowing neural and dopamine pathways lighting up inside a translucent head, split-mind or shattered "
            "mirror reflections, stark shadow-vs-light duality, stark isolation inside a blurred bustling crowd, "
            "manipulation chess pieces and invisible puppet strings, spiraling labyrinth/overthinking visuals, "
            "and visceral human storytelling frames."
        ),
        "bgm_chords": (73.42, 110.00, 130.81, 174.61),  # Moody Dm7 cinematic pad
    },
}

# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CloudflareAccount:
    label: str
    account_id: str
    api_token: str


@dataclass
class Config:
    niche: str
    mode: str
    target_minutes: int
    topic: str
    custom_script: str
    voice: str
    subtitles: bool
    chat_id: str
    gemini_api_key: str
    telegram_bot_token: str
    output_dir: Path
    cf_accounts: List[CloudflareAccount] = field(default_factory=list)
    siliconflow_api_key: Optional[str] = None
    hf_token: Optional[str] = None
    gemini_model_override: Optional[str] = None
    bgm_path: Optional[Path] = None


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


def parse_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def load_cf_accounts() -> List[CloudflareAccount]:
    """Build CF_ACCOUNTS dynamically from accounts 1, 2, and 3."""
    accounts: List[CloudflareAccount] = []
    for idx, suffix in enumerate(("", "_2", "_3"), start=1):
        acc_id = (os.getenv(f"CF_ACCOUNT_ID{suffix}") or "").strip()
        token = (os.getenv(f"CF_API_TOKEN{suffix}") or "").strip()
        if acc_id and token:
            accounts.append(CloudflareAccount(label=f"CF#{idx}", account_id=acc_id, api_token=token))
    return accounts


def load_config() -> Config:
    parser = argparse.ArgumentParser(
        description="Long-Form Automated YouTube Video Engine (16:9 | finance_all & psychology)"
    )
    parser.add_argument("--niche", default=os.getenv("NICHE", "finance_all"))
    parser.add_argument("--mode", default=os.getenv("MODE", "auto"))
    parser.add_argument("--target-minutes", dest="target_minutes", default=os.getenv("TARGET_MINUTES", "8"))
    parser.add_argument("--topic", default=os.getenv("TOPIC", ""))
    parser.add_argument("--custom-script", dest="custom_script", default=os.getenv("CUSTOM_SCRIPT", ""))
    parser.add_argument("--voice", default=os.getenv("VOICE", DEFAULT_VOICE))
    parser.add_argument("--subtitles", default=os.getenv("SUBTITLES", "true"))
    parser.add_argument("--chat-id", dest="chat_id", default=os.getenv("CHAT_ID", ""))
    parser.add_argument("--output-dir", dest="output_dir", default=os.getenv("OUTPUT_DIR", "output"))
    parser.add_argument("--bgm-path", dest="bgm_path", default=os.getenv("BGM_PATH", ""))
    args = parser.parse_args()

    niche = (args.niche or "").strip().lower()
    mode = (args.mode or "").strip().lower()
    topic = (args.topic or "").strip()
    custom_script = (args.custom_script or "").strip()
    voice = (args.voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    subtitles = parse_bool(args.subtitles, default=True)
    chat_id = (args.chat_id or "").strip()
    gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    telegram_bot_token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    gemini_model_override = (os.getenv("GEMINI_MODEL") or "").strip() or None
    siliconflow_api_key = (os.getenv("SILICONFLOW_API_KEY") or "").strip() or None
    hf_token = (os.getenv("HF_TOKEN") or "").strip() or None
    cf_accounts = load_cf_accounts()
    bgm_raw = (args.bgm_path or "").strip()
    bgm_path = Path(bgm_raw).resolve() if bgm_raw else None

    try:
        target_minutes = int(round(float(str(args.target_minutes or "8").strip())))
    except ValueError:
        target_minutes = 8
    target_minutes = max(8, min(10, target_minutes))

    if niche not in VALID_NICHES:
        raise ValueError(f"Invalid NICHE '{niche}'. This engine supports strictly: {', '.join(VALID_NICHES)}")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid MODE '{mode}'. Must be one of: {', '.join(VALID_MODES)}")
    if mode == "custom_script" and not custom_script:
        if topic and len(topic.split()) > 20:
            custom_script = topic
        else:
            raise ValueError("MODE='custom_script' requires CUSTOM_SCRIPT text (or full script in TOPIC).")
    if mode == "auto" and not topic:
        raise ValueError("TOPIC is required when MODE='auto'.")
    if not topic:
        topic = "Custom Long-Form Video"
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY environment variable is required.")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    return Config(
        niche=niche,
        mode=mode,
        target_minutes=target_minutes,
        topic=topic,
        custom_script=custom_script,
        voice=voice,
        subtitles=subtitles,
        chat_id=chat_id,
        gemini_api_key=gemini_api_key,
        telegram_bot_token=telegram_bot_token,
        output_dir=output_dir,
        cf_accounts=cf_accounts,
        siliconflow_api_key=siliconflow_api_key,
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
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    return float(run_cmd(cmd, label=f"ffprobe {path.name}").stdout.strip())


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


def compute_long_targets(target_minutes: int) -> Dict[str, int]:
    """Hit ~150 WPM and strictly 10 unique images per minute (~1 image every 6 seconds)."""
    presets = {
        8: (5, 4, 4, 1200),   # 20 blocks x 4 imgs = 80 images (~6.0s/img)
        9: (6, 5, 3, 1350),   # 30 blocks x 3 imgs = 90 images (~6.0s/img)
        10: (5, 5, 4, 1500),  # 25 blocks x 4 imgs = 100 images (~6.0s/img)
    }
    num_chapters, blocks_per_chapter, beats_per_block, target_words = presets.get(target_minutes, presets[8])
    total_blocks = num_chapters * blocks_per_chapter
    words_per_block = int(round(target_words / total_blocks))
    return {
        "minutes": target_minutes,
        "target_words": target_words,
        "num_chapters": num_chapters,
        "blocks_per_chapter": blocks_per_chapter,
        "total_blocks": total_blocks,
        "beats_per_block": beats_per_block,
        "words_per_block": words_per_block,
        "min_wpb": max(34, words_per_block - 6),
        "max_wpb": words_per_block + 6,
        "est_images": total_blocks * beats_per_block,
    }


def normalize_visual_prompt(
    raw: str,
    style_lock: str,
    color_palette: str = "",
    emotion: str = "",
    max_len: int = 1500,
) -> str:
    prompt = clean_text(raw).replace('"', "").replace("`", "")
    parts = [prompt]
    if emotion and emotion.lower() not in prompt.lower():
        parts.append(f"mood: {emotion}")
    if color_palette and color_palette.lower()[:12] not in prompt.lower():
        parts.append(f"lighting and palette: {color_palette}")
    style_snippet = style_lock.split(",")[0].strip().lower()
    if style_snippet not in prompt.lower():
        parts.append(style_lock)
    parts.append(ASPECT_PHRASE)
    parts.append(f"ultra-detailed cinematic realism, sharp focus, no logo, {NO_TEXT_SUFFIX}")
    full = ", ".join(p for p in parts if p)
    if len(full) > max_len:
        tail = f", {style_lock}, {ASPECT_PHRASE}, sharp focus, no logo, {NO_TEXT_SUFFIX}"
        allowed_head = max(200, max_len - len(tail))
        head = prompt[:allowed_head].rsplit(" ", 1)[0].rstrip(",.;:")
        full = f"{head}{tail}"
    return full


def normalize_camera_motions(raw_motions: List[str], beat_count: int, prev_motion: str = "") -> List[str]:
    valid = set(KEN_BURNS_EFFECTS)
    result: List[str] = []
    last = prev_motion
    rot_idx = 0
    for i in range(beat_count):
        candidate = clean_text(raw_motions[i]).lower() if i < len(raw_motions) else ""
        if candidate not in valid or candidate == last:
            for step in range(len(KEN_BURNS_EFFECTS)):
                pick = KEN_BURNS_EFFECTS[(rot_idx + step) % len(KEN_BURNS_EFFECTS)]
                if pick != last:
                    candidate = pick
                    rot_idx = (rot_idx + step + 1) % len(KEN_BURNS_EFFECTS)
                    break
        result.append(candidate)
        last = candidate
    return result


def enforce_exact_beats(prompts: List[str], narration: str, target_beats: int = 4) -> List[str]:
    cleaned: List[str] = []
    seen: Set[str] = set()
    for p in prompts:
        cp = clean_text(p)
        if cp and cp.lower() not in seen:
            cleaned.append(cp)
            seen.add(cp.lower())

    if len(cleaned) > target_beats:
        return cleaned[:target_beats]

    angle_variants = [
        "dramatic wide establishing view emphasizing scale and contrast",
        "tight macro close-up spotlighting the central visual metaphor",
        "high-angle analytical composition revealing the full cause-and-effect layout",
        "low-angle dynamic perspective with intense rim lighting and depth",
    ]
    base = cleaned[-1] if cleaned else f"literal cinematic visualization of: {narration[:220]}"
    i = 0
    while len(cleaned) < target_beats:
        cleaned.append(f"{base}, {angle_variants[i % len(angle_variants)]}")
        i += 1
    return cleaned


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
        data = json.loads(cleaned[start : end + 1])
        if isinstance(data, dict):
            return data
    raise ValueError("No valid JSON object found in Gemini response.")


def split_custom_script_into_blocks(script_text: str, words_per_block: int = 44) -> List[str]:
    """Split a custom script verbatim into ~17s narration blocks (~4 beats = ~4.3s/image)."""
    min_words = max(24, words_per_block - 14)
    max_words = words_per_block + 10

    paragraphs = [clean_text(p) for p in re.split(r"\n+", script_text.strip()) if clean_text(p)]
    sentences: List[str] = []
    for p in paragraphs:
        sentences.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip())
    if not sentences:
        sentences = [clean_text(script_text)]

    blocks: List[str] = []
    current_words: List[str] = []

    for sent in sentences:
        sw = sent.split()
        if len(sw) > max_words:
            if len(current_words) >= min_words:
                blocks.append(" ".join(current_words))
                current_words = []
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
            for clause in clauses:
                cw = clause.split()
                if current_words and len(current_words) + len(cw) > max_words:
                    blocks.append(" ".join(current_words))
                    current_words = []
                if len(cw) > max_words:
                    for i in range(0, len(cw), words_per_block):
                        chunk = cw[i : i + words_per_block]
                        if current_words:
                            blocks.append(" ".join(current_words))
                            current_words = []
                        blocks.append(" ".join(chunk))
                else:
                    current_words.extend(cw)
            continue

        if current_words and len(current_words) + len(sw) > max_words:
            blocks.append(" ".join(current_words))
            current_words = list(sw)
        else:
            current_words.extend(sw)
            if len(current_words) >= words_per_block:
                blocks.append(" ".join(current_words))
                current_words = []

    if current_words:
        if blocks and len(current_words) < min_words // 2 and len(blocks[-1].split()) + len(current_words) <= max_words + 8:
            blocks[-1] = f"{blocks[-1]} {' '.join(current_words)}"
        else:
            blocks.append(" ".join(current_words))

    return [b for b in blocks if clean_text(b)]


# ---------------------------------------------------------------------------
# Step A: Gemini Long-Form Scripting & Literal Meaning-Driven Visuals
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
        try:
            discovered = []
            for model_info in genai.list_models():
                methods = getattr(model_info, "supported_generation_methods", []) or []
                if "generateContent" in methods:
                    name = getattr(model_info, "name", "").replace("models/", "")
                    if name and name not in candidates:
                        discovered.append(name)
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

    def generate_json(self, system_prompt: str, user_prompt: str, temperature: float = 0.78) -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        for model_name in self._candidate_model_names():
            generation_config: Dict[str, Any] = {
                "temperature": temperature,
                "response_mime_type": "application/json",
            }
            for attempt in range(1, 4):
                try:
                    model = (
                        self._active_model
                        if self._active_model_name == model_name and self._active_model is not None
                        else genai.GenerativeModel(model_name=model_name, system_instruction=system_prompt)
                    )
                    response = model.generate_content(user_prompt, generation_config=generation_config)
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
                    if any(k in msg for k in ("not found", "404", "not supported", "deprecated", "invalid argument", "permission denied")):
                        log.warning("Gemini model '%s' unavailable (%s); trying fallback...", model_name, exc)
                        self._active_model_name = None
                        self._active_model = None
                        break
                    if "response_mime_type" in msg or "mime" in msg:
                        generation_config.pop("response_mime_type", None)
                    wait_s = (6 if "429" in msg or "quota" in msg or "rate" in msg else 2) * attempt
                    log.warning("Gemini '%s' attempt %d/3 failed (%s). Retrying in %ds...", model_name, attempt, exc, wait_s)
                    time.sleep(wait_s)
        raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


def build_video_plan(cfg: Config) -> VideoPlan:
    log.info("Step A: Planning literal, meaning-driven 16:9 script & visuals with Gemini...")
    niche_cfg = STYLE_LOCK[cfg.niche]
    style_desc = niche_cfg["style"]
    client = GeminiClient(cfg.gemini_api_key, cfg.gemini_model_override)

    system_prompt = (
        "You are an elite YouTube documentary director, retention strategist, and visual storyteller. "
        "STRICT REQUIREMENT: Output strictly in English and return ONLY valid JSON with zero extra commentary. "
        f"Niche: {niche_cfg['label']} ({niche_cfg['description']}). "
        f"Tone: {niche_cfg['tone']}. "
        f"Visual STYLE_LOCK: {style_desc}. "
        f"LITERAL VISUAL RULE: {niche_cfg['visual_rule']} "
        f"STRICTLY FORBIDDEN GENERIC FILLER (NEVER write these): {niche_cfg['forbidden']}. "
        "Every single image prompt MUST literally illustrate the EXACT sentence/concept/number spoken at that exact moment, "
        "written as a vivid self-contained 16:9 film frame describing: "
        "(1) exact concrete subject & action/metaphor, (2) emotion/tension/micro-expression or data contrast, "
        "(3) detailed environment/background, (4) specific lighting, shadows, and color palette, "
        "(5) camera framing (macro close-up, wide establishing shot, over-the-shoulder, low-angle, high-angle). "
        "NEVER depict dollar bills with printed text, dashboards/screens with numbers or labels, "
        "charts with axis text, or random crypto coins unless the topic is specifically about cryptocurrency. "
        f"{NO_TEXT_SUFFIX}."
    )

    if cfg.mode == "custom_script":
        plan = _build_custom_script_plan(cfg, client, system_prompt)
        beats_per_block = 3
    else:
        targets = compute_long_targets(cfg.target_minutes)
        beats_per_block = targets["beats_per_block"]
        plan = _build_auto_long_plan(cfg, client, system_prompt, targets)

    prev_motion = ""
    for idx, block in enumerate(plan.blocks, start=1):
        block.index = idx
        block.narration = clean_text(block.narration)
        block.emotion = clean_text(block.emotion) or "focused tension"
        block.color_palette = clean_text(block.color_palette)
        raw_beats = enforce_exact_beats(block.image_prompts, block.narration, target_beats=beats_per_block)
        block.image_prompts = [
            normalize_visual_prompt(p, style_desc, color_palette=block.color_palette, emotion=block.emotion)
            for p in raw_beats
        ]
        block.camera_motion = normalize_camera_motions(
            block.camera_motion, len(block.image_prompts), prev_motion=prev_motion
        )
        prev_motion = block.camera_motion[-1]

    # Ensure strictly 3 distinct high-CTR 16:9 thumbnail prompts
    raw_thumbs = [clean_text(t) for t in plan.thumbnail_prompts if clean_text(t)]
    thumb_defaults = [
        f"High-contrast dramatic split comparison visualizing the core conflict of '{plan.title}', glowing rim light, zero text",
        f"Extreme close-up bold symbolic metaphor for '{plan.title}', intense amber-gold vs deep obsidian lighting, zero text",
        f"Sweeping cinematic wide focal visual illustrating the shocking climax of '{plan.title}', stark contrast, zero text",
    ]
    while len(raw_thumbs) < 3:
        raw_thumbs.append(thumb_defaults[len(raw_thumbs) % len(thumb_defaults)])
    plan.thumbnail_prompts = [normalize_visual_prompt(t, style_desc) for t in raw_thumbs[:3]]

    total_words = sum(len(b.narration.split()) for b in plan.blocks)
    total_images = sum(len(b.image_prompts) for b in plan.blocks)
    est_min = total_words / float(WORDS_PER_MINUTE)
    log.info(
        "Step A complete: '%s' | %d blocks | %d words (~%.2f min @ %d WPM) | %d unique scene images | 3 thumbnails",
        plan.title, len(plan.blocks), total_words, est_min, WORDS_PER_MINUTE, total_images,
    )
    return plan


def _build_auto_long_plan(
    cfg: Config,
    client: GeminiClient,
    system_prompt: str,
    targets: Dict[str, int],
) -> VideoPlan:
    log.info(
        "  Target: %d min | ~%d words | %d chapters x %d blocks = %d blocks | %d unique images (~4.3-4.7s/img)",
        targets["minutes"], targets["target_words"],
        targets["num_chapters"], targets["blocks_per_chapter"],
        targets["total_blocks"], targets["est_images"],
    )

    outline_prompt = f"""Plan an ultra-engaging {targets['minutes']}-minute 16:9 YouTube documentary (~{targets['target_words']} words at ~150 WPM) on:
"{cfg.topic}"

Requirements:
- Design EXACTLY {targets['num_chapters']} tightly structured chapters:
  * Chapter 1 opens with a shocking, curiosity-driven Hook (first 15 seconds must lock attention).
  * Middle chapters escalate stakes with sharp stories, concrete examples, mechanisms, and pattern interrupts every ~60-90 seconds.
  * Final chapter delivers a powerful payoff, crisp takeaway, and natural outro/CTA.
- Each chapter expands into {targets['blocks_per_chapter']} narration blocks (~{targets['min_wpb']}-{targets['max_wpb']} words each), totaling ~{targets['total_blocks']} blocks (~{targets['target_words']} words).
- Provide 3 COMPLETELY DIFFERENT high-CTR 16:9 YouTube thumbnail prompts (literal visual drama, zero generic filler, zero text).

Return EXACTLY this JSON schema:
{{
  "title": "High-CTR curiosity-driven title under 72 chars",
  "description": "SEO-optimized 3-4 sentence English description with relevant hashtags",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "thumbnail_prompts": ["concept 1", "concept 2", "concept 3"],
  "chapters": [
    {{
      "number": 1,
      "title": "Chapter title",
      "summary": "2 sentences describing exact facts, concepts, or stories covered",
      "target_blocks": {targets['blocks_per_chapter']}
    }}
  ]
}}"""

    outline = client.generate_json(system_prompt, outline_prompt, temperature=0.75)
    chapters = outline.get("chapters") or []
    if len(chapters) < 2:
        raise ValueError(f"Gemini returned too few chapters ({len(chapters)}).")

    title = clean_text(outline.get("title") or cfg.topic[:70])
    description = clean_text(outline.get("description") or f"Deep breakdown of {cfg.topic}.")
    tags = [clean_text(t) for t in (outline.get("tags") or []) if clean_text(t)]
    thumb_prompts = list(outline.get("thumbnail_prompts") or [])

    all_blocks: List[NarrationBlock] = []
    recap = "Video just beginning. Deliver an explosive hook immediately."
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
        is_final = (batch_start + batch_size) >= len(chapters)
        pacing_note = (
            "FINAL BATCH: deliver the climax, core takeaway, and smooth outro with a natural subscribe CTA."
            if is_final
            else "Include a crisp pattern interrupt or rhetorical re-hook to maintain peak retention into the next chapter."
        )

        batch_prompt = f"""Write narration blocks for the {targets['minutes']}-minute 16:9 YouTube video "{title}" (topic: "{cfg.topic}").

Previous narrative context:
{recap}

Write these chapters now ({expected_blocks} blocks total, ~{expected_words} words for this batch):
{batch_desc}

STRICT REQUIREMENTS:
- Each block MUST be {targets['min_wpb']} to {targets['max_wpb']} spoken English words (~17-19 seconds aloud) so total runtime hits ~{targets['minutes']} minutes (~{targets['target_words']} words).
- No markdown headers, no stage directions, no "[Narrator]" tags inside "narration".
- {pacing_note}
- EVERY block MUST include:
  * "emotion": exact emotional beat (e.g., "urgent realization", "cold analytical tension", "dawning dread").
  * "color_palette": specific lighting and color palette matching the niche & emotion.
  * "camera_motion": EXACTLY {targets['beats_per_block']} alternating strings from ["zoom_in", "zoom_out", "pan_left", "pan_right"].
  * "image_prompts": EXACTLY {targets['beats_per_block']} LITERAL, sequential 16:9 visual descriptions mapped evenly in order across the spoken narration (~6 seconds per image).
    ZERO generic filler! Every single frame must visually depict the exact concept, metric, or emotional beat spoken right then.

Return EXACTLY this JSON schema:
{{
  "recap_for_next_batch": "1-2 sentences summarizing the final thought for smooth continuity",
  "blocks": [
    {{
      "chapter": "Chapter title",
      "narration": "Exact spoken English text ({targets['min_wpb']}-{targets['max_wpb']} words)...",
      "emotion": "urgent realization",
      "color_palette": "obsidian navy shadows, glowing emerald data highlights, warm gold rim light",
      "camera_motion": ["zoom_in", "pan_right", "zoom_out"],
      "image_prompts": [
        "Beat 1 literal frame matching opening of this block...",
        "Beat 2 literal frame matching middle of this block...",
        "Beat 3 literal frame matching end of this block..."
      ]
    }}
  ]
}}"""

        log.info(
            "  Generating script batch %d-%d of %d chapters (~%d blocks)...",
            batch_start + 1, min(batch_start + batch_size, len(chapters)), len(chapters), expected_blocks,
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

    return VideoPlan(title=title, description=description, tags=tags, thumbnail_prompts=thumb_prompts, blocks=all_blocks)


def _build_custom_script_plan(
    cfg: Config,
    client: GeminiClient,
    system_prompt: str,
) -> VideoPlan:
    raw_blocks = split_custom_script_into_blocks(cfg.custom_script, words_per_block=45)
    log.info("Custom script split verbatim into %d narration blocks (~%d images, ~6s/img).", len(raw_blocks), len(raw_blocks) * 3)

    title = cfg.topic[:72] if cfg.topic and len(cfg.topic) <= 72 else "Deep-Dive Explainer"
    description = ""
    tags: List[str] = []
    thumb_prompts: List[str] = []
    all_blocks: List[NarrationBlock] = []

    chunk_size = 8
    for start in range(0, len(raw_blocks), chunk_size):
        chunk = raw_blocks[start : start + chunk_size]
        numbered = "\n".join(f"{start + i + 1}. {text}" for i, text in enumerate(chunk))
        include_meta = start == 0
        meta_schema = (
            '  "title": "High-CTR YouTube title under 72 chars",\n'
            '  "description": "3-4 sentence SEO description with hashtags",\n'
            '  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6"],\n'
            '  "thumbnail_prompts": ["thumb 1", "thumb 2", "thumb 3"],\n'
            if include_meta else ""
        )

        prompt = f"""Direct literal, high-retention 16:9 visuals for a custom voiceover script. Do NOT rewrite the narration.
For EACH numbered block below, return:
- "emotion": exact emotional beat
- "color_palette": lighting & color palette matching the niche and emotion
- "camera_motion": EXACTLY 3 alternating motions from ["zoom_in", "zoom_out", "pan_left", "pan_right"]
- "image_prompts": EXACTLY 3 LITERAL sequential visual descriptions mapped phrase-by-phrase across that block's exact narration (~6s/image, ZERO generic filler!).
{"Also include title, description, tags, and 3 DISTINCT high-CTR 16:9 thumbnail prompts." if include_meta else ""}

Blocks:
{numbered}

Return EXACTLY this JSON schema:
{{
{meta_schema}  "visual_blocks": [
    {{
      "number": {start + 1},
      "emotion": "cold analytical tension",
      "color_palette": "dark navy obsidian, emerald green glow, warm gold rim light",
      "camera_motion": ["zoom_in", "pan_right", "zoom_out"],
      "image_prompts": ["Beat 1...", "Beat 2...", "Beat 3..."]
    }}
  ]
}}"""

        data = client.generate_json(system_prompt, prompt, temperature=0.72)
        if include_meta:
            title = clean_text(data.get("title") or title)
            description = clean_text(data.get("description") or "")
            tags = [clean_text(t) for t in (data.get("tags") or []) if clean_text(t)]
            thumb_prompts = list(data.get("thumbnail_prompts") or [])

        visual_map: Dict[int, Dict[str, Any]] = {}
        for vb in data.get("visual_blocks") or []:
            try:
                visual_map[int(vb.get("number", -1))] = vb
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

    return VideoPlan(title=title, description=description, tags=tags, thumbnail_prompts=thumb_prompts, blocks=all_blocks)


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


async def _synthesize_block_async(text: str, voice: str, audio_path: Path) -> List[Tuple[float, float, str]]:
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
                w_text = clean_text(chunk.get("text", ""))
                if w_text:
                    word_timings.append((offset_sec, offset_sec + dur_sec, w_text))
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
    return word_timings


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
    log.info("Step B: Synthesizing Edge-TTS voiceover (%s) for %d blocks...", cfg.voice, len(plan.blocks))
    audio_dir.mkdir(parents=True, exist_ok=True)

    for block in plan.blocks:
        audio_path = audio_dir / f"block_{block.index:04d}.mp3"
        last_err: Optional[Exception] = None
        for attempt in range(1, 5):
            try:
                word_timings = asyncio.run(_synthesize_block_async(block.narration, cfg.voice, audio_path))
                if not audio_path.exists() or audio_path.stat().st_size < 500:
                    raise RuntimeError("Generated MP3 audio file is empty or too small.")
                dur = measure_audio_duration(audio_path)
                block.audio_path = audio_path
                block.duration = dur
                block.word_timings = word_timings or fallback_word_timings(block.narration, dur)
                break
            except Exception as exc:
                last_err = exc
                wait_s = 2 * attempt
                log.warning("  Edge-TTS block %d attempt %d/4 failed (%s). Retrying in %ds...", block.index, attempt, exc, wait_s)
                time.sleep(wait_s)
        else:
            raise RuntimeError(f"Edge-TTS failed permanently on block {block.index}: {last_err}")

        if block.index % 8 == 0 or block.index == len(plan.blocks):
            log.info("  Synthesized %d/%d blocks (last: %.2fs)", block.index, len(plan.blocks), block.duration)

    total_dur = sum(b.duration for b in plan.blocks)
    log.info("Step B complete: %.1fs (%.2f min) total voiceover.", total_dur, total_dur / 60.0)


def group_word_timings_into_cues(blocks: List[NarrationBlock]) -> List[Dict[str, Any]]:
    max_words = 6
    max_chars = 44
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
                        (global_offset + max(0.0, ws), global_offset + min(seg_len, max(ws + 0.05, we)), wt)
                        for ws, we, wt in phrase
                    ]
                    cues.append({"start": start_t, "end": end_t, "text": text, "words": global_words})
            phrase = []

        for w_start, w_end, w_text in words:
            if not w_text:
                continue
            projected = len(" ".join([p[2] for p in phrase] + [w_text]))
            gap = (w_start - phrase[-1][1]) if phrase else 0.0
            if phrase and (len(phrase) >= max_words or projected > max_chars or gap > max_gap):
                flush()
            phrase.append((w_start, w_end, w_text))
            if w_text.endswith((".", "!", "?", ";", ":")):
                flush()

        flush()
        global_offset += seg_len

    cleaned: List[Dict[str, Any]] = []
    for cue in cues:
        start_t = cue["start"]
        end_t = max(start_t + 0.12, cue["end"])
        if cleaned and start_t < cleaned[-1]["end"]:
            prev = cleaned[-1]
            prev["end"] = max(prev["start"] + 0.08, start_t - 0.01)
        cleaned.append({"start": start_t, "end": end_t, "text": cue["text"], "words": cue["words"]})
    return cleaned


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def write_srt_and_ass(cues: List[Dict[str, Any]], srt_path: Path, ass_path: Path) -> None:
    """Write standard .srt and crisp 1280x720 word-highlight pop .ass subtitles."""
    srt_lines = [
        f"{idx}\n{format_srt_timestamp(c['start'])} --> {format_srt_timestamp(c['end'])}\n{c['text']}\n"
        for idx, c in enumerate(cues, start=1)
    ]
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    highlight_color = r"&H0000D7FF&"  # Viral gold-yellow (#FFD700 in &HAABBGGRR&)
    base_color = r"&H00FFFFFF&"
    pop_tag = r"\fscx108\fscy108\t(0,100,\fscx100\fscy100)"

    ass_header = f"""[Script Info]
Title: Long-Form YouTube Subtitles (Dynamic Word Highlight)
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {VIDEO_WIDTH}
PlayResY: {VIDEO_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,42,&H00FFFFFF,&H0000D7FF,&H00000000,&H96000000,-1,0,0,0,100,100,0.8,0,1,4,2,2,80,80,58,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: List[str] = []
    for cue in cues:
        cue_start, cue_end = cue["start"], cue["end"]
        raw_words = cue.get("words") or []
        if not raw_words:
            display = _escape_ass_text(cue["text"])
            events.append(
                f"Dialogue: 0,{format_ass_timestamp(cue_start)},{format_ass_timestamp(cue_end)},"
                f"Default,,0,0,0,,{{{pop_tag}}}{display}"
            )
            continue

        n_words = len(raw_words)
        for active_idx, (w_start, _, _) in enumerate(raw_words):
            ev_start = cue_start if active_idx == 0 else max(cue_start, w_start)
            ev_end = (
                min(cue_end, max(ev_start + 0.04, raw_words[active_idx + 1][0]))
                if active_idx < n_words - 1
                else max(ev_start + 0.04, cue_end)
            )
            if ev_end <= ev_start:
                continue
            parts = []
            for j, (_, _, wt) in enumerate(raw_words):
                shown = _escape_ass_text(wt)
                if j == active_idx:
                    parts.append(f"{{\\c{highlight_color}{pop_tag}}}{shown}{{\\c{base_color}\\fscx100\\fscy100}}")
                else:
                    parts.append(f"{{\\c{base_color}\\fscx100\\fscy100}}{shown}")
            events.append(
                f"Dialogue: 0,{format_ass_timestamp(ev_start)},{format_ass_timestamp(ev_end)},"
                f"Default,,0,0,0,,{' '.join(parts)}"
            )

    ass_path.write_text(ass_header + "\n".join(events) + "\n", encoding="utf-8")
    log.info("Wrote %d phrase cues (%d word-highlight ASS events) -> %s & %s", len(cues), len(events), srt_path.name, ass_path.name)


# ---------------------------------------------------------------------------
# Step C: Reliable 4-Provider Free Image Generation Chain
#   1. Cloudflare Workers AI (single account, cf_exhausted flag on 429/4006)
#   2. SiliconFlow (black-forest-labs/FLUX.1-schnell, 1024x576)
#   3. Hugging Face Inference (FLUX.1-schnell)
#   4. Pollinations.ai (Keyless final fallback, flux/turbo, nologo=true)
# ---------------------------------------------------------------------------


def _verify_and_save_image(raw_bytes: bytes, out_path: Path) -> None:
    if not raw_bytes or len(raw_bytes) <= MIN_VALID_IMAGE_BYTES:
        raise ValueError(f"Image payload too small ({len(raw_bytes) if raw_bytes else 0} bytes)")
    with Image.open(BytesIO(raw_bytes)) as img:
        img.verify()
    with Image.open(BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        fitted = ImageOps.fit(rgb, (VIDEO_WIDTH, VIDEO_HEIGHT), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        fitted.save(out_path, format="JPEG", quality=92, optimize=True)


def _simplify_prompt(prompt: str, style_lock: str) -> str:
    parts = [p.strip() for p in clean_text(prompt).split(",") if p.strip()]
    head = ", ".join(parts[:3])[:300]
    style_short = ", ".join(s.strip() for s in style_lock.split(",")[:3])
    return f"{head}, {style_short}, widescreen 16:9, ultra detailed, {NO_TEXT_SUFFIX}"


def _is_cf_exhausted_response(status_code: int, body_text: str) -> bool:
    if status_code == 429:
        return True
    lower = body_text.lower()
    return ("4006" in lower) or ("daily free allocation" in lower) or ("neuron" in lower and "limit" in lower)


class ImageProviderChain:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.style_lock = STYLE_LOCK[cfg.niche]["style"]
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(IMAGE_MAX_WORKERS)
        self._last_req_ts = 0.0
        self._last_poll_ts = 0.0
        self.exhausted_cf_indices: Set[int] = set()
        self._cf_cursor = 0
        self.siliconflow_dead = False
        self.hf_dead = False
        self.hf_first_error_logged = False
        self.stats: Dict[str, int] = {"cf": 0, "siliconflow": 0, "hf": 0, "poll": 0, "failed": 0}
        self.cf_account_stats: Dict[str, int] = {a.label: 0 for a in cfg.cf_accounts}

    def _pace_request(self) -> None:
        """Enforce polite 2.5s delay between outbound image requests to prevent 429/503 bursts."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_req_ts
            wait_for = IMAGE_REQUEST_DELAY_SEC - elapsed if self._last_req_ts > 0 else 0.0
            if wait_for > 0:
                self._last_req_ts = now + wait_for
            else:
                self._last_req_ts = now
        if wait_for > 0:
            time.sleep(wait_for)

    def _next_cf_candidates(self) -> List[int]:
        with self._lock:
            n = len(self.cfg.cf_accounts)
            if n == 0:
                return []
            start = self._cf_cursor % n
            self._cf_cursor = (self._cf_cursor + 1) % n
            return [
                (start + offset) % n
                for offset in range(n)
                if ((start + offset) % n) not in self.exhausted_cf_indices
            ]

    def _mark_cf_exhausted(self, idx: int, reason: str) -> None:
        with self._lock:
            if idx not in self.exhausted_cf_indices:
                self.exhausted_cf_indices.add(idx)
                acc = self.cfg.cf_accounts[idx]
                remaining = len(self.cfg.cf_accounts) - len(self.exhausted_cf_indices)
                log.warning(
                    "  [SWITCH] %s exhausted (%s). Marked exhausted; %d CF account(s) remaining.",
                    acc.label, reason, remaining,
                )

    def _record_success(self, provider: str, cf_label: Optional[str] = None) -> None:
        with self._lock:
            self.stats[provider] = self.stats.get(provider, 0) + 1
            if cf_label:
                self.cf_account_stats[cf_label] = self.cf_account_stats.get(cf_label, 0) + 1

    # --- Provider 1: Cloudflare Workers AI (3 rotating accounts, instant 429/4006 failover) ---
    def _try_cloudflare(self, prompt: str, label: str) -> Optional[Tuple[bytes, str]]:
        candidates = self._next_cf_candidates()
        for acc_idx in candidates:
            with self._lock:
                if acc_idx in self.exhausted_cf_indices:
                    continue
            acc = self.cfg.cf_accounts[acc_idx]
            url = f"https://api.cloudflare.com/client/v4/accounts/{acc.account_id}/ai/run/{CF_FLUX_MODEL}"
            headers = {
                "Authorization": f"Bearer {acc.api_token}",
                "Content-Type": "application/json",
            }
            for attempt in (1, 2):
                use_prompt = prompt if attempt == 1 else _simplify_prompt(prompt, self.style_lock)
                self._pace_request()
                try:
                    resp = requests.post(
                        url,
                        headers=headers,
                        json={"prompt": use_prompt[:1800], "steps": 4},
                        timeout=CF_REQUEST_TIMEOUT,
                    )
                    if _is_cf_exhausted_response(resp.status_code, resp.text):
                        snippet = resp.text[:220].replace("\n", " ").strip()
                        self._mark_cf_exhausted(acc_idx, f"HTTP {resp.status_code}: {snippet}")
                        break  # Immediately switch to next CF account — zero wasted retries!
                    if resp.status_code != 200:
                        snippet = resp.text[:220].replace("\n", " ").strip()
                        raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")
                    data = resp.json()
                    if not data.get("success"):
                        err_text = json.dumps(data.get("errors", []))
                        if _is_cf_exhausted_response(200, err_text):
                            self._mark_cf_exhausted(acc_idx, f"API error: {err_text[:200]}")
                            break
                        raise RuntimeError(f"API error: {err_text[:220]}")
                    b64_img = (data.get("result") or {}).get("image")
                    if not b64_img:
                        raise RuntimeError("Missing result.image base64 payload")
                    raw = base64.b64decode(b64_img)
                    if len(raw) <= MIN_VALID_IMAGE_BYTES:
                        raise ValueError(f"Tiny payload ({len(raw)} bytes)")
                    return raw, acc.label
                except Exception as exc:
                    log.warning("  [%s] %s attempt %d/2 failed -> %s: %s", label, acc.label, attempt, type(exc).__name__, exc)
                    if attempt == 1:
                        time.sleep(2.0)
        return None

    # --- Provider 2: SiliconFlow (FLUX.1-schnell 1024x576, 3s/6s/10s backoff) ---
    def _try_siliconflow(self, prompt: str, label: str) -> Optional[bytes]:
        if not self.cfg.siliconflow_api_key or self.siliconflow_dead:
            return None
        headers = {
            "Authorization": f"Bearer {self.cfg.siliconflow_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        max_attempts = 1 + len(SILICONFLOW_BACKOFFS)
        for attempt in range(max_attempts):
            use_prompt = prompt if attempt == 0 else _simplify_prompt(prompt, self.style_lock)
            self._pace_request()
            try:
                payload = {
                    "model": SILICONFLOW_MODEL,
                    "prompt": use_prompt[:1800],
                    "image_size": f"{AI_IMG_WIDTH}x{AI_IMG_HEIGHT}",
                }
                resp = requests.post(SILICONFLOW_URL, headers=headers, json=payload, timeout=SILICONFLOW_TIMEOUT)
                if resp.status_code in (401, 402, 403):
                    snippet = resp.text[:220].replace("\n", " ").strip()
                    with self._lock:
                        self.siliconflow_dead = True
                    log.warning("  [SWITCH] SiliconFlow disabled for run (HTTP %d): %s", resp.status_code, snippet)
                    return None
                if resp.status_code != 200:
                    snippet = resp.text[:220].replace("\n", " ").strip()
                    raise RuntimeError(f"HTTP {resp.status_code}: {snippet}")
                data = resp.json()
                images = data.get("images") or []
                img_url = images[0].get("url") if images else None
                if not img_url:
                    raise RuntimeError(f"Missing images[0].url in response: {str(data)[:220]}")
                img_resp = requests.get(img_url, timeout=30)
                ctype = img_resp.headers.get("Content-Type", "").lower()
                if img_resp.status_code != 200 or len(img_resp.content) <= MIN_VALID_IMAGE_BYTES:
                    raise RuntimeError(f"Image download HTTP {img_resp.status_code} (len={len(img_resp.content)}, ctype={ctype})")
                return img_resp.content
            except Exception as exc:
                log.warning(
                    "  [%s] SiliconFlow attempt %d/%d failed -> %s: %s",
                    label, attempt + 1, max_attempts, type(exc).__name__, exc,
                )
                if attempt < len(SILICONFLOW_BACKOFFS):
                    wait_s = SILICONFLOW_BACKOFFS[attempt]
                    log.info("  [%s] SiliconFlow backing off %ds...", label, wait_s)
                    time.sleep(wait_s)
        return None

    # --- Provider 3: Hugging Face Router Inference (FLUX.1-schnell) ---
    def _try_huggingface(self, prompt: str, label: str) -> Optional[bytes]:
        if not self.cfg.hf_token or self.hf_dead:
            return None
        headers = {
            "Authorization": f"Bearer {self.cfg.hf_token}",
            "Content-Type": "application/json",
            "Accept": "image/png, image/jpeg, */*",
        }
        for attempt in (1, 2):
            use_prompt = prompt if attempt == 1 else _simplify_prompt(prompt, self.style_lock)
            payload_params = {
                "inputs": use_prompt[:1800],
                "parameters": {"width": AI_IMG_WIDTH, "height": AI_IMG_HEIGHT, "num_inference_steps": 4},
            }
            payload_min = {"inputs": use_prompt[:1800]}
            self._pace_request()
            try:
                last_err = "unknown Hugging Face error"
                for payload in (payload_params, payload_min):
                    resp = requests.post(HF_ROUTER_URL, headers=headers, json=payload, timeout=HF_TIMEOUT)
                    ctype = resp.headers.get("Content-Type", "").lower()
                    if resp.status_code == 200 and ctype.startswith("image/") and len(resp.content) > MIN_VALID_IMAGE_BYTES:
                        return resp.content
                    snippet = resp.text[:300].replace("\n", " ").strip()
                    last_err = f"HTTP {resp.status_code} (ctype='{ctype}'): {snippet}"
                    with self._lock:
                        if not self.hf_first_error_logged:
                            self.hf_first_error_logged = True
                            log.error("  [HF FIRST ERROR] %s -> %s", HF_ROUTER_URL, last_err)
                    if resp.status_code in (401, 403):
                        with self._lock:
                            self.hf_dead = True
                        log.warning("  [SWITCH] HuggingFace disabled for run (HTTP %d): %s", resp.status_code, snippet)
                        return None
                    if resp.status_code in (400, 422) and payload is payload_params:
                        continue
                    raise RuntimeError(last_err)
                raise RuntimeError(last_err)
            except Exception as exc:
                with self._lock:
                    if not self.hf_first_error_logged:
                        self.hf_first_error_logged = True
                        log.error("  [HF FIRST ERROR] %s -> %s: %s", HF_ROUTER_URL, type(exc).__name__, exc)
                log.warning("  [%s] HuggingFace attempt %d/2 failed -> %s: %s", label, attempt, type(exc).__name__, exc)
                if attempt == 1:
                    time.sleep(2.0)
        return None

    # --- Provider 4: Pollinations.ai (STRICT HTTP 200 ONLY + 45s cooldown last resort) ---
    def _try_pollinations(self, prompt: str, label: str) -> Optional[bytes]:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; YTLongEngine/2.2)", "Accept": "image/*"}
        models = ("flux", "turbo")
        for attempt in range(POLLINATIONS_MAX_RETRIES):
            model = models[attempt % len(models)]
            use_prompt = prompt if attempt == 0 else _simplify_prompt(prompt, self.style_lock)
            encoded = urllib.parse.quote(use_prompt[:900], safe="")
            url = (
                f"{POLLINATIONS_BASE_URL}{encoded}"
                f"?nologo=true&model={model}&width={AI_IMG_WIDTH}&height={AI_IMG_HEIGHT}"
            )
            # Enforce strict 45s cooldown between Pollinations requests (last resort only)
            with self._lock:
                if self._last_poll_ts > 0:
                    elapsed = time.monotonic() - self._last_poll_ts
                    poll_wait = max(0.0, POLLINATIONS_COOLDOWN_SEC - elapsed)
                else:
                    poll_wait = 0.0
            if poll_wait > 0:
                log.info(
                    "  [%s] Waiting %.1fs Pollinations cooldown (1 free image / 45s limit)...",
                    label, poll_wait,
                )
                time.sleep(poll_wait)

            self._pace_request()
            with self._lock:
                self._last_poll_ts = time.monotonic()

            try:
                resp = requests.get(url, headers=headers, timeout=POLLINATIONS_TIMEOUT)
                ctype = resp.headers.get("Content-Type", "").lower()

                # CRITICAL: NEVER accept HTTP 503 or ANY non-200 status (Pollinations serves a
                # literal "Free limit reached" JPEG banner with HTTP 503!).
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"REJECTED non-200 HTTP {resp.status_code} (ctype='{ctype}', len={len(resp.content)}) "
                        "— refusing rate-limit banner image"
                    )
                if not ctype.startswith("image/"):
                    snippet = resp.text[:220].replace("\n", " ").strip()
                    raise RuntimeError(f"HTTP 200 non-image Content-Type='{ctype}': {snippet}")
                if len(resp.content) <= MIN_VALID_IMAGE_BYTES:
                    raise RuntimeError(f"HTTP 200 image payload too small ({len(resp.content)} bytes)")

                with Image.open(BytesIO(resp.content)) as test_img:
                    test_img.verify()
                return resp.content
            except Exception as exc:
                log.warning(
                    "  [%s] Pollinations(%s) attempt %d/%d FAILED -> %s: %s",
                    label, model, attempt + 1, POLLINATIONS_MAX_RETRIES, type(exc).__name__, exc,
                )
        return None

    def fetch_and_save(self, prompt: str, out_path: Path, label: str) -> str:
        with self._sem:
            # 1. Cloudflare Workers AI (3 rotating accounts)
            cf_result = self._try_cloudflare(prompt, label)
            if cf_result is not None:
                raw, cf_label = cf_result
                try:
                    _verify_and_save_image(raw, out_path)
                    self._record_success("cf", cf_label=cf_label)
                    return f"cf:{cf_label}"
                except Exception as exc:
                    log.warning("  [%s] Invalid image bytes from %s: %s", label, cf_label, exc)

            # 2. SiliconFlow
            sf_raw = self._try_siliconflow(prompt, label)
            if sf_raw is not None:
                try:
                    _verify_and_save_image(sf_raw, out_path)
                    self._record_success("siliconflow")
                    return "siliconflow"
                except Exception as exc:
                    log.warning("  [%s] Invalid image bytes from SiliconFlow: %s", label, exc)

            # 3. Hugging Face Inference
            hf_raw = self._try_huggingface(prompt, label)
            if hf_raw is not None:
                try:
                    _verify_and_save_image(hf_raw, out_path)
                    self._record_success("hf")
                    return "hf"
                except Exception as exc:
                    log.warning("  [%s] Invalid image bytes from HuggingFace: %s", label, exc)

            # 4. Pollinations.ai (keyless final fallback)
            poll_raw = self._try_pollinations(prompt, label)
            if poll_raw is not None:
                try:
                    _verify_and_save_image(poll_raw, out_path)
                    self._record_success("poll")
                    return "poll"
                except Exception as exc:
                    log.warning("  [%s] Invalid image bytes from Pollinations: %s", label, exc)

            with self._lock:
                self.stats["failed"] += 1
            raise RuntimeError(f"Image [{label}] failed across ALL 4 providers (CF, SiliconFlow, HF, Pollinations).")


def generate_all_images(cfg: Config, plan: VideoPlan, images_dir: Path, thumbs_dir: Path) -> List[Path]:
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

    chain = ImageProviderChain(cfg)
    log.info(
        "Step C: Generating %d images (%d scene beats + %d thumbnails) at %dx%d (rendered %dx%d) | "
        "CF accounts=%d | SiliconFlow=%s | HF=%s | Pollinations=enabled | workers=%d | delay=%.1fs",
        len(tasks), len(tasks) - len(thumb_paths), len(thumb_paths),
        AI_IMG_WIDTH, AI_IMG_HEIGHT, VIDEO_WIDTH, VIDEO_HEIGHT,
        len(cfg.cf_accounts), bool(cfg.siliconflow_api_key), bool(cfg.hf_token),
        IMAGE_MAX_WORKERS, IMAGE_REQUEST_DELAY_SEC,
    )

    failures: List[str] = []
    done = 0

    with ThreadPoolExecutor(max_workers=IMAGE_MAX_WORKERS) as pool:
        future_map = {
            pool.submit(chain.fetch_and_save, prompt, out_path, label): label
            for label, prompt, out_path in tasks
        }
        for fut in as_completed(future_map):
            label = future_map[fut]
            done += 1
            try:
                used = fut.result()
                if done % 10 == 0 or done == len(tasks):
                    s = chain.stats
                    log.info(
                        "  Images %d/%d (last=%s) | cf=%d, siliconflow=%d, hf=%d, poll=%d, failed=%d",
                        done, len(tasks), used, s["cf"], s["siliconflow"], s["hf"], s["poll"], s["failed"],
                    )
            except Exception as exc:
                failures.append(f"{label}: {exc}")
                log.error("  Image FAILED permanently: %s -> %s", label, exc)

    s = chain.stats
    cf_detail = ", ".join(f"{k}={v}" for k, v in chain.cf_account_stats.items()) or "none"
    log.info(
        "Step C summary: total=%d | cf=%d (%s) | siliconflow=%d | hf=%d | poll=%d | failed=%d",
        len(tasks), s["cf"], cf_detail, s["siliconflow"], s["hf"], s["poll"], s["failed"],
    )

    if failures:
        raise RuntimeError(
            f"{len(failures)}/{len(tasks)} images failed across all 4 providers "
            f"(first error: {failures[0]}). Refusing to insert blank gradient frames."
        )
    return thumb_paths


# ---------------------------------------------------------------------------
# Step D: FFmpeg Assembly, Ken Burns, BGM, SFX, 1s Outro Fade & ASS Subtitles
# ---------------------------------------------------------------------------


def _build_ken_burns_expr(effect: str, frames: int, is_hook: bool = False) -> str:
    denom = max(frames, 1)
    up_w = int(VIDEO_WIDTH * 1.40)
    up_h = int(VIDEO_HEIGHT * 1.40)
    up_w += up_w % 2
    up_h += up_h % 2

    zoom_delta = 0.20 if is_hook else 0.14
    pan_zoom = 1.20 if is_hook else 1.14
    ease_out = f"(1-(1-on/{denom})*(1-on/{denom}))"

    if effect == "zoom_in":
        z = f"1+{zoom_delta:.2f}*{ease_out}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif effect == "zoom_out":
        z = f"{1.0 + zoom_delta:.2f}-{zoom_delta:.2f}*on/{denom}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif effect == "pan_right":
        z = f"{pan_zoom:.2f}"
        x = f"(iw-iw/zoom)*{ease_out}"
        y = "ih/2-(ih/zoom/2)"
    else:  # pan_left
        z = f"{pan_zoom:.2f}"
        x = f"(iw-iw/zoom)*(1-{ease_out})"
        y = "ih/2-(ih/zoom/2)"

    return (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={FPS},"
        f"setsar=1,format=yuv420p"
    )


def _distribute_frames(total_frames: int, n_images: int) -> List[int]:
    base, rem = divmod(total_frames, n_images)
    return [base + (1 if i < rem else 0) for i in range(n_images)]


def prepare_ambient_bgm(cfg: Config, work_dir: Path) -> Path:
    script_dir = Path(__file__).resolve().parent
    for cand in (cfg.bgm_path, script_dir / "bgm.mp3", script_dir / "assets" / "bgm.mp3"):
        if cand and cand.is_file() and cand.stat().st_size > 1024:
            log.info("  Using background music asset: %s", cand.name)
            return cand

    bgm_out = work_dir / "bgm_ambient.wav"
    freqs = STYLE_LOCK[cfg.niche]["bgm_chords"]
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for f in freqs:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={f}:sample_rate=44100:duration=30"])
    mix_inputs = "".join(f"[{i}:a]" for i in range(len(freqs)))
    fc = (
        f"{mix_inputs}amix=inputs={len(freqs)}:duration=shortest:normalize=0,"
        "lowpass=f=680,highpass=f=45,"
        "tremolo=f=0.16:d=0.35,"
        "aformat=channel_layouts=stereo,"
        "aecho=0.8:0.88:70|110:0.25|0.18,"
        "volume=0.55[bgm]"
    )
    cmd.extend(["-filter_complex", fc, "-map", "[bgm]", "-ar", "44100", "-ac", "2", str(bgm_out)])
    run_cmd(cmd, label="ffmpeg synthesize ambient bgm")
    log.info("  Synthesized ambient BGM drone (%s, 30s loop)", cfg.niche)
    return bgm_out


def prepare_sfx_assets(work_dir: Path) -> Tuple[Path, Path]:
    boom_path = work_dir / "sfx_boom.wav"
    whoosh_path = work_dir / "sfx_whoosh.wav"

    try:
        run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi",
                "-i", "aevalsrc=0.92*exp(-4.2*t)*sin(2*PI*(38*t+26*(1-exp(-9*t))/9)):s=44100:d=0.9",
                "-af", "lowpass=f=185,aformat=channel_layouts=stereo,afade=t=in:st=0:d=0.008,afade=t=out:st=0.58:d=0.32",
                "-ar", "44100", "-ac", "2", str(boom_path),
            ],
            label="ffmpeg synthesize sfx boom",
        )
    except Exception:
        run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "sine=frequency=50:sample_rate=44100:duration=0.9",
                "-f", "lavfi", "-i", "sine=frequency=96:sample_rate=44100:duration=0.28",
                "-filter_complex",
                "[0:a]afade=t=in:st=0:d=0.01,afade=t=out:st=0.1:d=0.8[sub];"
                "[1:a]volume=0.55,afade=t=out:st=0.02:d=0.26[punch];"
                "[sub][punch]amix=inputs=2:duration=first:normalize=0,lowpass=f=190,aformat=channel_layouts=stereo[out]",
                "-map", "[out]", "-ar", "44100", "-ac", "2", str(boom_path),
            ],
            label="ffmpeg synthesize sfx boom fallback",
        )

    run_cmd(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.72:sample_rate=44100:duration=0.45",
            "-af",
            "bandpass=f=900:width_type=h:w=1400,aformat=channel_layouts=stereo,"
            "afade=t=in:st=0:d=0.16:curve=esin,afade=t=out:st=0.16:d=0.29:curve=esin,volume=0.88",
            "-ar", "44100", "-ac", "2", str(whoosh_path),
        ],
        label="ffmpeg synthesize sfx whoosh",
    )
    return boom_path, whoosh_path


def build_sfx_track(
    work_dir: Path,
    total_duration: float,
    boom_times: List[float],
    whoosh_times: List[float],
) -> Path:
    boom_path, whoosh_path = prepare_sfx_assets(work_dir)
    sfx_out = work_dir / "sfx_track.wav"

    clean_booms: List[float] = []
    for t in sorted(boom_times):
        if 0.0 <= t < max(0.0, total_duration - 0.5):
            if not clean_booms or (t - clean_booms[-1]) >= 8.0:
                clean_booms.append(t)
        if len(clean_booms) >= 16:
            break

    clean_whooshes: List[float] = []
    for t in sorted(whoosh_times):
        if 0.6 <= t < max(0.6, total_duration - 0.5):
            if any(abs(t - b) < 1.2 for b in clean_booms):
                continue
            if not clean_whooshes or (t - clean_whooshes[-1]) >= 5.0:
                clean_whooshes.append(t)
        if len(clean_whooshes) >= 24:
            break

    events: List[Tuple[str, float, Path]] = (
        [("boom", t, boom_path) for t in clean_booms]
        + [("whoosh", t, whoosh_path) for t in clean_whooshes]
    )

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={total_duration:.4f}",
    ]
    filter_parts: List[str] = []
    mix_labels = ["[0:a]"]
    for idx, (kind, ts, path) in enumerate(events, start=1):
        cmd.extend(["-i", str(path)])
        delay_ms = max(0, int(round(ts * 1000)))
        gain = 1.0 if kind == "boom" else 0.72
        if delay_ms > 0:
            filter_parts.append(f"[{idx}:a]volume={gain:.2f},adelay={delay_ms}|{delay_ms}[s{idx}]")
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

    cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[sfxout]", "-t", f"{total_duration:.4f}", "-ar", "44100", "-ac", "2", str(sfx_out)])
    run_cmd(cmd, label="ffmpeg build sfx track")
    log.info("  Built SFX track: %d boom(s), %d whoosh(es) at vol=%.2f", len(clean_booms), len(clean_whooshes), SFX_VOLUME)
    return sfx_out


def assemble_video(
    cfg: Config,
    plan: VideoPlan,
    segments_dir: Path,
    final_video_path: Path,
    srt_path: Path,
    ass_path: Path,
) -> float:
    log.info("Step D: Assembling 16:9 Ken Burns segments (%dx%d @ %dfps)...", VIDEO_WIDTH, VIDEO_HEIGHT, FPS)
    segments_dir.mkdir(parents=True, exist_ok=True)
    global_img_idx = 0
    timeline_cursor = 0.0
    boom_times: List[float] = [0.0]  # Hook boom right at 0.0s
    whoosh_times: List[float] = []
    prev_chapter = ""

    for block in plan.blocks:
        if not block.audio_path or not block.image_paths:
            raise RuntimeError(f"Block {block.index} missing audio or images.")

        total_frames = max(len(block.image_paths) * 15, int(round(block.duration * FPS)))
        frame_allocs = _distribute_frames(total_frames, len(block.image_paths))
        seg_duration = total_frames / float(FPS)

        if block.index > 1:
            if (block.chapter and block.chapter != prev_chapter) or (block.index % 4 == 1):
                boom_times.append(timeline_cursor)
            else:
                whoosh_times.append(timeline_cursor)
        prev_chapter = block.chapter

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        filter_parts: List[str] = []
        concat_inputs: List[str] = []
        clip_cursor = timeline_cursor

        for idx, (img_path, n_frames) in enumerate(zip(block.image_paths, frame_allocs)):
            cmd.extend(["-i", str(img_path)])
            effect = (
                block.camera_motion[idx]
                if idx < len(block.camera_motion) and block.camera_motion[idx] in KEN_BURNS_EFFECTS
                else KEN_BURNS_EFFECTS[global_img_idx % len(KEN_BURNS_EFFECTS)]
            )
            kb = _build_ken_burns_expr(effect, n_frames, is_hook=(clip_cursor < 4.5))
            filter_parts.append(f"[{idx}:v]{kb}[v{idx}]")
            concat_inputs.append(f"[v{idx}]")
            clip_cursor += n_frames / float(FPS)
            global_img_idx += 1

        audio_idx = len(block.image_paths)
        cmd.extend(["-i", str(block.audio_path)])

        grade = "eq=contrast=1.06:saturation=1.08:brightness=-0.01,vignette=PI/4.8,noise=alls=6:allf=t+u"
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(block.image_paths)}:v=1:a=0,{grade}[vout]")
        filter_parts.append(f"[{audio_idx}:a]aresample=44100,aformat=channel_layouts=stereo,apad[aout]")

        seg_path = segments_dir / f"seg_{block.index:04d}.mp4"
        cmd.extend([
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]", "-map", "[aout]",
            "-t", f"{seg_duration:.4f}",
            "-r", str(FPS),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            str(seg_path),
        ])
        run_cmd(cmd, label=f"ffmpeg segment block {block.index}")
        block.segment_path = seg_path
        block.segment_duration = probe_duration(seg_path)
        timeline_cursor += block.segment_duration

        if block.index % 8 == 0 or block.index == len(plan.blocks):
            log.info("  Rendered %d/%d video segments", block.index, len(plan.blocks))

    concat_list = segments_dir / "concat_list.txt"
    concat_lines = [
        f"file '{str(b.segment_path.resolve()).replace(chr(92), '/').replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
        for b in plan.blocks
    ]
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    merged_path = segments_dir / "merged.mp4"
    run_cmd(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", "-movflags", "+faststart", str(merged_path),
        ],
        label="ffmpeg concat segments",
    )

    merged_dur = probe_duration(merged_path)
    bgm_path = prepare_ambient_bgm(cfg, segments_dir.parent)
    sfx_path = build_sfx_track(segments_dir.parent, merged_dur, boom_times, whoosh_times)
    bgm_fade_out = max(0.0, merged_dur - BGM_FADE_OUT_SEC)
    master_fade_out = max(0.0, merged_dur - MASTER_AUDIO_FADE_OUT_SEC)

    # Voiceover (100%) + Ambient BGM (14%) + Procedural SFX (22%) + 1s smooth master outro fade-out
    audio_mix_filter = (
        f"[1:a]aresample=44100,aformat=channel_layouts=stereo,"
        f"atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS,"
        f"volume={BGM_VOLUME:.2f},"
        f"afade=t=in:st=0:d={BGM_FADE_IN_SEC:.1f},"
        f"afade=t=out:st={bgm_fade_out:.3f}:d={BGM_FADE_OUT_SEC:.1f}[bgm];"
        f"[2:a]aresample=44100,aformat=channel_layouts=stereo,"
        f"atrim=0:{merged_dur:.4f},asetpts=PTS-STARTPTS[sfx];"
        f"[0:a][bgm][sfx]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95,afade=t=out:st={master_fade_out:.3f}:d={MASTER_AUDIO_FADE_OUT_SEC:.1f}[aout]"
    )

    cues = group_word_timings_into_cues(plan.blocks)
    write_srt_and_ass(cues, srt_path, ass_path)

    if cfg.subtitles and cues:
        log.info("Burning word-highlight ASS subtitles + mixing BGM/SFX + 1s outro fade-out...")
        sub_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(merged_path),
            "-stream_loop", "-1", "-i", str(bgm_path),
            "-i", str(sfx_path),
            "-filter_complex", f"[0:v]ass={ass_path.name}[vout];{audio_mix_filter}",
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(final_video_path),
        ]
        try:
            run_cmd(sub_cmd, cwd=ass_path.parent, label="ffmpeg burn ass subtitles + audio mix")
        except Exception as exc:
            log.warning("ASS subtitle burn failed (%s); falling back to FFmpeg SRT filter...", exc)
            force_style = (
                "FontName=DejaVu Sans,FontSize=15,Bold=1,PrimaryColour=&H00FFFFFF,"
                "OutlineColour=&H00000000,BackColour=&H96000000,BorderStyle=1,"
                "Outline=2,Shadow=1,Alignment=2,MarginV=24"
            )
            srt_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(merged_path),
                "-stream_loop", "-1", "-i", str(bgm_path),
                "-i", str(sfx_path),
                "-filter_complex", f"[0:v]subtitles={srt_path.name}:force_style='{force_style}'[vout];{audio_mix_filter}",
                "-map", "[vout]", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                "-shortest", "-movflags", "+faststart", str(final_video_path),
            ]
            run_cmd(srt_cmd, cwd=srt_path.parent, label="ffmpeg burn srt subtitles + audio mix")
    else:
        log.info("Mixing BGM/SFX + 1s outro fade-out (stream-copy video)...")
        run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(merged_path),
                "-stream_loop", "-1", "-i", str(bgm_path),
                "-i", str(sfx_path),
                "-filter_complex", audio_mix_filter,
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                "-shortest", "-movflags", "+faststart", str(final_video_path),
            ],
            label="ffmpeg mix bgm + sfx",
        )

    final_duration = probe_duration(final_video_path)
    size_mb = final_video_path.stat().st_size / (1024 * 1024)
    log.info("Step D complete: %s | %.1fs (%.2f min) | %.2f MB", final_video_path.name, final_duration, final_duration / 60.0, size_mb)
    return final_duration


# ---------------------------------------------------------------------------
# Step E: Telegram Delivery Safety (< 47 MB Auto-Compression + Fallback)
# ---------------------------------------------------------------------------


def _github_run_url() -> Optional[str]:
    server, repo, run_id = os.getenv("GITHUB_SERVER_URL"), os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_RUN_ID")
    if server and repo and run_id:
        return f"{server}/{repo}/actions/runs/{run_id}"
    return None


def compress_for_telegram(video_path: Path, duration_sec: float, work_dir: Path) -> Path:
    """Fast second-pass compression bringing final_video.mp4 safely below 47 MB."""
    orig_mb = video_path.stat().st_size / (1024 * 1024)
    out_path = work_dir / "final_video_tg.mp4"
    dur = max(10.0, duration_sec)
    audio_kbps = 96 if dur >= 540 else 112
    total_kbps = (TELEGRAM_TARGET_MB * 8192.0) / dur
    video_kbps = max(240, int(total_kbps - audio_kbps - 24))

    for attempt, factor in enumerate((1.0, 0.78), start=1):
        v_kbps = max(200, int(video_kbps * factor))
        maxrate = int(v_kbps * 1.25)
        bufsize = int(v_kbps * 2.0)
        log.info(
            "  Compressing for Telegram (pass %d): %.1f MB -> target <%.0f MB (video=%dkbps, audio=%dkbps)...",
            attempt, orig_mb, TELEGRAM_MAX_MB, v_kbps, audio_kbps,
        )
        run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_path),
                "-c:v", "libx264", "-preset", "fast",
                "-b:v", f"{v_kbps}k", "-maxrate", f"{maxrate}k", "-bufsize", f"{bufsize}k",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", f"{audio_kbps}k", "-ar", "44100", "-ac", "2",
                "-movflags", "+faststart",
                str(out_path),
            ],
            label=f"ffmpeg compress for telegram pass {attempt}",
        )
        new_mb = out_path.stat().st_size / (1024 * 1024)
        log.info("  Compressed size: %.2f MB", new_mb)
        if new_mb <= TELEGRAM_MAX_MB:
            return out_path
    return out_path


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
            if files:
                for val in files.values():
                    if isinstance(val, tuple) and hasattr(val[1], "seek"):
                        val[1].seek(0)
                    elif hasattr(val, "seek"):
                        val.seek(0)
            log.info("  Telegram %s attempt %d/%d (timeout=%s)...", method, attempt, total_attempts, timeout)
            resp = requests.post(url, data=data, files=files, timeout=timeout)
            body_preview = resp.text[:400].replace("\n", " ").strip()
            payload = resp.json() if resp.headers.get("Content-Type", "").lower().startswith("application/json") else {}
            if resp.status_code == 200 and payload.get("ok"):
                log.info("  Telegram %s OK (HTTP %d): %s", method, resp.status_code, body_preview)
                return payload
            raise RuntimeError(f"HTTP {resp.status_code}: {body_preview}")
        except Exception as exc:
            last_err = exc
            log.warning("  Telegram %s attempt %d/%d FAILED -> %s: %s", method, attempt, total_attempts, type(exc).__name__, exc)
            if attempt < total_attempts:
                time.sleep(TELEGRAM_RETRY_PAUSE_SEC)

    raise RuntimeError(f"Telegram {method} failed after {total_attempts} attempts: {last_err}")


def _send_video_safe(
    cfg: Config,
    video_path: Path,
    duration_sec: float,
    caption: str,
    thumb_path: Optional[Path],
    work_dir: Path,
) -> bool:
    data = {
        "chat_id": cfg.chat_id,
        "caption": caption[:1000],
        "supports_streaming": "true",
        "width": str(VIDEO_WIDTH),
        "height": str(VIDEO_HEIGHT),
        "duration": str(int(round(duration_sec))),
    }
    handles = []
    try:
        vf = open(video_path, "rb")
        handles.append(vf)
        files: Dict[str, Any] = {"video": (video_path.name, vf, "video/mp4")}
        if thumb_path and thumb_path.exists():
            tg_thumb = work_dir / "tg_thumb.jpg"
            try:
                with Image.open(thumb_path) as im:
                    im.thumbnail((320, 320))
                    im.convert("RGB").save(tg_thumb, format="JPEG", quality=82)
                tf = open(tg_thumb, "rb")
                handles.append(tf)
                files["thumbnail"] = ("thumbnail.jpg", tf, "image/jpeg")
            except Exception:
                pass
        _tg_post(cfg.telegram_bot_token, "sendVideo", data, files=files, timeout=TELEGRAM_TIMEOUT)
        return True
    except Exception as exc:
        log.warning("sendVideo failed for %s (%s). Falling back to sendDocument...", video_path.name, exc)
    finally:
        for fh in handles:
            fh.close()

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
        log.error("sendDocument fallback failed (%s). Video remains safely saved as GitHub Artifact.", doc_exc)
        return False


def deliver_to_telegram(
    cfg: Config,
    plan: VideoPlan,
    thumb_paths: List[Path],
    final_video_path: Path,
    duration_sec: float,
    work_dir: Path,
) -> None:
    if not cfg.telegram_bot_token or not cfg.chat_id:
        log.warning("Step E skipped: TELEGRAM_BOT_TOKEN or CHAT_ID not set.")
        return

    log.info("Step E: Preparing Telegram delivery to chat %s...", cfg.chat_id)
    run_url = _github_run_url()
    orig_mb = final_video_path.stat().st_size / (1024 * 1024)
    total_images = sum(len(b.image_prompts) for b in plan.blocks)
    tags_str = " ".join(f"#{re.sub(r'[^A-Za-z0-9_]', '', t)}" for t in plan.tags[:10] if t.strip())

    summary_lines = [
        f"🎬 {plan.title}",
        "",
        f"Niche: {cfg.niche} | Format: 16:9 Long-Form ({VIDEO_WIDTH}x{VIDEO_HEIGHT})",
        f"Duration: {duration_sec / 60.0:.2f} min ({duration_sec:.0f}s) | Master Size: {orig_mb:.1f} MB",
        f"Blocks: {len(plan.blocks)} | Unique Images: {total_images} | Subtitles: {cfg.subtitles}",
        "",
        plan.description[:450] if plan.description else "",
    ]
    if tags_str:
        summary_lines.extend(["", tags_str])
    if run_url:
        summary_lines.extend(["", f"Full master artifact: {run_url}"])
    summary_text = "\n".join(summary_lines).strip()[:4000]

    try:
        _tg_post(cfg.telegram_bot_token, "sendMessage", {"chat_id": cfg.chat_id, "text": summary_text})
    except Exception as exc:
        log.error("Telegram summary message failed (%s). Continuing...", exc)

    existing_thumbs = [p for p in thumb_paths if p.exists()]
    if existing_thumbs:
        try:
            media, files_dict, handles = [], {}, []
            try:
                for idx, tp in enumerate(existing_thumbs, start=1):
                    key = f"thumb_{idx}"
                    fh = open(tp, "rb")
                    handles.append(fh)
                    files_dict[key] = (tp.name, fh, "image/jpeg")
                    item: Dict[str, Any] = {"type": "photo", "media": f"attach://{key}"}
                    if idx == 1:
                        item["caption"] = f"3 Thumbnail Variants — {plan.title[:160]}"
                    media.append(item)
                _tg_post(cfg.telegram_bot_token, "sendMediaGroup", {"chat_id": cfg.chat_id, "media": json.dumps(media)}, files=files_dict)
            finally:
                for fh in handles:
                    fh.close()
        except Exception as exc:
            log.warning("sendMediaGroup failed (%s); falling back to sendPhoto...", exc)
            for idx, tp in enumerate(existing_thumbs, start=1):
                try:
                    with open(tp, "rb") as fh:
                        _tg_post(
                            cfg.telegram_bot_token,
                            "sendPhoto",
                            {"chat_id": cfg.chat_id, "caption": f"Thumbnail #{idx} — {plan.title[:160]}"},
                            files={"photo": (tp.name, fh, "image/jpeg")},
                        )
                except Exception as p_exc:
                    log.error("sendPhoto thumbnail #%d failed: %s", idx, p_exc)

    try:
        upload_path = final_video_path
        caption = f"🎬 {plan.title[:180]}"
        if orig_mb > TELEGRAM_MAX_MB:
            log.info("final_video.mp4 is %.2f MB (>%.0f MB Telegram limit). Auto-compressing...", orig_mb, TELEGRAM_MAX_MB)
            upload_path = compress_for_telegram(final_video_path, duration_sec, work_dir)
            comp_mb = upload_path.stat().st_size / (1024 * 1024)
            caption += f"\n(Compressed {comp_mb:.1f} MB for Telegram; master {orig_mb:.1f} MB saved in GitHub Artifacts)"
        if upload_path.stat().st_size > 49.5 * 1024 * 1024:
            note = (
                f"Video remained >50 MB after compression ({upload_path.stat().st_size / (1024*1024):.1f} MB)."
                + (f"\nDownload full master here:\n{run_url}" if run_url else "")
            )
            _tg_post(cfg.telegram_bot_token, "sendMessage", {"chat_id": cfg.chat_id, "text": note})
        else:
            _send_video_safe(cfg, upload_path, duration_sec, caption, existing_thumbs[0] if existing_thumbs else None, work_dir)
        log.info("Step E complete.")
    except Exception as exc:
        log.error("Step E video delivery failed (%s). Workflow completes cleanly (master saved in Artifacts).", exc)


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
        "format": "long_16x9",
        "resolution": f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "target_minutes": cfg.target_minutes,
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
        f"FORMAT: long 16:9 ({VIDEO_WIDTH}x{VIDEO_HEIGHT})\n"
        f"TARGET MINUTES: {cfg.target_minutes}\n"
        f"DURATION: {duration_sec:.1f}s ({duration_sec / 60.0:.2f} min)\n"
    )
    (cfg.output_dir / "metadata.txt").write_text(meta_text, encoding="utf-8")


def main() -> int:
    t0 = time.monotonic()
    cfg = load_config()
    check_ffmpeg()

    log.info("=" * 72)
    log.info("Long-Form YouTube Video Generation Engine (16:9 Locked)")
    log.info(
        "NICHE=%s | MODE=%s | TARGET=%dm | RES=%dx%d | SUBTITLES=%s | CF_ACCOUNTS=%d",
        cfg.niche, cfg.mode, cfg.target_minutes, VIDEO_WIDTH, VIDEO_HEIGHT,
        cfg.subtitles, len(cfg.cf_accounts),
    )
    log.info("=" * 72)

    work_dir = cfg.output_dir / "_work"
    audio_dir = work_dir / "audio"
    images_dir = work_dir / "images"
    segments_dir = work_dir / "segments"
    thumbs_dir = cfg.output_dir / "thumbnails"
    final_video_path = cfg.output_dir / "final_video.mp4"
    srt_path = cfg.output_dir / "subtitles.srt"
    ass_path = cfg.output_dir / "subtitles.ass"

    plan = build_video_plan(cfg)
    save_plan_artifacts(cfg, plan, 0.0, final_video_path)

    generate_voiceovers(cfg, plan, audio_dir)
    thumb_paths = generate_all_images(cfg, plan, images_dir, thumbs_dir)
    final_duration = assemble_video(cfg, plan, segments_dir, final_video_path, srt_path, ass_path)
    save_plan_artifacts(cfg, plan, final_duration, final_video_path)
    deliver_to_telegram(cfg, plan, thumb_paths, final_video_path, final_duration, work_dir)

    elapsed = time.monotonic() - t0
    log.info("=" * 72)
    log.info("ALL DONE in %.1fs (%.2f min) -> %s", elapsed, elapsed / 60.0, final_video_path)
    log.info("=" * 72)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as fatal_exc:
        log.exception("Fatal error: %s", fatal_exc)
        sys.exit(1)
