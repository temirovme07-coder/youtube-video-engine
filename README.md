# Automated YouTube Video Generation Engine ($0 Cloud Build)

A fully cloud-based, zero-local-build pipeline running on **GitHub Actions** using free services:
- **Scripting & Visual Beats**: Gemini API (`google-generativeai`)
- **Voiceover & Word-Level Timing**: `edge-tts` + `mutagen`
- **Visuals & 3 Thumbnails**: Pollinations.ai (`flux` model, free URL API)
- **Motion Assembly & Dynamic Subtitles**: `ffmpeg` (smooth alternating Ken Burns effects + pixel-accurate ASS/SRT subtitles)
- **Delivery**: Telegram Bot API (`sendMediaGroup` + `sendVideo`, auto-splitting videos >48 MB) + GitHub Actions Artifacts (14-day full-resolution backup)

## Project Structure

- `generate_video.py` — End-to-end 5-step retention pipeline
- `requirements.txt` — Python dependencies
- `.github/workflows/generate_video.yml` — One-click `workflow_dispatch` runner

## Quick Setup (3 Minutes)

1. Push this folder to a GitHub repository (private or public).
2. Open **Settings → Secrets and variables → Actions → New repository secret** and add:
   - `GEMINI_API_KEY` — Free API key from Google AI Studio
   - `TELEGRAM_BOT_TOKEN` — Bot token from `@BotFather`
   - *(Optional)* `POLLINATIONS_API_KEY` — Only if you later want authenticated Pollinations throughput
3. Go to the **Actions** tab → **Generate YouTube Video** → **Run workflow**, fill in:
   - **niche**: `finance_all`, `psychology`, `stickman_history`, `shorts_fitness_3d`, or `shorts_stoic_series`
   - **mode**: `auto` or `custom_script`
   - **format**: `short` (9:16, ~45–60s) or `long` (16:9, ~8–12 min)
   - **topic**: Your topic (or paste your full script when `mode=custom_script`)
   - **voice**: Default `en-US-ChristopherNeural`
   - **subtitles**: `true` or `false`
   - **chat_id**: Your Telegram user/group/channel chat ID

## Local CLI Usage (Optional)

You can also pass inputs via environment variables or CLI flags:

```bash
GEMINI_API_KEY=... TELEGRAM_BOT_TOKEN=... python generate_video.py \
  --niche shorts_stoic_series \
  --mode auto \
  --format short \
  --topic "Marcus Aurelius on controlling anger in silence" \
  --voice en-US-ChristopherNeural \
  --subtitles true \
  --chat-id 123456789
```

## Notes

- **High-Retention Pacing**: Every narration block automatically generates **3 to 5 distinct sequential `image_prompts`**, cutting visuals every ~2.5–4 seconds with alternating Ken Burns effects (`zoom_in`, `pan_right`, `zoom_out`, `pan_left`).
- **Large Long-Form Videos**: Telegram Bot API limits uploads to 50 MB. When `final_video.mp4` exceeds 48 MB, the script losslessly splits it into `<48 MB` MP4 parts and sends them in order **plus** a link to the unsplit 1080p master in GitHub Actions Artifacts.
