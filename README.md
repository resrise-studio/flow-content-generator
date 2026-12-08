# Flow Content Generator

![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)
![Gemini & OpenRouter](https://img.shields.io/badge/Vision%20QA-Gemini%20%2F%20OpenRouter-8E75B2?logo=googlegemini&logoColor=white)
![FFmpeg](https://img.shields.io/badge/Video-FFmpeg%20%2B%20HyperFrames-007808?logo=ffmpeg&logoColor=white)

Modular AI content generation, video reel synthesis, and automated Vision QA pipeline built with Python, Google Flow workflows, FFmpeg, `edge-tts`, and HyperFrames.

## Architecture

```mermaid
flowchart LR
    A["Prompt & Creative Brief"] --> B["Video Director
(video_director.py)"]
    B --> C["Media & Flow Sync
(flow_sync.py, video_generator.py)"]
    C --> D["Assembly & Voiceover
(video_assembler.py, FFmpeg, edge-tts)"]
    D --> E["Vision QA Gate
(openrouter_client.py, vision.py)"]
    E --> F["Publish-Ready 4:5 & 9:16 Assets"]
```

## Included Modules
- `src/flow_sync.py` — Google Flow asset & prompt synchronization
- `src/generate_media_from_prompts.py` — Batch prompt-to-media pipeline
- `src/prepare_instagram_media.py` — Aspect-ratio formatting (`4:5` / `9:16`) & staging
- `src/create_video_reel.py` & `src/core/video_*.py` — AI video direction, TTS voiceover & FFmpeg assembly
- `src/openrouter_client.py` & `src/core/vision.py` — Automated multimodal Vision QA

## Setup
```bash
cp .env.example .env
pip install -r requirements.txt
```
