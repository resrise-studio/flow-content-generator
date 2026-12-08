"""
Resrise Studio — Generate Media From Flow Prompts
=================================================
Reads PROMPT_READY entries from data/flow_prompts_queue.json, generates 2
cohesive 4:5 (1080x1350) editorial carousel images via Gemini Image API using
each persona's canonical reference sheet, saves them to draft_media/<account>/,
and ONLY THEN stages the complete draft into swarm_queue.json as PENDING_APPROVAL.

Usage:
  python scripts/generate_media_from_prompts.py --account all --count 1 --dry-run
  python scripts/generate_media_from_prompts.py --account brand_alpha --count 2
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))
load_dotenv(PROJECT_DIR / ".env")

from core.media_lock import compute_sha256, record_media_hash

FLOW_PROMPTS_PATH = PROJECT_DIR / "data" / "flow_prompts_queue.json"
QUEUE_PATH = PROJECT_DIR / "swarm_queue.json"
DRAFT_MEDIA_DIR = PROJECT_DIR / "draft_media"

PERSONA_REFS = {
    "brand_alpha": PROJECT_DIR / "references" / "avanya" / "avanya_canonical_face.jpg",
    "brand_beta": PROJECT_DIR / "references" / "maira" / "maira_canonical_face.jpg",
    "creator_primary": PROJECT_DIR / "references" / "gagan" / "gagan_character_sheet.jpg",
    "creator_secondary": PROJECT_DIR / "references" / "gagan" / "gagan_character_sheet.jpg",
}


def load_json_list(path: Path) -> list[dict]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
            return data.get("items", data.get("queue", []))
        except Exception:
            pass
    return []


def save_json_atomic(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.tmp.{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _generate_one_slide(client, ref_img, prompt_text: str, out_path: Path) -> bool:
    from google.genai import types

    contents = [ref_img, prompt_text] if ref_img is not None else [prompt_text]
    response = client.models.generate_content(
        model="models/gemini-2.5-flash-image",
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="image/jpeg"),
    )
    for part in response.candidates[0].content.parts:
        if hasattr(part, "inline_data") and part.inline_data and part.inline_data.data:
            img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
            img_4x5 = ImageOps.fit(img, (1080, 1350), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img_4x5.save(out_path, format="JPEG", quality=95)
            return True
    return False


def generate_for_account(account: str, count: int = 1, dry_run: bool = False) -> dict:
    acc = account.lstrip("@").lower()
    prompts = load_json_list(FLOW_PROMPTS_PATH)
    ready = [p for p in prompts if p.get("account") == acc and p.get("status") == "PROMPT_READY"][:count]

    if not ready:
        return {"account": acc, "generated": 0, "reason": "No PROMPT_READY entries; run 7-Day Flow Prompts first."}

    if dry_run:
        return {
            "account": acc,
            "dry_run": True,
            "would_generate_for": [p.get("id") for p in ready],
        }

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if not api_key:
        return {"account": acc, "error": "GEMINI_API_KEY missing in .env"}

    from google import genai

    client = genai.Client(api_key=api_key)
    ref_path = PERSONA_REFS.get(acc)
    ref_img = Image.open(ref_path) if (ref_path and ref_path.exists()) else None

    queue = load_json_list(QUEUE_PATH)
    staged_ids: list[str] = []
    errors: list[str] = []

    for item in ready:
        pid = item.get("id") or uuid.uuid4().hex[:8]
        base_prompt = item.get("image_prompt") or item.get("pillar") or "Editorial portrait"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slide_paths: list[str] = []

        for slide_idx, angle in enumerate(
            [
                "Vertical 4:5 editorial hero shot matching the reference character likeness and outfit.",
                "Vertical 4:5 candid lifestyle second angle in the same outfit and environment, 85mm shallow depth of field.",
            ],
            start=1,
        ):
            out_file = DRAFT_MEDIA_DIR / acc / f"flowgen_{ts}_{pid}_s{slide_idx}.jpg"
            full_prompt = f"{base_prompt}\n\nComposition: {angle}"
            try:
                ok = _generate_one_slide(client, ref_img, full_prompt, out_file)
                if ok:
                    slide_paths.append(str(out_file))
            except Exception as exc:
                errors.append(f"{pid} slide {slide_idx}: {exc}")

        if slide_paths:
            item["status"] = "MEDIA_GENERATED"
            draft = dict(item)
            draft["status"] = "PENDING_APPROVAL"
            draft["post_type"] = "carousel" if len(slide_paths) > 1 else "image"
            draft["media_paths"] = slide_paths
            draft["media_hashes"] = [h for h in (compute_sha256(p) for p in slide_paths) if h]
            queue.append(draft)
            for mp in slide_paths:
                record_media_hash(mp, acc, post_id=pid, status="PENDING_APPROVAL")
            staged_ids.append(pid)

    save_json_atomic(FLOW_PROMPTS_PATH, prompts)
    save_json_atomic(QUEUE_PATH, queue)
    return {"account": acc, "generated_drafts": len(staged_ids), "ids": staged_ids, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate media from Flow prompts and stage complete drafts")
    parser.add_argument("-a", "--account", default="all")
    parser.add_argument("--count", type=int, default=1, help="Prompts to materialize per account")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    accounts = list(PERSONA_REFS.keys()) + ["resrise"] if args.account.lower() == "all" else [args.account.lstrip("@").lower()]
    res = [generate_for_account(acc, count=args.count, dry_run=args.dry_run) for acc in accounts]
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
