"""
flow_sync.py
Auto-syncs finalized Google Flow media downloads into Resrise Studio's
draft_media/<account>/ folders and updates swarm_queue.json atomically.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "scripts" else SCRIPT_DIR
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

load_dotenv(PROJECT_DIR / ".env")

from prepare_instagram_media import process_image_for_instagram
from core.media_lock import compute_sha256, is_media_used, record_media_hash

QUEUE_PATH = PROJECT_DIR / "swarm_queue.json"
STATE_PATH = PROJECT_DIR / "data" / "flow_sync_state.json"
DRAFT_MEDIA_DIR = PROJECT_DIR / "draft_media"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov"}
PARTIAL_EXTS = {".crdownload", ".tmp", ".part"}
MIN_FILE_BYTES = 40_000

ACCOUNTS = ["brand_alpha", "brand_beta", "creator_primary", "resrise", "creator_secondary"]
ACCOUNT_HINTS = {
    "avanya": "brand_alpha",
    "maira": "brand_beta",
    "creator_primary": "creator_primary",
    "creator_secondary": "creator_secondary",
    "gagan": "creator_primary",
    "resrise": "resrise",
}

_SYNC_LOCK = threading.RLock()


def get_watch_dirs() -> list[Path]:
    dirs: list[Path] = [PROJECT_DIR / "downloads"]
    custom = os.getenv("FLOW_DOWNLOAD_DIR", "").strip()
    if custom:
        dirs.append(Path(custom))
    user_dl = Path.home() / "Downloads"
    if user_dl not in dirs:
        dirs.append(user_dl)
    return dirs


def _file_sig(p: Path) -> str:
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}"


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    # First-run baseline: mark pre-existing files in user Downloads as already seen
    # so only newly finalized Flow downloads are imported.
    seen: list[str] = []
    user_dl = Path.home() / "Downloads"
    if user_dl.exists():
        for f in user_dl.iterdir():
            if f.is_file() and f.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS):
                try:
                    seen.append(_file_sig(f))
                except OSError:
                    pass
    state = {"seen": seen, "last_sync": None}
    _save_state(state)
    return state


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(f".json.tmp.{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def _load_queue() -> list[dict]:
    if QUEUE_PATH.exists():
        try:
            return json.loads(QUEUE_PATH.read_text(encoding="utf-8-sig"))
        except Exception:
            return []
    return []


def _save_queue_atomic(queue: list[dict]) -> None:
    tmp = QUEUE_PATH.with_suffix(f".json.tmp.{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(queue, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, QUEUE_PATH)


def infer_account_from_name(filename: str) -> str | None:
    low = filename.lower()
    for hint, acc in ACCOUNT_HINTS.items():
        if hint in low:
            return acc
    return None


def _match_pending_draft(queue: list[dict], is_video: bool, account_hint: str | None) -> dict | None:
    for item in queue:
        if item.get("status") != "PENDING_APPROVAL":
            continue
        if item.get("media_paths"):
            continue
        if account_hint and item.get("account") != account_hint:
            continue
        fmt = (item.get("format") or "").lower()
        item_is_reel = "reel" in fmt or "video" in fmt
        if is_video and item_is_reel:
            return item
        if not is_video and not item_is_reel:
            return item
    # Fallback: any PENDING_APPROVAL item without media matching account_hint
    for item in queue:
        if item.get("status") == "PENDING_APPROVAL" and not item.get("media_paths"):
            if not account_hint or item.get("account") == account_hint:
                return item
    return None


def sync_flow_downloads(watch_dirs: list[Path] | None = None, default_account: str = "brand_beta") -> list[dict]:
    """
    Scans watch directories for newly downloaded Google Flow images/videos,
    strips watermarks on images, saves into draft_media/<account>/, and
    attaches them to awaiting PENDING_APPROVAL drafts in swarm_queue.json.
    """
    with _SYNC_LOCK:
        state = _load_state()
        seen = set(state.get("seen", []))
        dirs = watch_dirs if watch_dirs is not None else get_watch_dirs()
        candidates: list[Path] = []

        for d in dirs:
            if not d.exists() or not d.is_dir():
                continue
            for f in sorted(d.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0):
                if not f.is_file():
                    continue
                ext = f.suffix.lower()
                if ext in PARTIAL_EXTS or ext not in (IMAGE_EXTS | VIDEO_EXTS):
                    continue
                try:
                    if f.stat().st_size < MIN_FILE_BYTES:
                        continue
                    sig = _file_sig(f)
                except OSError:
                    continue
                if sig in seen:
                    continue
                candidates.append(f)

        if not candidates:
            return []

        queue = _load_queue()
        synced: list[dict] = []

        for src in candidates:
            used, reason = is_media_used(str(src), queue=queue)
            if used:
                seen.add(_file_sig(src))
                continue
            ext = src.suffix.lower()
            is_video = ext in VIDEO_EXTS
            hint = infer_account_from_name(src.name)
            draft = _match_pending_draft(queue, is_video=is_video, account_hint=hint)
            account = (draft.get("account") if draft else None) or hint or default_account

            dest_dir = DRAFT_MEDIA_DIR / account
            dest_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in src.stem)[:40]

            if is_video:
                dest_path = dest_dir / f"flow_{ts}_{stem}{ext}"
                shutil.copy2(str(src), str(dest_path))
            else:
                dest_path = dest_dir / f"flow_{ts}_{stem}.jpg"
                try:
                    process_image_for_instagram(str(src), str(dest_path))
                except Exception:
                    shutil.copy2(str(src), str(dest_path))

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            created_new = False
            if draft is not None:
                draft["media_paths"] = [str(dest_path)]
                draft["media_files"] = [str(dest_path)]
                draft["flow_synced_at"] = now_str
                if is_video:
                    draft["format"] = "Reel (9:16)"
                    draft["is_trial_reel"] = True
                draft_id = str(draft["id"])
                fmt = draft.get("format", "Reel (9:16)" if is_video else "Carousel (4:5)")
            else:
                draft_id = uuid.uuid4().hex[:8]
                fmt = "Reel (9:16)" if is_video else "Photo (4:5)"
                new_item = {
                    "id": draft_id,
                    "account": account,
                    "status": "PENDING_APPROVAL",
                    "created_at": now_str,
                    "flow_synced_at": now_str,
                    "format": fmt,
                    "is_trial_reel": is_video,
                    "pillar": "Google Flow Studio",
                    "viral_score": 92,
                    "caption": f"New finalized Flow drop for @{account} ✨\n\nSend this to someone who needs this inspo.",
                    "media_paths": [str(dest_path)],
                    "media_files": [str(dest_path)],
                }
                queue.insert(0, new_item)
                created_new = True

            seen.add(_file_sig(src))
            synced.append({
                "draft_id": draft_id,
                "account": account,
                "media_path": str(dest_path),
                "format": fmt,
                "created_new": created_new,
                "source": str(src),
            })

        _save_queue_atomic(queue)
        state["seen"] = list(seen)[-2000:]
        state["last_sync"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _save_state(state)
        return synced


if __name__ == "__main__":
    results = sync_flow_downloads()
    print(f"Flow Sync complete: {len(results)} file(s) synced.")
    for r in results:
        print(f"  - [{r['draft_id']}] @{r['account']} ({r['format']}) -> {r['media_path']}")
