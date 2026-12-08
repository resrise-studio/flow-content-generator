"""Resrise Studio - Google Veo / Gemini Video Generation Engine (Phase 3).

Provides Google Veo video generation integration via `google-genai` SDK
with robust fallback to high-fidelity simulated/preview video generation
for dry-run modes, staging, and environments without active video quota.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

# Optional project logger
try:
    from .logging import get_logger
    logger = get_logger("resrise.video_generator")
except Exception:
    import logging
    logger = logging.getLogger("resrise.video_generator")

# Video director types
from .video_director import CameraMotion, ShotSpec, ShotType, StoryboardPlan


class GenerationStatus(str, Enum):
    COMPLETED = "completed"
    PREVIEW = "preview"
    FAILED = "failed"
    PENDING = "pending"


@dataclass
class GenerationResult:
    """Result of generating a single shot video."""
    shot_index: int
    shot_type: str
    file_path: str
    status: GenerationStatus
    duration_sec: float
    resolution: str
    fps: int
    prompt: str
    camera_motion: str
    backend: str  # "google_veo" or "mock_preview"
    generation_time_sec: float = 0.0
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value if isinstance(self.status, GenerationStatus) else self.status
        return data


class VeoVideoGenerator:
    """Google Veo & Gemini Video Generation Client with High-Fidelity Preview Fallback."""

    DEFAULT_MODEL = "veo-2.0-generate-001"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dry_run: bool = False,
    ):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model or self.DEFAULT_MODEL
        self.dry_run = dry_run
        self._genai_client = None

    def _get_genai_client(self):
        """Lazy initialization of google-genai client."""
        if self._genai_client is None:
            if not self.api_key:
                raise ValueError("No GEMINI_API_KEY available for live video generation.")
            from google import genai
            self._genai_client = genai.Client(api_key=self.api_key)
        return self._genai_client

    def generate_shot_video(
        self,
        shot: ShotSpec,
        output_path: Union[str, Path],
        resolution: str = "1080p",
        fps: int = 24,
        dry_run: Optional[bool] = None,
        account: Optional[str] = None,
    ) -> GenerationResult:
        """Generate an 8-second 9:16 clip for a given shot specification.
        
        Attempts live Google Veo generation first unless dry_run is requested.
        Gracefully falls back to high-fidelity mock/preview generation if API
        is unavailable or returns errors.
        """
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        is_dry_run = self.dry_run if dry_run is None else dry_run
        start_t = time.time()

        shot_type_str = shot.shot_type.value if isinstance(shot.shot_type, ShotType) else str(shot.shot_type)
        motion_str = shot.camera_motion.value if isinstance(shot.camera_motion, CameraMotion) else str(shot.camera_motion)

        if not is_dry_run and self.api_key:
            try:
                logger.info(f"[VeoVideoGenerator] Calling Google Veo API for Shot {shot.shot_index} ({shot_type_str})...")
                res = self._generate_with_veo_api(
                    shot=shot,
                    output_path=out_p,
                    resolution=resolution,
                    fps=fps,
                )
                dur = time.time() - start_t
                logger.info(f"[VeoVideoGenerator] Google Veo generated shot {shot.shot_index} in {dur:.1f}s: {out_p}")
                return GenerationResult(
                    shot_index=shot.shot_index,
                    shot_type=shot_type_str,
                    file_path=str(out_p),
                    status=GenerationStatus.COMPLETED,
                    duration_sec=shot.duration_sec,
                    resolution=resolution,
                    fps=fps,
                    prompt=shot.veo_prompt,
                    camera_motion=motion_str,
                    backend="google_veo",
                    generation_time_sec=round(dur, 2),
                    metadata={"model": self.model},
                )
            except Exception as e:
                logger.warning(
                    f"[VeoVideoGenerator] Live Veo API generation failed or unauthorized ({e}). "
                    f"Falling back to high-fidelity preview generator."
                )

        # Fallback / Dry-Run Preview Generation
        logger.info(f"[VeoVideoGenerator] Generating preview clip for Shot {shot.shot_index} ({shot_type_str})...")
        self.generate_preview_clip(
            shot=shot,
            output_path=out_p,
            resolution=resolution,
            fps=fps,
            account=account,
        )
        dur = time.time() - start_t
        logger.info(f"[VeoVideoGenerator] Created preview clip {shot.shot_index} ({dur:.1f}s): {out_p}")

        return GenerationResult(
            shot_index=shot.shot_index,
            shot_type=shot_type_str,
            file_path=str(out_p),
            status=GenerationStatus.PREVIEW,
            duration_sec=shot.duration_sec,
            resolution=resolution,
            fps=fps,
            prompt=shot.veo_prompt,
            camera_motion=motion_str,
            backend="mock_preview",
            generation_time_sec=round(dur, 2),
            metadata={"dry_run": True, "target_model": self.model},
        )

    def _generate_with_veo_api(
        self,
        shot: ShotSpec,
        output_path: Path,
        resolution: str,
        fps: int,
    ) -> None:
        """Call google-genai client.models.generate_videos and poll LRO."""
        from google.genai import types

        client = self._get_genai_client()

        # Resolve conditioning image if available
        conditioning_image = None
        garment_p = shot.dual_conditioning.garment_image_path
        face_p = shot.dual_conditioning.face_anchor_path

        if garment_p and Path(garment_p).exists():
            conditioning_image = Image.open(garment_p)
        elif face_p and Path(face_p).exists():
            conditioning_image = Image.open(face_p)

        # Map resolution to Veo config string
        res_str = "1080p" if "1080" in resolution else "720p"

        config = types.GenerateVideosConfig(
            aspect_ratio="9:16",
            duration_seconds=int(shot.duration_sec),
            resolution=res_str,
            fps=fps,
            negative_prompt=shot.negative_prompt,
            person_generation="allow_adult",
        )

        logger.info(f"Submitting generate_videos job (model={self.model}, duration={shot.duration_sec}s)...")
        operation = client.models.generate_videos(
            model=self.model,
            prompt=shot.veo_prompt,
            image=conditioning_image,
            config=config,
        )

        # Poll operation
        max_wait_seconds = 300
        poll_start = time.time()
        while not operation.done:
            if time.time() - poll_start > max_wait_seconds:
                raise TimeoutError("Veo video generation timed out after 300 seconds.")
            time.sleep(5)
            operation = client.operations.get(operation)

        if hasattr(operation, "error") and operation.error:
            raise RuntimeError(f"Veo generation error: {operation.error}")

        # Retrieve video
        response = operation.response
        if not response or not hasattr(response, "generated_videos") or not response.generated_videos:
            raise RuntimeError("No generated_videos returned in operation response.")

        gen_video = response.generated_videos[0].video
        if hasattr(gen_video, "save"):
            gen_video.save(str(output_path))
        elif hasattr(gen_video, "video_bytes") and gen_video.video_bytes:
            with open(output_path, "wb") as f:
                f.write(gen_video.video_bytes)
        else:
            raise RuntimeError("Unable to extract video bytes from Veo response.")

    def generate_preview_clip(
        self,
        shot: ShotSpec,
        output_path: Path,
        resolution: str = "1080p",
        fps: int = 24,
        account: Optional[str] = None,
    ) -> None:
        """Render a high-fidelity 9:16 vertical MP4 preview video.
        
        Applies smooth camera motion (Ken Burns / Pan / Rack focus) to
        character face anchor / garment assets and embeds professional
        cinematic reel telemetry.
        """
        # Determine canvas dimensions
        if "720" in resolution:
            width, height = 720, 1280
        else:
            width, height = 1080, 1920

        total_frames = int(shot.duration_sec * fps)
        temp_raw_path = output_path.with_suffix(".tmp.mp4")

        # Load reference visual
        hero_img = self._load_best_reference_image(shot, width, height)

        # Video Writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(temp_raw_path), fourcc, fps, (width, height))

        if not writer.isOpened():
            raise RuntimeError(f"Failed to initialize cv2.VideoWriter for {temp_raw_path}")

        try:
            motion = shot.camera_motion if isinstance(shot.camera_motion, CameraMotion) else CameraMotion.SLOW_ZOOM_IN
            shot_type_val = shot.shot_type.value if isinstance(shot.shot_type, ShotType) else str(shot.shot_type)

            for f_idx in range(total_frames):
                progress = f_idx / max(1, total_frames - 1)
                frame = self._render_motion_frame(hero_img, motion, progress, width, height)
                self._draw_hud_overlay(
                    frame=frame,
                    shot=shot,
                    shot_type=shot_type_val,
                    frame_idx=f_idx,
                    total_frames=total_frames,
                    fps=fps,
                    account=account,
                    width=width,
                    height=height,
                )
                writer.write(frame)
        finally:
            writer.release()

        # If ffmpeg is available, re-encode to standard H.264 yuv420p for universal playback
        self._finalize_mp4(temp_raw_path, output_path)

    def _load_best_reference_image(
        self,
        shot: ShotSpec,
        canvas_w: int,
        canvas_h: int,
    ) -> np.ndarray:
        """Load character anchor image or synthesize high-fashion graphic."""
        face_path = shot.dual_conditioning.face_anchor_path
        garment_path = shot.dual_conditioning.garment_image_path

        img_path = None
        if shot.shot_type == ShotType.MACRO_DETAIL and garment_path and Path(garment_path).exists():
            img_path = garment_path
        elif face_path and Path(face_path).exists():
            img_path = face_path
        elif garment_path and Path(garment_path).exists():
            img_path = garment_path

        if img_path:
            try:
                bgr = cv2.imread(str(img_path))
                if bgr is not None and bgr.size > 0:
                    # Center crop / resize to fill 9:16 with margin for motion
                    return self._prepare_hero_plate(bgr, canvas_w, canvas_h)
            except Exception as e:
                logger.warning(f"Could not load image {img_path}: {e}")

        # Synthesize elegant luxury gradient background
        return self._create_gradient_plate(canvas_w, canvas_h)

    def _prepare_hero_plate(self, bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """Prepare high-resolution plate slightly oversized for camera motion panning."""
        margin_w = int(target_w * 1.3)
        margin_h = int(target_h * 1.3)

        ih, iw = bgr.shape[:2]
        # Aspect fill
        scale = max(margin_w / iw, margin_h / ih)
        nw, nh = int(iw * scale), int(ih * scale)
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LANCZOS4)

        # Center crop to margin size
        x1 = (nw - margin_w) // 2
        y1 = (nh - margin_h) // 2
        cropped = resized[y1:y1 + margin_h, x1:x1 + margin_w]
        return cropped

    def _create_gradient_plate(self, target_w: int, target_h: int) -> np.ndarray:
        """Create royal deep slate / emerald gradient canvas."""
        margin_w = int(target_w * 1.3)
        margin_h = int(target_h * 1.3)
        gradient = np.zeros((margin_h, margin_w, 3), dtype=np.uint8)

        # Dark luxury vignette gradient
        top_color = np.array([24, 18, 14], dtype=np.float32)  # deep navy/espresso
        bottom_color = np.array([48, 32, 20], dtype=np.float32)  # rich gold/bronze tint

        for y in range(margin_h):
            alpha = y / margin_h
            col = (1 - alpha) * top_color + alpha * bottom_color
            gradient[y, :] = col.astype(np.uint8)

        return gradient

    def _render_motion_frame(
        self,
        plate: np.ndarray,
        motion: CameraMotion,
        progress: float,
        target_w: int,
        target_h: int,
    ) -> np.ndarray:
        """Extract viewport window applying smooth cinematic camera trajectory."""
        ph, pw = plate.shape[:2]

        if motion in (CameraMotion.SLOW_ZOOM_IN, CameraMotion.DOLLY_FORWARD):
            # Scale up viewport from 1.0 down to 0.82 (which zooms in on subject)
            zoom_factor = 1.0 - (0.16 * progress)
            cur_w = int(target_w * zoom_factor * 1.25)
            cur_h = int(target_h * zoom_factor * 1.25)
            cx, cy = pw // 2, ph // 2
            x1 = max(0, cx - cur_w // 2)
            y1 = max(0, cy - cur_h // 2)

        elif motion in (CameraMotion.PAN_UP, CameraMotion.LOW_ANGLE_TRACK):
            # Move from lower section upward
            cur_w = target_w
            cur_h = target_h
            max_dy = ph - cur_h
            y1 = int(max_dy * (0.85 - 0.70 * progress))
            x1 = (pw - cur_w) // 2

        elif motion in (CameraMotion.PAN_ACROSS, CameraMotion.ORBIT_ARC):
            # Move horizontally
            cur_w = target_w
            cur_h = target_h
            max_dx = pw - cur_w
            x1 = int(max_dx * (0.15 + 0.70 * progress))
            y1 = (ph - cur_h) // 2

        elif motion == CameraMotion.RACK_FOCUS:
            # Subtle center focus with progressive blur transition
            cur_w = target_w
            cur_h = target_h
            x1 = (pw - cur_w) // 2
            y1 = (ph - cur_h) // 2

        else:
            # STATIC_GLIDE or HANDHELD_ORGANIC
            # Subtle organic breathing motion
            drift_x = int(12 * np.sin(progress * np.pi * 2))
            drift_y = int(8 * np.cos(progress * np.pi * 2))
            cur_w = target_w
            cur_h = target_h
            x1 = max(0, (pw - cur_w) // 2 + drift_x)
            y1 = max(0, (ph - cur_h) // 2 + drift_y)

        # Slice crop
        crop = plate[y1:y1 + cur_h, x1:x1 + cur_w]
        frame = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # If rack focus, simulate initial depth-of-field rack
        if motion == CameraMotion.RACK_FOCUS:
            blur_amount = int((1.0 - progress) * 15)
            if blur_amount % 2 == 0:
                blur_amount += 1
            if blur_amount > 1:
                frame = cv2.GaussianBlur(frame, (blur_amount, blur_amount), 0)

        return frame

    def _draw_hud_overlay(
        self,
        frame: np.ndarray,
        shot: ShotSpec,
        shot_type: str,
        frame_idx: int,
        total_frames: int,
        fps: int,
        account: Optional[str],
        width: int,
        height: int,
    ) -> None:
        """Render high-fashion studio HUD telemetry overlay."""
        # Top Header Bar (semi-transparent dark scrim)
        top_bar_h = int(height * 0.10)
        top_scrim = frame[0:top_bar_h, 0:width].copy()
        cv2.rectangle(top_scrim, (0, 0), (width, top_bar_h), (12, 10, 8), -1)
        cv2.addWeighted(top_scrim, 0.75, frame[0:top_bar_h, 0:width], 0.25, 0, frame[0:top_bar_h, 0:width])

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale_top = 0.8 if width >= 1080 else 0.55
        thickness = 2 if width >= 1080 else 1

        account_name = f"@{account}" if account else "@resrise-studio"
        cv2.putText(frame, f"RESRISE STUDIO  |  {account_name.upper()}", (36, int(top_bar_h * 0.45)), font, scale_top, (255, 255, 255), thickness, cv2.LINE_AA)
        cv2.putText(frame, "GOOGLE VEO 9:16 PREVIEW", (36, int(top_bar_h * 0.80)), font, scale_top * 0.75, (200, 200, 200), 1, cv2.LINE_AA)

        # Status badge top right
        status_txt = f"SHOT {shot.shot_index} / 4  [{shot.duration_sec:.0f}s]"
        badge_size, _ = cv2.getTextSize(status_txt, font, scale_top * 0.85, thickness)
        badge_x = width - badge_size[0] - 36
        cv2.putText(frame, status_txt, (badge_x, int(top_bar_h * 0.55)), font, scale_top * 0.85, (240, 210, 110), thickness, cv2.LINE_AA)

        # Bottom Lower-Third HUD
        btm_bar_h = int(height * 0.18)
        btm_y1 = height - btm_bar_h
        btm_scrim = frame[btm_y1:height, 0:width].copy()
        cv2.rectangle(btm_scrim, (0, 0), (width, btm_bar_h), (8, 8, 8), -1)
        cv2.addWeighted(btm_scrim, 0.80, frame[btm_y1:height, 0:width], 0.20, 0, frame[btm_y1:height, 0:width])

        # Gold accent dividing line
        cv2.line(frame, (0, btm_y1), (width, btm_y1), (80, 190, 235), 2)

        # Shot details
        scale_btm = 0.75 if width >= 1080 else 0.52
        line1 = f"TYPE: {shot_type.upper()}   |   MOTION: {shot.camera_motion.value.upper() if hasattr(shot.camera_motion, 'value') else str(shot.camera_motion).upper()}"
        cv2.putText(frame, line1, (36, btm_y1 + int(btm_bar_h * 0.25)), font, scale_btm, (255, 255, 255), thickness, cv2.LINE_AA)

        # Truncated prompt / concept
        prompt_snippet = shot.veo_prompt[:85] + ("..." if len(shot.veo_prompt) > 85 else "")
        cv2.putText(frame, f"PROMPT: {prompt_snippet}", (36, btm_y1 + int(btm_bar_h * 0.50)), font, scale_btm * 0.70, (210, 210, 210), 1, cv2.LINE_AA)

        # Timecode & progress
        cur_sec = frame_idx / fps
        timecode = f"TC: 00:0{int(cur_sec):02d}:{int((cur_sec % 1) * fps):02d}  /  00:{int(shot.duration_sec):02d}:00   ({fps} FPS)"
        cv2.putText(frame, timecode, (36, btm_y1 + int(btm_bar_h * 0.75)), font, scale_btm * 0.70, (160, 230, 250), 1, cv2.LINE_AA)

        # Animated progress bar at absolute bottom edge
        progress = (frame_idx + 1) / total_frames
        bar_w = int(width * progress)
        cv2.rectangle(frame, (0, height - 8), (bar_w, height), (70, 210, 245), -1)

    def _finalize_mp4(self, temp_path: Path, final_path: Path) -> None:
        """Transcode or rename temp MP4 to final path with H.264 profile."""
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(temp_path),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "veryfast",
            "-movflags", "+faststart",
            str(final_path),
        ]
        try:
            res = subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0 and final_path.exists() and final_path.stat().st_size > 0:
                if temp_path.exists():
                    temp_path.unlink()
                return
        except Exception as e:
            logger.debug(f"FFmpeg transcode skipped ({e}), using direct raw MP4 output.")

        # Fallback rename
        if temp_path.exists():
            if final_path.exists():
                final_path.unlink()
            temp_path.rename(final_path)


def generate_shot_clip(
    shot: ShotSpec,
    output_path: Union[str, Path],
    resolution: str = "1080p",
    fps: int = 24,
    dry_run: bool = True,
    account: Optional[str] = None,
) -> GenerationResult:
    """Convenience helper to generate an individual shot clip."""
    gen = VeoVideoGenerator(dry_run=dry_run)
    return gen.generate_shot_video(
        shot=shot,
        output_path=output_path,
        resolution=resolution,
        fps=fps,
        account=account,
    )
