#!/usr/bin/env python3
"""Resrise Studio - Autonomous Video Reel Generation Pipeline & CLI (Phase 3).

Connects the Storyboard Director (Phase 2) to Google Veo / Gemini video generation,
producing directed 8-second 720p/1080p 9:16 vertical clips and organizing them
into a standardized project directory ready for assembly (Phase 4).

Usage:
    python scripts/create_video_reel.py --account brand_beta --dry-run
    python scripts/create_video_reel.py --account brand_alpha --garment-image assets/style_paris.jpg --num-shots 4
    python scripts/create_video_reel.py --account creator_primary --prompt "Luxury penthouse twilight soirée" --assemble
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Ensure resrise-studio root is on sys.path
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

# Core imports
from scripts.core.config import load_settings
from scripts.core.logging import get_logger
from scripts.core.video_director import (
    CameraMotion,
    ShotSpec,
    ShotType,
    StoryboardPlan,
    StoryboardPlanner,
    StyleGenre,
)
from scripts.core.video_generator import (
    GenerationResult,
    GenerationStatus,
    VeoVideoGenerator,
)

logger = get_logger("resrise.create_video_reel")


class VideoReelPipeline:
    """End-to-end orchestration pipeline for directed multi-shot AI video reels."""

    DEFAULT_GARMENTS = {
        "brand_beta": "Royal emerald green banarasi silk saree with ornate scalloped gold zari embroidery and matching sweetheart neck blouse",
        "brand_alpha": "Alabaster liquid satin cowl slip dress with tailored Italian ivory wool trench coat",
        "creator_primary": "Midnight navy bespoke structured Italian wool bandhgala suit with handcrafted silver buttons",
    }

    def __init__(
        self,
        account: str = "brand_beta",
        garment_image: Optional[Union[str, Path]] = None,
        garment_desc: Optional[str] = None,
        prompt: Optional[str] = None,
        num_shots: int = 4,
        duration_per_shot: float = 8.0,
        dry_run: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        resolution: str = "1080p",
        fps: int = 24,
        model: str = "veo-2.0-generate-001",
        style_genre: Optional[str] = None,
        assemble: bool = False,
        audio_track: Optional[Union[str, Path]] = None,
    ):
        self.account = account.strip().lstrip("@").lower()
        self.garment_image = Path(garment_image).resolve() if garment_image and Path(garment_image).exists() else None
        self.garment_desc = garment_desc
        self.prompt = prompt
        self.num_shots = max(1, int(num_shots))
        self.duration_per_shot = float(duration_per_shot)
        self.dry_run = dry_run
        self.resolution = resolution
        self.fps = int(fps)
        self.model = model
        self.style_genre = style_genre
        self.assemble = assemble
        self.audio_track = Path(audio_track).resolve() if audio_track and Path(audio_track).exists() else None

        self.workspace_dir = WORKSPACE_DIR
        self.planner = StoryboardPlanner(
            anchors_dir=self.workspace_dir / "assets" / "reference_anchors",
            accounts_config_path=self.workspace_dir / "scripts" / "accounts_config.json",
        )
        self.generator = VeoVideoGenerator(model=self.model, dry_run=self.dry_run)

        # Setup output directory
        if output_dir:
            self.output_dir = Path(output_dir).resolve()
        else:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = self.workspace_dir / "outputs" / "reels" / f"reel_{self.account}_{timestamp_str}"

        self.shots_dir = self.output_dir / "shots"

    def execute(self) -> Dict[str, Any]:
        """Execute the full generation pipeline."""
        start_time = time.time()
        logger.info(f"============================================================")
        logger.info(f" Starting Video Reel Generation Pipeline for @{self.account}")
        logger.info(f" Mode: {'DRY-RUN (Simulated Video)' if self.dry_run else 'LIVE GOOGLE VEO'}")
        logger.info(f" Target: {self.num_shots} shots x {self.duration_per_shot}s ({self.resolution} 9:16 @ {self.fps}fps)")
        logger.info(f" Output: {self.output_dir}")
        logger.info(f"============================================================")

        # 1. Create project directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shots_dir.mkdir(parents=True, exist_ok=True)

        # 2. Resolve garment description
        garment_description = self._resolve_garment_description()

        # 3. Storyboard Planning (Phase 2 Integration)
        logger.info(f"\n[Phase 2] Planning Storyboard via StoryboardPlanner...")
        storyboard = self.planner.plan_storyboard(
            account=self.account,
            garment_description=garment_description,
            garment_image=self.garment_image,
            prompt=self.prompt,
            num_shots=self.num_shots,
            duration_per_shot=self.duration_per_shot,
            style_genre=self.style_genre,
            resolution=f"1080x1920" if "1080" in self.resolution else "720x1280",
            fps=self.fps,
        )

        # Save storyboard.json
        storyboard_path = self.output_dir / "storyboard.json"
        storyboard.save(storyboard_path)
        logger.info(f"[Phase 2] Storyboard planned: {len(storyboard.shots)} shots, {storyboard.total_duration}s total duration.")
        logger.info(f"[Phase 2] Saved storyboard: {storyboard_path}")

        # 4. Generate Video Clips for Each Shot (Phase 3 Execution)
        logger.info(f"\n[Phase 3] Generating {len(storyboard.shots)} Video Shots...")
        shot_results: List[GenerationResult] = []

        for shot in storyboard.shots:
            shot_type_val = shot.shot_type.value if isinstance(shot.shot_type, ShotType) else str(shot.shot_type)
            shot_filename = f"shot_{shot.shot_index:02d}_{shot_type_val}.mp4"
            shot_output_path = self.shots_dir / shot_filename

            logger.info(f"\n>>> Generating Shot {shot.shot_index}/{len(storyboard.shots)}: {shot_type_val.upper()} ({shot.duration_sec}s)")
            logger.info(f"    Camera Motion: {shot.camera_motion.value if hasattr(shot.camera_motion, 'value') else shot.camera_motion}")
            logger.info(f"    Veo Prompt: {shot.veo_prompt[:110]}...")

            result = self.generator.generate_shot_video(
                shot=shot,
                output_path=shot_output_path,
                resolution=self.resolution,
                fps=self.fps,
                dry_run=self.dry_run,
                account=self.account,
            )
            shot_results.append(result)
            logger.info(f"    Status: {result.status.value.upper()} | Backend: {result.backend} | Size: {Path(result.file_path).stat().st_size:,} bytes")

        # 5. Build Project Manifest & Metadata
        total_pipeline_time = round(time.time() - start_time, 2)
        manifest = self._build_manifest(storyboard, shot_results, total_pipeline_time)
        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        # Also write redundant shots_metadata.json for convenience
        shots_metadata_path = self.output_dir / "shots_metadata.json"
        with open(shots_metadata_path, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in shot_results], f, indent=2)

        logger.info(f"\n[Phase 3] Generated all {len(shot_results)} clips organized in {self.shots_dir}")
        logger.info(f"[Phase 3] Manifest created: {manifest_path}")

        # 6. Assembly Integration (Phase 4 Trigger)
        assembled_video_path = None
        if self.assemble:
            assembled_video_path = self._trigger_assembly(manifest_path)

        manifest["assembly"]["output_video"] = str(assembled_video_path) if assembled_video_path else None

        if self.assemble and assembled_video_path and Path(assembled_video_path).exists():
            draft_caption = f"✨ {storyboard.concept_title}\n\n{storyboard.garment_description}\n\n#Reel #{self.account}"
            draft_entry = register_reel_draft_in_queue(
                final_video_path=assembled_video_path,
                account=self.account,
                caption=draft_caption,
                concept_title=storyboard.concept_title,
            )
            manifest["draft_id"] = draft_entry["id"]
            logger.info(f"Registered new PENDING_APPROVAL draft [{draft_entry['id']}] in swarm_queue.json")

        logger.info(f"\n============================================================")
        logger.info(f" Video Reel Generation Complete in {total_pipeline_time}s")
        logger.info(f" Project Directory: {self.output_dir}")
        logger.info(f" Shots Directory:    {self.shots_dir}")
        logger.info(f" Manifest:           {manifest_path}")
        if assembled_video_path:
            logger.info(f" Assembled Reel:     {assembled_video_path}")
        logger.info(f"============================================================\n")

        return manifest

    def _resolve_garment_description(self) -> str:
        """Resolve garment description from CLI, image, or account archetype."""
        if self.garment_desc:
            return self.garment_desc

        if self.garment_image:
            image_name = self.garment_image.stem.replace("_", " ").title()
            return f"Bespoke designer ensemble styled after {image_name}, pristine luxury tailoring, authentic textile drape"

        return self.DEFAULT_GARMENTS.get(
            self.account,
            "Luxury bespoke high-fashion couture ensemble with exquisite artisan detailing"
        )

    def _build_manifest(
        self,
        storyboard: StoryboardPlan,
        shot_results: List[GenerationResult],
        pipeline_time: float,
    ) -> Dict[str, Any]:
        """Compile comprehensive project manifest ready for Phase 4 assembly & publishing."""
        shots_manifest = []
        for res, spec in zip(shot_results, storyboard.shots):
            rel_path = Path(res.file_path).relative_to(self.output_dir).as_posix()
            shots_manifest.append({
                "shot_index": res.shot_index,
                "shot_type": res.shot_type,
                "relative_path": rel_path,
                "absolute_path": res.file_path,
                "duration_sec": res.duration_sec,
                "resolution": res.resolution,
                "fps": res.fps,
                "camera_motion": res.camera_motion,
                "prompt": res.prompt,
                "backend": res.backend,
                "status": res.status.value if isinstance(res.status, GenerationStatus) else res.status,
                "generation_time_sec": res.generation_time_sec,
                "file_size_bytes": Path(res.file_path).stat().st_size if Path(res.file_path).exists() else 0,
            })

        return {
            "version": "1.0.0",
            "project_id": storyboard.project_id,
            "account": self.account,
            "character_name": storyboard.character_name,
            "genre": storyboard.genre.value if isinstance(storyboard.genre, StyleGenre) else str(storyboard.genre),
            "concept_title": storyboard.concept_title,
            "garment_description": storyboard.garment_description,
            "garment_image_path": str(self.garment_image) if self.garment_image else None,
            "primary_face_anchor": storyboard.primary_face_anchor,
            "primary_body_anchor": storyboard.primary_body_anchor,
            "total_shots": len(shot_results),
            "total_duration": storyboard.total_duration,
            "resolution": self.resolution,
            "fps": self.fps,
            "aspect_ratio": "9:16",
            "audio_mood": storyboard.audio_mood,
            "created_at": datetime.now().isoformat(),
            "pipeline_execution_time_sec": pipeline_time,
            "dry_run": self.dry_run,
            "shots": shots_manifest,
            "assembly": {
                "ready": True,
                "target_fps": self.fps,
                "audio_track": str(self.audio_track) if self.audio_track else None,
                "output_video": None,
            },
        }

    def _trigger_assembly(self, manifest_path: Path) -> Optional[Path]:
        """Trigger Phase 4 Video Assembler if present."""
        logger.info("\n[Phase 4 Integration] Invoking Video Assembler...")
        try:
            from scripts.core.video_assembler import VideoAssembler
            assembler = VideoAssembler()
            final_reel = assembler.assemble_from_manifest(
                manifest_path=manifest_path,
                audio_track=self.audio_track,
            )
            logger.info(f"[Phase 4 Integration] Reel successfully assembled: {final_reel}")
            return Path(final_reel)
        except ImportError:
            logger.info(
                "[Phase 4 Integration] 'scripts.core.video_assembler' not yet loaded. "
                "Project directory is assembled and ready for @assembly agent to stitch."
            )
            return None
        except Exception as e:
            logger.warning(f"[Phase 4 Integration] Video assembly encountered an issue: {e}")
            return None


def register_reel_draft_in_queue(
    final_video_path: Union[str, Path],
    account: str,
    caption: str = "",
    queue_path: Optional[Union[str, Path]] = None,
    concept_title: str = "",
    viral_score: int = 95,
) -> Dict[str, Any]:
    """Atomically registers an assembled Reel into swarm_queue.json as PENDING_APPROVAL."""
    target_queue_path = Path(queue_path) if queue_path else WORKSPACE_DIR / "swarm_queue.json"
    queue = []
    if target_queue_path.exists():
        try:
            queue = json.loads(target_queue_path.read_text(encoding="utf-8-sig"))
        except Exception:
            queue = []

    draft_id = f"reel_{uuid.uuid4().hex[:8]}"
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    video_str = str(Path(final_video_path).resolve())

    draft_item = {
        "id": draft_id,
        "account": account,
        "status": "PENDING_APPROVAL",
        "format": "Reel (9:16)",
        "is_trial_reel": True,
        "pillar": concept_title or "Autonomous AI Reel Production",
        "viral_score": viral_score,
        "caption": caption or f"✨ {concept_title or 'AI Reel'} for @{account}.",
        "media_paths": [video_str],
        "media_files": [video_str],
        "created_at": created_at,
    }

    queue.insert(0, draft_item)

    tmp_path = target_queue_path.parent / f"{target_queue_path.name}.tmp.{uuid.uuid4().hex}"
    tmp_path.write_text(json.dumps(queue, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(tmp_path, target_queue_path)
            break
        except (PermissionError, OSError):
            if attempt < 9:
                time.sleep(0.02 * (1.5 ** attempt))
                continue
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            raise
        finally:
            if attempt == 9 and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

    logger.info(f"Registered draft [{draft_id}] for @{account} in {target_queue_path.name}")
    return draft_item


def generate_video_reel(
    account: str = "brand_beta",
    garment_image: Optional[Union[str, Path]] = None,
    garment_desc: Optional[str] = None,
    prompt: Optional[str] = None,
    num_shots: int = 4,
    duration_per_shot: float = 8.0,
    dry_run: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
    resolution: str = "1080p",
    fps: int = 24,
    model: str = "veo-2.0-generate-001",
    style_genre: Optional[str] = None,
    assemble: bool = False,
    audio_track: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Convenience helper to generate an AI video reel programmatically."""
    pipeline = VideoReelPipeline(
        account=account,
        garment_image=garment_image,
        garment_desc=garment_desc,
        prompt=prompt,
        num_shots=num_shots,
        duration_per_shot=duration_per_shot,
        dry_run=dry_run,
        output_dir=output_dir,
        resolution=resolution,
        fps=fps,
        model=model,
        style_genre=style_genre,
        assemble=assemble,
        audio_track=audio_track,
    )
    return pipeline.execute()


def main():
    parser = argparse.ArgumentParser(
        description="Resrise Studio - Autonomous Video Reel Generation Pipeline & CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--account",
        type=str,
        default="brand_beta",
        help="Target Instagram account handle (e.g. brand_beta, brand_alpha, creator_primary)",
    )
    parser.add_argument(
        "--garment-image",
        type=str,
        default=None,
        help="Path to garment or styling reference image",
    )
    parser.add_argument(
        "--garment-desc",
        type=str,
        default=None,
        help="Custom text description of the attire/couture",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom scene, environment, or thematic concept prompt",
    )
    parser.add_argument(
        "--num-shots",
        type=int,
        default=4,
        help="Number of directed shots in the reel storyboard",
    )
    parser.add_argument(
        "--duration-per-shot",
        type=float,
        default=8.0,
        help="Duration in seconds for each shot clip (default: 8.0s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in preview mode (generates real 8s 9:16 clips without invoking live Veo API quota)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom destination directory for project shots and manifest",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        choices=["720p", "1080p"],
        default="1080p",
        help="Vertical 9:16 video resolution (720p or 1080p)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Frame rate for video generation",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="veo-2.0-generate-001",
        help="Google Veo model name for live video generation",
    )
    parser.add_argument(
        "--genre",
        type=str,
        choices=["ethnic_wear", "western_luxury", "menswear_classic"],
        default=None,
        help="Fashion aesthetic genre override",
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="Automatically trigger video assembly into final reel upon completion",
    )
    parser.add_argument(
        "--audio-track",
        type=str,
        default=None,
        help="Optional path to custom soundtrack audio file for assembly",
    )

    args = parser.parse_args()

    manifest = generate_video_reel(
        account=args.account,
        garment_image=args.garment_image,
        garment_desc=args.garment_desc,
        prompt=args.prompt,
        num_shots=args.num_shots,
        duration_per_shot=args.duration_per_shot,
        dry_run=args.dry_run,
        output_dir=args.output_dir,
        resolution=args.resolution,
        fps=args.fps,
        model=args.model,
        style_genre=args.genre,
        assemble=args.assemble,
        audio_track=args.audio_track,
    )

    print(f"\n[CLI] Success! Reel project generated: {manifest['project_id']}")
    print(f"Total Shots: {manifest['total_shots']} | Total Duration: {manifest['total_duration']}s")
    print(f"Directory: {manifest['shots'][0]['absolute_path']}")


if __name__ == "__main__":
    main()
