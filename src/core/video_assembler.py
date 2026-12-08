#!/usr/bin/env python3
"""
Resrise Studio - Core Video Assembler & Audio Sync Engine (Phase 4)

Stitches multiple 8-second video clips into a unified 9:16 vertical Reel
optimized for Instagram Reels / TikTok / YouTube Shorts (1080x1920).

Features:
- Fast multi-clip stitching using FFmpeg with robust OpenCV fallback.
- 9:16 Vertical aspect ratio normalization (crop to fill or pad to fit).
- Audio mixing & balance: blend source video audio with background soundtrack.
- Automatic audio looping, fade-in, and smooth fade-out.
- Curated soundtrack selection from assets/audio/ tailored to character aesthetics.
- Dry-run / mock clip generation for end-to-end testing without API keys.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

try:
    import cv2
    import numpy as np
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

WORKSPACE_DIR = Path(__file__).resolve().parents[2]
AUDIO_ASSETS_DIR = WORKSPACE_DIR / "assets" / "audio"
DEFAULT_RESOLUTION = (1080, 1920)  # width x height (9:16 vertical)
DEFAULT_FPS = 30


def find_ffmpeg() -> Optional[str]:
    """Find path to ffmpeg binary."""
    return shutil.which("ffmpeg")


def find_ffprobe() -> Optional[str]:
    """Find path to ffprobe binary."""
    return shutil.which("ffprobe")


class VideoAssembler:
    """Core engine for stitching video clips, audio synchronization, and 9:16 formatting."""

    def __init__(
        self,
        target_resolution: Tuple[int, int] = DEFAULT_RESOLUTION,
        fps: int = DEFAULT_FPS,
        fit_mode: str = "crop",  # 'crop' (center fill 9:16) or 'pad' (black letterbox)
        temp_dir: Optional[Union[str, Path]] = None,
    ):
        self.target_width, self.target_height = target_resolution
        self.fps = fps
        self.fit_mode = fit_mode
        self.temp_dir = Path(temp_dir) if temp_dir else None
        self.ffmpeg_bin = find_ffmpeg()
        self.ffprobe_bin = find_ffprobe()

    # -------------------------------------------------------------------------
    # Audio Track Management
    # -------------------------------------------------------------------------
    @staticmethod
    def get_available_soundtracks(audio_dir: Optional[Union[str, Path]] = None) -> dict[str, Path]:
        """List all valid audio files available in assets/audio/ or specified directory."""
        search_dir = Path(audio_dir) if audio_dir else AUDIO_ASSETS_DIR
        tracks: dict[str, Path] = {}
        if not search_dir.exists():
            return tracks

        valid_exts = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
        for f in sorted(search_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in valid_exts:
                tracks[f.stem] = f.resolve()
        return tracks

    @classmethod
    def auto_select_soundtrack(
        cls,
        account: Optional[str] = None,
        mood: str = "luxury",
        audio_dir: Optional[Union[str, Path]] = None,
    ) -> Optional[Path]:
        """Auto-select an aesthetic soundtrack based on account aesthetic and mood."""
        tracks = cls.get_available_soundtracks(audio_dir)
        if not tracks:
            return None

        clean_acc = (account or "").strip().lstrip("@").lower()

        # Account-specific aesthetic mapping
        if clean_acc == "brand_beta":
            preferred = ["luxury_editorial", "ethnic_elegance", "modern_cinematic"]
        elif clean_acc == "brand_alpha":
            preferred = ["ethnic_elegance", "luxury_editorial", "modern_cinematic"]
        elif clean_acc in ("creator_primary", "creator_secondary", "resrise"):
            preferred = ["modern_cinematic", "luxury_editorial", "ethnic_elegance"]
        else:
            if mood == "ethnic":
                preferred = ["ethnic_elegance", "luxury_editorial", "modern_cinematic"]
            elif mood == "cinematic":
                preferred = ["modern_cinematic", "luxury_editorial", "ethnic_elegance"]
            else:
                preferred = ["luxury_editorial", "ethnic_elegance", "modern_cinematic"]

        for pref in preferred:
            if pref in tracks:
                return tracks[pref]

        # Fallback to the first available track
        return next(iter(tracks.values()))

    # -------------------------------------------------------------------------
    # Video Metadata & Probing
    # -------------------------------------------------------------------------
    def probe_video(self, video_path: Union[str, Path]) -> dict:
        """Probe video dimensions, duration, fps, and audio streams."""
        path_str = str(video_path)
        info = {
            "path": path_str,
            "width": 1080,
            "height": 1920,
            "duration": 8.0,
            "fps": float(self.fps),
            "has_audio": False,
        }

        # Try ffprobe if available
        if self.ffprobe_bin and os.path.exists(path_str):
            try:
                cmd = [
                    self.ffprobe_bin,
                    "-v", "error",
                    "-show_entries", "stream=width,height,r_frame_rate,codec_type:format=duration",
                    "-of", "json",
                    path_str,
                ]
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode == 0:
                    data = json.loads(res.stdout)
                    fmt = data.get("format", {})
                    if "duration" in fmt:
                        info["duration"] = float(fmt["duration"])
                    streams = data.get("streams", [])
                    for s in streams:
                        if s.get("codec_type") == "video":
                            info["width"] = int(s.get("width", info["width"]))
                            info["height"] = int(s.get("height", info["height"]))
                            r_fps = s.get("r_frame_rate", "")
                            if "/" in r_fps:
                                num, den = r_fps.split("/")
                                if float(den) > 0:
                                    info["fps"] = float(num) / float(den)
                        elif s.get("codec_type") == "audio":
                            info["has_audio"] = True
                    return info
            except Exception:
                pass

        # Fallback to OpenCV
        if HAS_OPENCV and os.path.exists(path_str):
            try:
                cap = cv2.VideoCapture(path_str)
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS) or float(self.fps)
                    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    cap.release()
                    if w > 0 and h > 0:
                        info["width"] = w
                        info["height"] = h
                    if fps > 0:
                        info["fps"] = float(fps)
                    if frame_count > 0 and fps > 0:
                        info["duration"] = frame_count / fps
            except Exception:
                pass

        return info

    # -------------------------------------------------------------------------
    # Video Stitching (Concat)
    # -------------------------------------------------------------------------
    def stitch_clips(
        self,
        clip_paths: Sequence[Union[str, Path]],
        output_path: Union[str, Path],
        transition: str = "cut",
    ) -> Path:
        """
        Stitch multiple video clips into a single unified 9:16 vertical video.
        Uses FFmpeg when available, with a full frame-by-frame OpenCV fallback.
        """
        valid_paths = [Path(p).resolve() for p in clip_paths if Path(p).exists()]
        if not valid_paths:
            raise FileNotFoundError("No valid clip files provided to stitch.")

        output_file = Path(output_path).resolve()
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Single clip fast copy or standardization
        if len(valid_paths) == 1:
            return self._normalize_single_clip(valid_paths[0], output_file)

        if self.ffmpeg_bin:
            try:
                return self._stitch_with_ffmpeg(valid_paths, output_file, transition)
            except Exception as e:
                print(f"[VideoAssembler] FFmpeg stitch failed ({e}), trying OpenCV fallback...")

        if HAS_OPENCV:
            return self._stitch_with_opencv(valid_paths, output_file)

        raise RuntimeError("Neither FFmpeg nor OpenCV is available for video assembly.")

    def _normalize_single_clip(self, src: Path, dest: Path) -> Path:
        """Standardize a single clip to target resolution and aspect ratio."""
        if self.ffmpeg_bin:
            vf = self._get_video_filter()
            cmd = [
                self.ffmpeg_bin, "-y",
                "-i", str(src),
                "-vf", vf,
                "-r", str(self.fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                str(dest),
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return dest

        shutil.copy2(src, dest)
        return dest

    def _get_video_filter(self) -> str:
        """Construct aspect ratio adjustment filter for 9:16 vertical frame."""
        w, h = self.target_width, self.target_height
        if self.fit_mode == "crop":
            # Scale maintaining aspect ratio to fill frame, then center crop
            return (
                f"scale={w}:{h}:force_original_aspect_ratio=increase,"
                f"crop={w}:{h},"
                f"setsar=1"
            )
        else:
            # Scale maintaining aspect ratio to fit inside frame, then pad with black
            return (
                f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,"
                f"setsar=1"
            )

    def _stitch_with_ffmpeg(
        self,
        clips: List[Path],
        output_file: Path,
        transition: str = "cut",
    ) -> Path:
        """
        Standardize and concatenate clips using FFmpeg filter complex.
        Guarantees synchronized video and audio channels even with mixed inputs.
        """
        temp_dir = self.temp_dir or output_file.parent / f"_tmp_stitch_{os.getpid()}"
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Step 1: Pre-normalize each clip to uniform format, fps, resolution, and audio
            normalized_clips = []
            vf = self._get_video_filter()

            for idx, clip in enumerate(clips):
                probe = self.probe_video(clip)
                norm_path = temp_dir / f"norm_{idx:03d}.mp4"

                # If clip lacks audio, generate silent audio so concat stream layout is uniform
                if probe["has_audio"]:
                    cmd = [
                        self.ffmpeg_bin, "-y",
                        "-i", str(clip),
                        "-vf", f"{vf},fps={self.fps}",
                        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-ar", "44100", "-ac", "2",
                        str(norm_path),
                    ]
                else:
                    cmd = [
                        self.ffmpeg_bin, "-y",
                        "-i", str(clip),
                        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                        "-vf", f"{vf},fps={self.fps}",
                        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-ar", "44100", "-ac", "2",
                        "-shortest",
                        str(norm_path),
                    ]

                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
                normalized_clips.append(norm_path)

            # Step 2: Concat demuxer (ultra fast and zero loss after normalization)
            list_file = temp_dir / "concat_list.txt"
            with open(list_file, "w", encoding="utf-8") as f:
                for norm_clip in normalized_clips:
                    # Escape single quotes for ffmpeg concat file
                    safe_path = str(norm_clip).replace("'", "'\\''")
                    f.write(f"file '{safe_path}'\n")

            cmd_concat = [
                self.ffmpeg_bin, "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_file),
                "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                str(output_file),
            ]
            subprocess.run(cmd_concat, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)

            return output_file
        finally:
            if not self.temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _stitch_with_opencv(self, clips: List[Path], output_file: Path) -> Path:
        """Fallback stitcher using OpenCV frame processing."""
        w, h = self.target_width, self.target_height
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_file), fourcc, self.fps, (w, h))

        try:
            for clip in clips:
                cap = cv2.VideoCapture(str(clip))
                if not cap.isOpened():
                    continue

                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                    fh, fw = frame.shape[:2]
                    # Crop/fit logic to 9:16
                    target_ratio = w / h
                    frame_ratio = fw / fh

                    if self.fit_mode == "crop":
                        if frame_ratio > target_ratio:
                            # Frame is wider than 9:16 -> crop left/right
                            new_w = int(fh * target_ratio)
                            x_start = (fw - new_w) // 2
                            cropped = frame[:, x_start:x_start + new_w]
                        else:
                            # Frame is taller -> crop top/bottom
                            new_h = int(fw / target_ratio)
                            y_start = (fh - new_h) // 2
                            cropped = frame[y_start:y_start + new_h, :]
                        resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
                    else:
                        # Pad with black bars
                        scale = min(w / fw, h / fh)
                        nw, nh = int(fw * scale), int(fh * scale)
                        scaled = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                        resized = np.zeros((h, w, 3), dtype=np.uint8)
                        y_off = (h - nh) // 2
                        x_off = (w - nw) // 2
                        resized[y_off:y_off + nh, x_off:x_off + nw] = scaled

                    writer.write(resized)
                cap.release()
        finally:
            writer.release()

        return output_file

    # -------------------------------------------------------------------------
    # Audio Sync & Overlay
    # -------------------------------------------------------------------------
    def add_audio_track(
        self,
        video_path: Union[str, Path],
        audio_path: Union[str, Path],
        output_path: Union[str, Path],
        video_volume: float = 0.3,
        audio_volume: float = 0.85,
        loop_audio: bool = True,
        fade_in_sec: float = 0.5,
        fade_out_sec: float = 1.5,
    ) -> Path:
        """
        Overlay background audio onto video with balanced audio levels,
        fading, and perfect duration matching.
        """
        video_file = Path(video_path).resolve()
        audio_file = Path(audio_path).resolve()
        output_file = Path(output_path).resolve()

        if not video_file.exists():
            raise FileNotFoundError(f"Video file not found: {video_file}")
        if not audio_file.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        if not self.ffmpeg_bin:
            print("[VideoAssembler] Warning: FFmpeg not available for audio muxing. Returning video copy.")
            shutil.copy2(video_file, output_file)
            return output_file

        probe = self.probe_video(video_file)
        duration = max(probe["duration"], 1.0)
        has_video_audio = probe["has_audio"] and video_volume > 0.0

        # Build FFmpeg filter
        fade_out_start = max(0.0, duration - fade_out_sec)

        # Background audio processing: volume balance + fade in + fade out
        bg_filter = (
            f"[1:a]volume={audio_volume:.2f},"
            f"afade=t=in:st=0:d={fade_in_sec:.2f},"
            f"afade=t=out:st={fade_out_start:.2f}:d={fade_out_sec:.2f}[bgaudio]"
        )

        loop_flag = ["-stream_loop", "-1"] if loop_audio else []

        if has_video_audio:
            # Mix existing clip audio with background track
            complex_filter = (
                f"{bg_filter};"
                f"[0:a]volume={video_volume:.2f}[vidorig];"
                f"[vidorig][bgaudio]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            )
            cmd = [
                self.ffmpeg_bin, "-y",
                "-i", str(video_file),
                *loop_flag,
                "-i", str(audio_file),
                "-filter_complex", complex_filter,
                "-map", "0:v:0",
                "-map", "[aout]",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-t", f"{duration:.3f}",
                str(output_file),
            ]
        else:
            # Pure background audio overlay
            complex_filter = f"{bg_filter}"
            cmd = [
                self.ffmpeg_bin, "-y",
                "-i", str(video_file),
                *loop_flag,
                "-i", str(audio_file),
                "-filter_complex", complex_filter,
                "-map", "0:v:0",
                "-map", "[bgaudio]",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-t", f"{duration:.3f}",
                str(output_file),
            ]

        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"[VideoAssembler] Audio mux warning: {res.stderr[:200]}")
            # Fallback simple audio replacement
            cmd_simple = [
                self.ffmpeg_bin, "-y",
                "-i", str(video_file),
                "-i", str(audio_file),
                "-c:v", "copy",
                "-c:a", "aac",
                "-shortest",
                str(output_file),
            ]
            subprocess.run(cmd_simple, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        return output_file

    # -------------------------------------------------------------------------
    # End-to-End Reel Assembly Pipeline
    # -------------------------------------------------------------------------
    def assemble_reel(
        self,
        clip_paths: Sequence[Union[str, Path]],
        output_path: Union[str, Path],
        audio_path: Optional[Union[str, Path]] = None,
        account: Optional[str] = None,
        mood: str = "luxury",
        video_volume: float = 0.3,
        audio_volume: float = 0.85,
        transition: str = "cut",
        dry_run: bool = False,
    ) -> Path:
        """
        Complete end-to-end assembly pipeline:
        1. Stitches clips into 9:16 vertical video.
        2. Resolves or auto-selects appropriate soundtrack from assets/audio/.
        3. Blends video and audio tracks with smooth fading.
        """
        output_file = Path(output_path).resolve()
        output_file.parent.mkdir(parents=True, exist_ok=True)

        valid_clips = [Path(p).resolve() for p in clip_paths if Path(p).exists()]

        # Dry-run or missing clips support: generate mock clips if requested or empty
        if not valid_clips and dry_run:
            print("[VideoAssembler] Dry-run mode: generating mock clips for assembly test...")
            mock_dir = output_file.parent / "_mock_clips"
            mock_dir.mkdir(parents=True, exist_ok=True)
            valid_clips = [
                self.create_mock_clip(mock_dir / f"mock_shot_{i+1:02d}.mp4", duration=8.0, text=f"Shot {i+1}")
                for i in range(4)
            ]

        if not valid_clips:
            raise ValueError(f"No valid video clips found to assemble into {output_file}.")

        print(f"[VideoAssembler] Stitching {len(valid_clips)} clips into 9:16 vertical Reel ({self.target_width}x{self.target_height})...")

        # Step 1: Stitch video clips
        temp_stitched = output_file.parent / f"_temp_stitched_{os.getpid()}.mp4"
        try:
            self.stitch_clips(valid_clips, temp_stitched, transition=transition)

            # Step 2: Determine audio soundtrack
            selected_audio = Path(audio_path).resolve() if audio_path else None
            if not selected_audio or not selected_audio.exists():
                selected_audio = self.auto_select_soundtrack(account=account, mood=mood)

            if selected_audio and selected_audio.exists():
                print(f"[VideoAssembler] Overlaying soundtrack: {selected_audio.name} (volume={audio_volume})...")
                self.add_audio_track(
                    video_path=temp_stitched,
                    audio_path=selected_audio,
                    output_path=output_file,
                    video_volume=video_volume,
                    audio_volume=audio_volume,
                )
            else:
                print("[VideoAssembler] No soundtrack found or specified; retaining stitched video.")
                shutil.move(str(temp_stitched), str(output_file))

        finally:
            if temp_stitched.exists():
                try:
                    temp_stitched.unlink()
                except Exception:
                    pass

        print(f"[VideoAssembler] ✅ Successfully assembled final Reel: {output_file} ({output_file.stat().st_size} bytes)")
        return output_file

    def assemble_from_manifest(
        self,
        manifest_path: Union[str, Path],
        audio_track: Optional[Union[str, Path]] = None,
        output_filename: Optional[str] = None,
        stage_for_publishing: bool = False,
    ) -> Path:
        """
        Assemble a complete 9:16 vertical Reel directly from a create_video_reel.py manifest.json.
        """
        manifest_file = Path(manifest_path).resolve()
        if not manifest_file.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_file}")

        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        project_dir = manifest_file.parent
        account = manifest.get("account", "brand_beta")
        project_id = manifest.get("project_id", "reel")
        audio_mood = manifest.get("audio_mood", "luxury")

        # Resolve shot paths
        shot_paths: List[Path] = []
        for s in manifest.get("shots", []):
            abs_p = s.get("absolute_path")
            if abs_p and Path(abs_p).exists():
                shot_paths.append(Path(abs_p))
            else:
                rel_p = s.get("relative_path")
                if rel_p and (project_dir / rel_p).exists():
                    shot_paths.append(project_dir / rel_p)

        if not shot_paths:
            raise FileNotFoundError(f"No shot clip files found in manifest: {manifest_file}")

        # Destination path
        out_name = output_filename or f"assembled_reel_{account}_{project_id}.mp4"
        dest_video = project_dir / out_name

        # Resolve audio
        selected_audio = audio_track or manifest.get("assembly", {}).get("audio_track")
        if selected_audio and not Path(selected_audio).exists():
            selected_audio = None

        final_path = self.assemble_reel(
            clip_paths=shot_paths,
            output_path=dest_video,
            audio_path=selected_audio,
            account=account,
            mood=audio_mood,
        )

        # Update manifest with assembled output video
        if "assembly" not in manifest or not isinstance(manifest["assembly"], dict):
            manifest["assembly"] = {}
        manifest["assembly"]["output_video"] = str(final_path)
        manifest["assembly"]["assembled_at"] = str(Path(final_path).stat().st_mtime)

        try:
            with open(manifest_file, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        except Exception as e:
            print(f"[VideoAssembler] Warning updating manifest ({e})")

        if stage_for_publishing:
            from scripts.stage_reel_for_publishing import stage_reel
            stage_reel(account=account, reel_path=final_path)

        return final_path

    # -------------------------------------------------------------------------
    # Mock / Testing Clip Generator
    # -------------------------------------------------------------------------
    def create_mock_clip(
        self,
        output_path: Union[str, Path],
        duration: float = 8.0,
        text: str = "Resrise Studio Scene",
        color: Tuple[int, int, int] = (25, 25, 30),
    ) -> Path:
        """
        Create a synthetic 9:16 MP4 video clip (useful for dry-run testing
        when AI video generation is not executed).
        """
        output_file = Path(output_path).resolve()
        output_file.parent.mkdir(parents=True, exist_ok=True)
        w, h = self.target_width, self.target_height

        if self.ffmpeg_bin:
            # Ultra-fast generation using FFmpeg lavfi color + silent audio
            hex_color = f"0x{color[0]:02x}{color[1]:02x}{color[2]:02x}"
            cmd = [
                self.ffmpeg_bin, "-y",
                "-f", "lavfi",
                "-i", f"color=c={hex_color}:s={w}x{h}:d={duration}:r={self.fps}",
                "-f", "lavfi",
                "-i", f"anullsrc=channel_layout=stereo:sample_rate=44100",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-t", f"{duration}",
                str(output_file),
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0 and output_file.exists() and output_file.stat().st_size > 0:
                return output_file

        if HAS_OPENCV:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_file), fourcc, self.fps, (w, h))
            total_frames = int(duration * self.fps)
            base_frame = np.full((h, w, 3), color, dtype=np.uint8)
            cv2.putText(
                base_frame, text, (w // 8, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA
            )
            for _ in range(total_frames):
                writer.write(base_frame)
            writer.release()
            return output_file

        raise RuntimeError("Cannot generate mock clip without FFmpeg or OpenCV.")


# -----------------------------------------------------------------------------
# Module Convenience Functions
# -----------------------------------------------------------------------------
def assemble_reel(
    clip_paths: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
    audio_path: Optional[Union[str, Path]] = None,
    account: Optional[str] = None,
    mood: str = "luxury",
    audio_volume: float = 0.85,
    video_volume: float = 0.3,
    transition: str = "cut",
    dry_run: bool = False,
) -> Path:
    """Convenience wrapper for assembling video clips into a 9:16 Reel."""
    assembler = VideoAssembler()
    return assembler.assemble_reel(
        clip_paths=clip_paths,
        output_path=output_path,
        audio_path=audio_path,
        account=account,
        mood=mood,
        audio_volume=audio_volume,
        video_volume=video_volume,
        transition=transition,
        dry_run=dry_run,
    )


# -----------------------------------------------------------------------------
# CLI Entry Point
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Resrise Studio - Video Reel Assembler & Audio Synchronizer"
    )
    parser.add_argument("--clips", nargs="+", help="Paths to video clips to stitch (ordered)")
    parser.add_argument("--clips-dir", type=str, help="Directory containing clip .mp4 files")
    parser.add_argument("--output", type=str, required=True, help="Destination output .mp4 path")
    parser.add_argument("--audio", type=str, help="Path to background audio file")
    parser.add_argument("--account", type=str, help="Instagram account handle for aesthetic soundtrack selection")
    parser.add_argument("--mood", type=str, default="luxury", choices=["luxury", "ethnic", "cinematic"], help="Soundtrack mood")
    parser.add_argument("--audio-volume", type=float, default=0.85, help="Soundtrack volume (0.0 to 1.0)")
    parser.add_argument("--video-volume", type=float, default=0.3, help="Original video audio volume (0.0 to 1.0)")
    parser.add_argument("--dry-run", action="store_true", help="Generate mock clips and test pipeline")

    args = parser.parse_args()

    clips = []
    if args.clips:
        clips = [Path(p) for p in args.clips]
    elif args.clips_dir and os.path.exists(args.clips_dir):
        clips = sorted(Path(args.clips_dir).glob("*.mp4"))

    if not clips and not args.dry_run:
        print("Error: Must provide --clips, --clips-dir, or use --dry-run.")
        sys.exit(1)

    output = assemble_reel(
        clip_paths=clips,
        output_path=args.output,
        audio_path=args.audio,
        account=args.account,
        mood=args.mood,
        audio_volume=args.audio_volume,
        video_volume=args.video_volume,
        dry_run=args.dry_run,
    )
    print(f"Assembly completed successfully: {output}")


if __name__ == "__main__":
    main()
