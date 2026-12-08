"""Resrise Studio - Video Director & Storyboarding Engine (Phase 2).

Provides programmatic storyboarding, shot list templating, dual-conditioning
prompt recipes (garment + character face), and Google Flow / Veo prompt generation
for autonomous vertical video reels (9:16).
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Optional logger support
try:
    from .logging import get_logger
    logger = get_logger("resrise.video_director")
except Exception:
    import logging
    logger = logging.getLogger("resrise.video_director")


class ShotType(str, Enum):
    """Core shot types for viral vertical fashion reels."""
    HOOK = "hook"
    WIDE_WALK = "wide_walk"
    MACRO_DETAIL = "macro_detail"
    PAN = "pan"
    FINAL_POSE = "final_pose"
    MEDIUM_TRACKING = "medium_tracking"
    REVEAL = "reveal"


class StyleGenre(str, Enum):
    """Fashion aesthetics and cultural genres supported by the studio."""
    ETHNIC_WEAR = "ethnic_wear"
    WESTERN_LUXURY = "western_luxury"
    MENSWEAR_CLASSIC = "menswear_classic"


class CameraMotion(str, Enum):
    """Cinematic camera trajectories optimized for AI video generation."""
    SLOW_ZOOM_IN = "slow_zoom_in"
    DOLLY_FORWARD = "dolly_forward"
    PAN_UP = "pan_up"
    PAN_ACROSS = "pan_across"
    ORBIT_ARC = "orbit_arc"
    LOW_ANGLE_TRACK = "low_angle_track"
    HANDHELD_ORGANIC = "handheld_organic"
    RACK_FOCUS = "rack_focus"
    STATIC_GLIDE = "static_glide"


@dataclass
class DualConditioningSpec:
    """Multi-modal dual-conditioning specification preserving face & garment."""
    face_anchor_path: Optional[str] = None
    garment_image_path: Optional[str] = None
    face_weight: float = 0.95
    garment_weight: float = 0.88
    prompt_syntax: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ShotSpec:
    """Detailed specification for an individual video shot."""
    shot_index: int
    shot_type: ShotType
    duration_sec: float = 8.0
    framing: str = ""
    camera_motion: CameraMotion = CameraMotion.SLOW_ZOOM_IN
    action_description: str = ""
    camera_and_lens: str = ""
    lighting_and_atmosphere: str = ""
    veo_prompt: str = ""
    negative_prompt: str = ""
    dual_conditioning: DualConditioningSpec = field(default_factory=DualConditioningSpec)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["shot_type"] = self.shot_type.value if isinstance(self.shot_type, ShotType) else self.shot_type
        data["camera_motion"] = self.camera_motion.value if isinstance(self.camera_motion, CameraMotion) else self.camera_motion
        return data


@dataclass
class StoryboardPlan:
    """Complete multi-shot storyboard plan for a video reel project."""
    project_id: str
    account: str
    character_name: str
    genre: StyleGenre
    concept_title: str
    garment_description: str
    garment_image_path: Optional[str] = None
    primary_face_anchor: Optional[str] = None
    primary_body_anchor: Optional[str] = None
    shots: List[ShotSpec] = field(default_factory=list)
    total_duration: float = 32.0
    aspect_ratio: str = "9:16"
    resolution: str = "1080x1920"
    fps: int = 24
    audio_mood: str = "Sensual, modern deep-house rhythm, luxury pacing"
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_id": self.project_id,
            "account": self.account,
            "character_name": self.character_name,
            "genre": self.genre.value if isinstance(self.genre, StyleGenre) else self.genre,
            "concept_title": self.concept_title,
            "garment_description": self.garment_description,
            "garment_image_path": self.garment_image_path,
            "primary_face_anchor": self.primary_face_anchor,
            "primary_body_anchor": self.primary_body_anchor,
            "shots": [shot.to_dict() for shot in self.shots],
            "total_duration": self.total_duration,
            "aspect_ratio": self.aspect_ratio,
            "resolution": self.resolution,
            "fps": self.fps,
            "audio_mood": self.audio_mood,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def get_shot(self, index: int) -> Optional[ShotSpec]:
        for shot in self.shots:
            if shot.shot_index == index:
                return shot
        return None

    def get_all_prompts(self) -> List[str]:
        return [shot.veo_prompt for shot in self.shots]

    def save(self, filepath: Union[str, Path]) -> Path:
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return out_path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> StoryboardPlan:
        shots_data = data.get("shots", [])
        shots: List[ShotSpec] = []
        for s in shots_data:
            dual_cond_data = s.get("dual_conditioning", {})
            dual_cond = DualConditioningSpec(
                face_anchor_path=dual_cond_data.get("face_anchor_path"),
                garment_image_path=dual_cond_data.get("garment_image_path"),
                face_weight=dual_cond_data.get("face_weight", 0.95),
                garment_weight=dual_cond_data.get("garment_weight", 0.88),
                prompt_syntax=dual_cond_data.get("prompt_syntax", ""),
            )
            shots.append(ShotSpec(
                shot_index=s.get("shot_index", 1),
                shot_type=ShotType(s.get("shot_type", ShotType.HOOK.value)),
                duration_sec=s.get("duration_sec", 8.0),
                framing=s.get("framing", ""),
                camera_motion=CameraMotion(s.get("camera_motion", CameraMotion.SLOW_ZOOM_IN.value)),
                action_description=s.get("action_description", ""),
                camera_and_lens=s.get("camera_and_lens", ""),
                lighting_and_atmosphere=s.get("lighting_and_atmosphere", ""),
                veo_prompt=s.get("veo_prompt", ""),
                negative_prompt=s.get("negative_prompt", ""),
                dual_conditioning=dual_cond,
                metadata=s.get("metadata", {}),
            ))

        genre_val = data.get("genre", StyleGenre.ETHNIC_WEAR.value)
        try:
            genre = StyleGenre(genre_val)
        except ValueError:
            genre = StyleGenre.ETHNIC_WEAR

        return cls(
            project_id=data.get("project_id", uuid.uuid4().hex[:8]),
            account=data.get("account", ""),
            character_name=data.get("character_name", ""),
            genre=genre,
            concept_title=data.get("concept_title", ""),
            garment_description=data.get("garment_description", ""),
            garment_image_path=data.get("garment_image_path"),
            primary_face_anchor=data.get("primary_face_anchor"),
            primary_body_anchor=data.get("primary_body_anchor"),
            shots=shots,
            total_duration=data.get("total_duration", len(shots) * 8.0),
            aspect_ratio=data.get("aspect_ratio", "9:16"),
            resolution=data.get("resolution", "1080x1920"),
            fps=data.get("fps", 24),
            audio_mood=data.get("audio_mood", "Sensual, modern deep-house rhythm"),
            created_at=data.get("created_at", datetime.now().isoformat()),
            metadata=data.get("metadata", {}),
        )


# ==============================================================================
# Dual-Conditioning Prompt Recipes
# ==============================================================================

class DualConditioningRecipe:
    """Base recipe enforcing consistent face identity and garment fidelity."""

    def __init__(self, genre: StyleGenre):
        self.genre = genre

    def build_prompt(
        self,
        character_name: str,
        face_anchor_desc: str,
        garment_desc: str,
        framing: str,
        camera_motion: CameraMotion,
        action: str,
        camera_lens: str,
        lighting: str,
        environment: str,
    ) -> str:
        """Construct a photorealistic, dual-conditioned prompt string."""
        raise NotImplementedError

    def get_negative_prompt(self) -> str:
        """Standard negative prompt avoiding artifacts, drift, and deformation."""
        return (
            "blurry, low quality, deformed limbs, extra fingers, mutated hands, "
            "plastic skin, cartoon, 3d render, anime, CGI, morphing clothes, "
            "flickering textures, asymmetric eyes, missing pupils, oversaturated, "
            "distorted proportions, jerky movement, camera jitter"
        )


class EthnicWearRecipe(DualConditioningRecipe):
    """Dual-conditioning recipe tailored for Indian royal couture, sarees, and cholis."""

    def __init__(self):
        super().__init__(StyleGenre.ETHNIC_WEAR)

    def build_prompt(
        self,
        character_name: str,
        face_anchor_desc: str,
        garment_desc: str,
        framing: str,
        camera_motion: CameraMotion,
        action: str,
        camera_lens: str,
        lighting: str,
        environment: str,
    ) -> str:
        motion_desc = {
            CameraMotion.SLOW_ZOOM_IN: "slow cinematic push-in towards subject",
            CameraMotion.DOLLY_FORWARD: "smooth stabilized dolly gliding forward",
            CameraMotion.PAN_UP: "graceful vertical pan from intricate hemline upwards to radiant face",
            CameraMotion.PAN_ACROSS: "slow sweeping pan following the sweeping pallu drape",
            CameraMotion.ORBIT_ARC: "gentle 45-degree orbit arc revealing backless choli cut and dori ties",
            CameraMotion.LOW_ANGLE_TRACK: "ground-level tracking shot emphasizing the fluid floor sweep of the pleats",
            CameraMotion.HANDHELD_ORGANIC: "subtle organic handheld movement with realistic breathing",
            CameraMotion.RACK_FOCUS: "smooth rack focus from zari border embroidery to luminous eyes",
            CameraMotion.STATIC_GLIDE: "locked tripod shot with delicate subject motion and fabric flutter",
        }.get(camera_motion, "smooth cinematic camera movement")

        prompt_parts = [
            f"Cinematic 9:16 vertical 8k video of {character_name}.",
            f"Subject appearance: {face_anchor_desc}.",
            f"Wearing authentic royal couture: {garment_desc}.",
            f"Shot composition: {framing}, {motion_desc}.",
            f"Action and movement: {action}, authentic fabric weight and physics with shimmering zari threads and fluid drape sway.",
            f"Optics: {camera_lens}, 24fps film shutter speed, natural shallow depth of field, delicate organic film grain.",
            f"Lighting and environment: {lighting}, set within {environment}.",
            "Masterpiece photorealism, unretouched real human skin pores, micro silver bindi detail, glistening traditional jewelry.",
        ]
        return " ".join(prompt_parts)

    def get_negative_prompt(self) -> str:
        base = super().get_negative_prompt()
        return (
            f"{base}, western casual clothing, jeans, sneakers, t-shirt, "
            "unrealistic fabric physics, floating sari pallu, disconnected jewelry, "
            "western hair highlights, messy draping, modern plastic accessories"
        )


class WesternLuxuryRecipe(DualConditioningRecipe):
    """Dual-conditioning recipe tailored for Parisian tailoring and high fashion."""

    def __init__(self):
        super().__init__(StyleGenre.WESTERN_LUXURY)

    def build_prompt(
        self,
        character_name: str,
        face_anchor_desc: str,
        garment_desc: str,
        framing: str,
        camera_motion: CameraMotion,
        action: str,
        camera_lens: str,
        lighting: str,
        environment: str,
    ) -> str:
        motion_desc = {
            CameraMotion.SLOW_ZOOM_IN: "slow controlled push-in capturing editorial poise",
            CameraMotion.DOLLY_FORWARD: "steadicam tracking backward at model walking pace",
            CameraMotion.PAN_UP: "editorial vertical tilt accentuating statuesque silhouette",
            CameraMotion.PAN_ACROSS: "horizontal tracking across sleek architectural backdrop",
            CameraMotion.ORBIT_ARC: "editorial 60-degree rotational tracking shot around the waistline and silhouette",
            CameraMotion.LOW_ANGLE_TRACK: "low-angle runway perspective highlighting structural tailoring",
            CameraMotion.HANDHELD_ORGANIC: "candid 35mm documentary fashion camera handling",
            CameraMotion.RACK_FOCUS: "rack focus from cashmere/satin weave texture to sharp jawline",
            CameraMotion.STATIC_GLIDE: "statuesque locked frame with effortless natural breeze movement",
        }.get(camera_motion, "smooth high-fashion camera glide")

        prompt_parts = [
            f"Cinematic 9:16 vertical high-fashion editorial video of {character_name}.",
            f"Subject appearance: {face_anchor_desc}.",
            f"Wearing designer luxury garment: {garment_desc}.",
            f"Shot framing: {framing}, {motion_desc}.",
            f"Action: {action}, natural graceful stride, liquid fabric drape responding to movement.",
            f"Camera & optics: {camera_lens}, 24fps cinema standard, creamy bokeh, 35mm Kodak Vision3 color science.",
            f"Environment & lighting: {lighting}, situated in {environment}.",
            "Vogue editorial quality, ultra-sharp facial features, sculpted cheekbones, real natural skin texture.",
        ]
        return " ".join(prompt_parts)

    def get_negative_prompt(self) -> str:
        base = super().get_negative_prompt()
        return (
            f"{base}, messy seams, cheap fabrics, athletic tracksuits, tacky prints, "
            "distorted collarbones, mannequin plastic look, synthetic gloss"
        )


class MenswearClassicRecipe(DualConditioningRecipe):
    """Dual-conditioning recipe tailored for bespoke suiting, bandhgalas, and grooming."""

    def __init__(self):
        super().__init__(StyleGenre.MENSWEAR_CLASSIC)

    def build_prompt(
        self,
        character_name: str,
        face_anchor_desc: str,
        garment_desc: str,
        framing: str,
        camera_motion: CameraMotion,
        action: str,
        camera_lens: str,
        lighting: str,
        environment: str,
    ) -> str:
        motion_desc = {
            CameraMotion.SLOW_ZOOM_IN: "slow measured zoom towards confident masculine expression",
            CameraMotion.DOLLY_FORWARD: "authoritative steady dolly push emphasizing tailored chest and shoulders",
            CameraMotion.PAN_UP: "vertical pan from polished Oxford shoes and trousers up to structured peak lapels",
            CameraMotion.PAN_ACROSS: "pan along bar counter or mahogany study to subject",
            CameraMotion.ORBIT_ARC: "subtle arc revealing bespoke shoulder line and wristwatch cuff detail",
            CameraMotion.LOW_ANGLE_TRACK: "commanding low angle tracking walk",
            CameraMotion.HANDHELD_ORGANIC: "subtle premium documentary camera feel",
            CameraMotion.RACK_FOCUS: "rack focus from chronograph watch/cufflink to confident gaze",
            CameraMotion.STATIC_GLIDE: "commanding locked frame with crisp micro movements",
        }.get(camera_motion, "steady masculine cinematic glide")

        prompt_parts = [
            f"Cinematic 9:16 vertical 8k menswear video portrait of {character_name}.",
            f"Subject appearance: {face_anchor_desc}.",
            f"Wearing bespoke sartorial attire: {garment_desc}.",
            f"Composition: {framing}, {motion_desc}.",
            f"Action: {action}, confident micro-movements, sharp fabric draping without creases.",
            f"Lens & camera: {camera_lens}, 24fps cinematic shutter, Hasselblad medium format color fidelity.",
            f"Lighting & ambiance: {lighting}, inside {environment}.",
            "GQ style authority, perfectly groomed beard texture, realistic masculine skin pores, sharp bespoke tailoring.",
        ]
        return " ".join(prompt_parts)

    def get_negative_prompt(self) -> str:
        base = super().get_negative_prompt()
        return (
            f"{base}, feminine face morph, messy beard, wrinkled cheap suit, "
            "crooked tie, casual flip-flops, cartoonish eyes, oversized hands"
        )


# ==============================================================================
# Shot List Templates
# ==============================================================================

@dataclass
class ShotTemplate:
    """Pre-engineered viral shot archetype template."""
    shot_type: ShotType
    name: str
    default_framing: str
    default_camera_motion: CameraMotion
    action_template: str
    lens_template: str
    lighting_template: str
    environment_template: str


SHOT_TEMPLATES: Dict[StyleGenre, Dict[ShotType, ShotTemplate]] = {
    StyleGenre.ETHNIC_WEAR: {
        ShotType.HOOK: ShotTemplate(
            shot_type=ShotType.HOOK,
            name="Scroll-Stopping Royal Saree Gaze",
            default_framing="Medium close-up bust shot (9:16 vertical)",
            default_camera_motion=CameraMotion.SLOW_ZOOM_IN,
            action_template=(
                "0-3 second immediate scroll-stopping hook: subject gently turns her head over shoulder directly locking eyes with camera with a subtle radiant smile, "
                "holding the embroidered pallu edge, earrings swaying softly in the breeze, instant eye-contact stopping the vertical scroll"
            ),
            lens_template="85mm f/1.4 prime portrait lens, razor sharp focus on luminous amber eyes, dreamy creamy background blur",
            lighting_template="Warm golden hour sunlight catching gold zari embroidery, soft rim lighting accentuating cheekbones",
            environment_template="Royal palace balcony overlooking marble arches and distant courtyard fountains",
        ),
        ShotType.WIDE_WALK: ShotTemplate(
            shot_type=ShotType.WIDE_WALK,
            name="Regal Palace Courtyard Stride",
            default_framing="Full-length 9:16 vertical tracking shot",
            default_camera_motion=CameraMotion.DOLLY_FORWARD,
            action_template=(
                "Subject glides gracefully forward across carved marble floors, "
                "saree pleats fanning and swaying rhythmically with each step, pallu billowing slightly behind"
            ),
            lens_template="50mm f/1.8 cinema lens, stabilized tracking gimbal, natural perspective",
            lighting_template="Directional late-afternoon sunlight casting long regal shadows across palace stone",
            environment_template="Sunlit palace courtyard adorned with handcrafted jharokha windows and reflecting water basin",
        ),
        ShotType.MACRO_DETAIL: ShotTemplate(
            shot_type=ShotType.MACRO_DETAIL,
            name="Artisan Zari & Jewelry Tactile Macro",
            default_framing="Extreme macro close-up (100mm macro)",
            default_camera_motion=CameraMotion.RACK_FOCUS,
            action_template=(
                "Slender manicured fingers gently brush against the intricate gold metallic zari threads "
                "and shimmering silk border, transitioning to reveal glistening kundan bangles"
            ),
            lens_template="100mm f/2.8 Macro cinema lens, razor-thin depth of field, hyper-tactile fabric texture",
            lighting_template="Soft diffused daylight with specular micro-reflections dancing across metallic embroidery",
            environment_template="Architectural palace corridor softly illuminated with ambient oil lamp warmth",
        ),
        ShotType.PAN: ShotTemplate(
            shot_type=ShotType.PAN,
            name="Architectural Saree Drapery Pan",
            default_framing="Full to medium low-angle sweeping pan",
            default_camera_motion=CameraMotion.PAN_UP,
            action_template=(
                "Camera sweeps smoothly upward from the floor-grazing scalloped saree hem along the fitted waistline "
                "and backless choli with silk dori tie strings, reaching her poised profile"
            ),
            lens_template="35mm f/1.8 anamorphic lens style, dynamic vertical tilt",
            lighting_template="Soft diffused warm ambient light bouncing from polished sandstone pillars",
            environment_template="Grand heritage haveli corridor with intricate arches and blooming jasmine flowers",
        ),
        ShotType.FINAL_POSE: ShotTemplate(
            shot_type=ShotType.FINAL_POSE,
            name="Empress Editorial Signature Pose",
            default_framing="Three-quarter medium beauty portrait",
            default_camera_motion=CameraMotion.STATIC_GLIDE,
            action_template=(
                "Subject comes to a poised resting stance, one hand resting lightly on waist, "
                "holding confident direct gaze into camera, micro-blink and gentle calm breath, matching Shot 1 framing for an infinite seamless replay loop"
            ),
            lens_template="85mm f/1.4 luxury portrait lens, pristine bokeh and facial clarity",
            lighting_template="Golden hour side-light sculpting royal jawline and sparkling antique choker necklace",
            environment_template="Sun-drenched marble gazebo framing palace gardens in soft bokeh",
        ),
    },

    StyleGenre.WESTERN_LUXURY: {
        ShotType.HOOK: ShotTemplate(
            shot_type=ShotType.HOOK,
            name="Parisian Chic Dynamic Turn",
            default_framing="Medium close-up bust shot (9:16 vertical)",
            default_camera_motion=CameraMotion.SLOW_ZOOM_IN,
            action_template=(
                "0-3 second immediate scroll-stopping hook: subject turns abruptly yet smoothly towards the lens, hair sweeping back, "
                "holding an intense direct editorial gaze, minimalist gold earring catching crisp morning light, instant scroll-stop retention"
            ),
            lens_template="85mm f/1.4 editorial portrait lens, ultra-shallow depth of field, sharp eyelashes",
            lighting_template="Crisp overcast Parisian morning daylight, soft wrap-around softbox quality",
            environment_template="Haussmannian wrought-iron apartment balcony with Parisian zinc rooftops blurred in background",
        ),
        ShotType.WIDE_WALK: ShotTemplate(
            shot_type=ShotType.WIDE_WALK,
            name="Milan Runway Street Stride",
            default_framing="Full-length 9:16 vertical tracking shot",
            default_camera_motion=CameraMotion.DOLLY_FORWARD,
            action_template=(
                "Model strides confidently along cobblestone pavement, tailored outerwear coat fluttering "
                "open to reveal sleek liquid satin cowl silhouette, effortless statuesque runway tempo"
            ),
            lens_template="50mm f/1.4 high-speed prime lens, fluid steadicam backward track",
            lighting_template="Golden hour directional sunlight glancing off historic stone facades and modern boutique windows",
            environment_template="Milan luxury fashion avenue (Via Montenapoleone) with elegant limestone architecture",
        ),
        ShotType.MACRO_DETAIL: ShotTemplate(
            shot_type=ShotType.MACRO_DETAIL,
            name="Cashmere & Silk Tactile Micro",
            default_framing="Tight macro close-up (100mm macro)",
            default_camera_motion=CameraMotion.RACK_FOCUS,
            action_template=(
                "Camera racks focus across luxurious fabric weave, liquid satin sheen reflecting light, "
                "delicate manicured fingers brushing lapel button detail"
            ),
            lens_template="100mm f/2.8 Macro lens, extreme microscopic texture fidelity, velvety out-of-focus background",
            lighting_template="Neutral studio diffused spotlight with delicate edge highlights",
            environment_template="Minimalist Brutalist gallery interior with polished concrete and muted tones",
        ),
        ShotType.PAN: ShotTemplate(
            shot_type=ShotType.PAN,
            name="Couture Silhouette Sweep",
            default_framing="Low-angle architectural sweeping pan",
            default_camera_motion=CameraMotion.PAN_UP,
            action_template=(
                "Camera pans up from bespoke leather pointed-toe heels along the elongated silhouette and bias-cut drape, "
                "culminating on statuesque neckline and sculpted cheekbones"
            ),
            lens_template="35mm f/1.8 modern prime lens with linear perspective",
            lighting_template="Dramatic architectural natural side light through 20-foot glass windows",
            environment_template="Contemporary art museum corridor with expansive glass and soaring ceilings",
        ),
        ShotType.FINAL_POSE: ShotTemplate(
            shot_type=ShotType.FINAL_POSE,
            name="Vogue Cover Editorial Pause",
            default_framing="Three-quarter medium editorial portrait",
            default_camera_motion=CameraMotion.STATIC_GLIDE,
            action_template=(
                "Model settles into a statuesque high-fashion pause, hands casually placed in tailored pocket, "
                "direct piercing gaze, subtle chin tilt, holding power stance matching Shot 1 for an infinite seamless loop replay"
            ),
            lens_template="85mm f/1.2 prime lens, supreme contrast and edge resolution",
            lighting_template="Refined butterfly beauty lighting with gentle natural fill",
            environment_template="Amalfi coastal terrace at dusk with deep navy Mediterranean water in background",
        ),
    },

    StyleGenre.MENSWEAR_CLASSIC: {
        ShotType.HOOK: ShotTemplate(
            shot_type=ShotType.HOOK,
            name="Sartorial Speakeasy Gaze",
            default_framing="Medium close-up bust shot (9:16 vertical)",
            default_camera_motion=CameraMotion.SLOW_ZOOM_IN,
            action_template=(
                "0-3 second immediate scroll-stopping hook: subject looks up from adjusting his cufflink, locking a sharp confident direct gaze onto camera, "
                "defined jawline and trimmed beard highlighted in warm rim light, instant scroll-stop retention"
            ),
            lens_template="85mm f/1.4 cinema lens, velvety low-light performance, sharp iris reflections",
            lighting_template="Moody warm amber tungsten lighting, deep speakeasy shadows and subtle golden rim",
            environment_template="Exclusive members lounge with dark oak wainscoting and tufted Chesterfield leather",
        ),
        ShotType.WIDE_WALK: ShotTemplate(
            shot_type=ShotType.WIDE_WALK,
            name="Bespoke Executive Walk",
            default_framing="Full-length 9:16 vertical tracking shot",
            default_camera_motion=CameraMotion.DOLLY_FORWARD,
            action_template=(
                "Subject walks purposefully towards camera, hand lightly buttoning double-breasted jacket, "
                "structured shoulders and sharp trouser drape holding clean lines"
            ),
            lens_template="50mm f/1.4 cinema prime, steadicam track, cinematic motion blur",
            lighting_template="Natural high-contrast architectural daylight filtering through industrial floor-to-ceiling windows",
            environment_template="Modern architectural penthouse terrace overlooking city skyline at dusk",
        ),
        ShotType.MACRO_DETAIL: ShotTemplate(
            shot_type=ShotType.MACRO_DETAIL,
            name="Horology & Cloth Craft Macro",
            default_framing="Extreme macro close-up (100mm macro)",
            default_camera_motion=CameraMotion.RACK_FOCUS,
            action_template=(
                "Close-up of fingers adjusting a luxury chronograph watch crown over bespoke shirt cuff, "
                "racking focus to the hand-stitched pick stitching on the suit lapel"
            ),
            lens_template="100mm f/2.8 Macro lens, immaculate detail of wool weave and brushed steel timepiece",
            lighting_template="Soft directional lamp light with subtle metallic specular glints",
            environment_template="Sartorial tailor's workshop bench with tailor's chalk and fabric shears in background",
        ),
        ShotType.PAN: ShotTemplate(
            shot_type=ShotType.PAN,
            name="Tailored Silhouette Sweep",
            default_framing="Low-angle dramatic pan",
            default_camera_motion=CameraMotion.PAN_UP,
            action_template=(
                "Camera pans up from handcrafted leather Oxfords along the sharp trouser crease "
                "and tailored waistline to the folded silk pocket square and masculine profile"
            ),
            lens_template="35mm f/1.8 lens with clean geometric perspective",
            lighting_template="Atmospheric architectural side-lighting carving silhouette against dark background",
            environment_template="Modern minimalist concrete courtyard with dramatic architectural shadows",
        ),
        ShotType.FINAL_POSE: ShotTemplate(
            shot_type=ShotType.FINAL_POSE,
            name="Authority Sartorial Anchor",
            default_framing="Three-quarter medium portrait",
            default_camera_motion=CameraMotion.STATIC_GLIDE,
            action_template=(
                "Subject stands with relaxed poise, hands resting comfortably, slight confident half-smile, "
                "holding commanding eye contact, subtle calm breathing matching Shot 1 for an ideal seamless loop point"
            ),
            lens_template="85mm f/1.4 prime lens, sharp facial features and soft background falloff",
            lighting_template="Rembrandt key light with soft amber fill and subtle hair separation light",
            environment_template="Private library study with warm library lamps and rich textured woodwork",
        ),
    },
}


# ==============================================================================
# Google Flow / Veo Agent Prompt Generator
# ==============================================================================

class GoogleFlowPromptGenerator:
    """Formats prompts and API payloads optimized for Google Flow and Veo models."""

    def __init__(self):
        self.recipes: Dict[StyleGenre, DualConditioningRecipe] = {
            StyleGenre.ETHNIC_WEAR: EthnicWearRecipe(),
            StyleGenre.WESTERN_LUXURY: WesternLuxuryRecipe(),
            StyleGenre.MENSWEAR_CLASSIC: MenswearClassicRecipe(),
        }

    def generate_shot_prompt(
        self,
        genre: StyleGenre,
        character_name: str,
        face_anchor_desc: str,
        garment_desc: str,
        framing: str,
        camera_motion: CameraMotion,
        action: str,
        camera_lens: str,
        lighting: str,
        environment: str,
    ) -> str:
        recipe = self.recipes.get(genre, self.recipes[StyleGenre.ETHNIC_WEAR])
        return recipe.build_prompt(
            character_name=character_name,
            face_anchor_desc=face_anchor_desc,
            garment_desc=garment_desc,
            framing=framing,
            camera_motion=camera_motion,
            action=action,
            camera_lens=camera_lens,
            lighting=lighting,
            environment=environment,
        )

    def get_negative_prompt(self, genre: StyleGenre) -> str:
        recipe = self.recipes.get(genre, self.recipes[StyleGenre.ETHNIC_WEAR])
        return recipe.get_negative_prompt()

    def build_flow_payload(
        self,
        shot: ShotSpec,
        aspect_ratio: str = "9:16",
        resolution: str = "1080x1920",
        fps: int = 24,
    ) -> Dict[str, Any]:
        """Build Google Flow Agent / Veo video generation API request payload."""
        payload: Dict[str, Any] = {
            "prompt": shot.veo_prompt,
            "negative_prompt": shot.negative_prompt,
            "duration_seconds": shot.duration_sec,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "fps": fps,
            "camera_motion": shot.camera_motion.value if isinstance(shot.camera_motion, CameraMotion) else shot.camera_motion,
            "conditioning": {
                "face_weight": shot.dual_conditioning.face_weight,
                "garment_weight": shot.dual_conditioning.garment_weight,
                "face_anchor": shot.dual_conditioning.face_anchor_path,
                "garment_reference": shot.dual_conditioning.garment_image_path,
            },
            "generation_config": {
                "motion_bucket_id": 127,
                "fps": fps,
                "guidance_scale": 7.5,
                "sample_steps": 40,
                "temporal_coherence": "high",
            },
        }
        return payload


# ==============================================================================
# Storyboard Planner
# ==============================================================================

class StoryboardPlanner:
    """Master planner translating garment assets and persona metadata into storyboard reels."""

    DEFAULT_SHOT_ORDER_4 = [
        ShotType.HOOK,
        ShotType.WIDE_WALK,
        ShotType.MACRO_DETAIL,
        ShotType.FINAL_POSE,
    ]

    DEFAULT_SHOT_ORDER_5 = [
        ShotType.HOOK,
        ShotType.WIDE_WALK,
        ShotType.MACRO_DETAIL,
        ShotType.PAN,
        ShotType.FINAL_POSE,
    ]

    def __init__(
        self,
        anchors_dir: Optional[Union[str, Path]] = None,
        accounts_config_path: Optional[Union[str, Path]] = None,
    ):
        self.project_dir = self._find_project_dir()

        if anchors_dir is not None:
            self.anchors_dir = Path(anchors_dir)
        else:
            self.anchors_dir = self.project_dir / "assets" / "reference_anchors"

        if accounts_config_path is not None:
            self.accounts_config_path = Path(accounts_config_path)
        else:
            self.accounts_config_path = self.project_dir / "scripts" / "accounts_config.json"

        self.prompt_generator = GoogleFlowPromptGenerator()
        self._anchor_configs_cache: Dict[str, Dict[str, Any]] = {}
        self._master_anchor_config: Optional[Dict[str, Any]] = None

    def _find_project_dir(self) -> Path:
        """Find the root directory of resrise-studio."""
        current = Path(__file__).resolve().parent
        for p in [current] + list(current.parents):
            if (p / "assets").exists() and (p / "scripts").exists():
                return p
        return Path(os.getcwd())

    def get_master_anchor_config(self) -> Dict[str, Any]:
        """Load master anchor config from assets/reference_anchors/anchor_config.json."""
        if self._master_anchor_config is not None:
            return self._master_anchor_config

        master_path = self.anchors_dir / "anchor_config.json"
        if master_path.exists():
            try:
                with open(master_path, "r", encoding="utf-8") as f:
                    self._master_anchor_config = json.load(f)
                    return self._master_anchor_config
            except Exception as e:
                logger.warning(f"Could not read master anchor config: {e}")

        # Fallback dictionary
        self._master_anchor_config = {
            "supported_accounts": ["brand_alpha", "brand_beta", "creator_primary"],
            "accounts": {},
        }
        return self._master_anchor_config

    def load_anchor_config(self, account: str) -> Dict[str, Any]:
        """Load character anchor metadata from vault."""
        clean_account = account.strip().lstrip("@").lower()
        if clean_account in self._anchor_configs_cache:
            return self._anchor_configs_cache[clean_account]

        config_file = self.anchors_dir / clean_account / "anchor_config.json"
        if config_file.exists():
            try:
                with open(config_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._anchor_configs_cache[clean_account] = data
                    return data
            except Exception as e:
                logger.error(f"Error loading anchor config for {clean_account}: {e}")

        # Synthesize fallback from accounts_config.json if available
        fallback = self._synthesize_fallback_config(clean_account)
        self._anchor_configs_cache[clean_account] = fallback
        return fallback

    def _synthesize_fallback_config(self, account: str) -> Dict[str, Any]:
        """Synthesize config when dedicated file is missing."""
        name_map = {
            "brand_alpha": ("Brand Alpha", StyleGenre.WESTERN_LUXURY),
            "brand_beta": ("Brand Beta", StyleGenre.ETHNIC_WEAR),
            "creator_primary": ("Creator Lead", StyleGenre.MENSWEAR_CLASSIC),
        }
        name, genre = name_map.get(account, (account.capitalize(), StyleGenre.ETHNIC_WEAR))

        return {
            "account": account,
            "name": name,
            "genre": genre.value,
            "physical_appearance": {
                "face_structure": "Symmetrical high cheekbones, elegant jawline",
                "eyes": "Expressive dark brown eyes, natural lashes",
                "skin": "Warm undertone, natural realistic skin pores and texture",
                "hair": "Polished styled dark hair",
            },
            "reference_images": {
                "face_primary": "face_primary.jpg",
            },
            "signature_aesthetic": {
                "visual_style": "Editorial cinematic lighting, 85mm lens, 9:16 vertical",
            },
        }

    def get_available_accounts(self) -> List[str]:
        """List supported account usernames with reference anchors."""
        accounts = []
        if self.anchors_dir.exists():
            for entry in self.anchors_dir.iterdir():
                if entry.is_dir() and not entry.name.startswith("."):
                    accounts.append(entry.name)
        if not accounts:
            accounts = ["brand_alpha", "brand_beta", "creator_primary"]
        return sorted(list(set(accounts)))

    def resolve_anchor_path(self, account: str, image_key: str) -> Optional[str]:
        """Resolve full filesystem path for a character reference anchor."""
        clean_account = account.strip().lstrip("@").lower()
        config = self.load_anchor_config(clean_account)
        ref_images = config.get("reference_images", {})
        filename = ref_images.get(image_key, ref_images.get("face_primary", "face_primary.jpg"))

        target_file = self.anchors_dir / clean_account / filename
        if target_file.exists():
            return str(target_file.resolve())

        # Check references/ directory as fallback
        ref_fallback = self.project_dir / "references" / clean_account.replace("mehraofficial", "").replace("mehra", "").replace("iam", "")
        if ref_fallback.exists():
            for f in ref_fallback.glob("*.jpg"):
                return str(f.resolve())

        return None

    def plan_storyboard(
        self,
        account: str,
        garment_description: str,
        garment_image: Optional[Union[str, Path]] = None,
        prompt: Optional[str] = None,
        num_shots: int = 4,
        duration_per_shot: float = 8.0,
        style_genre: Optional[Union[StyleGenre, str]] = None,
        concept_title: Optional[str] = None,
        resolution: str = "1080x1920",
        fps: int = 24,
    ) -> StoryboardPlan:
        """Generate a complete, professionally directed vertical reel storyboard."""
        clean_account = account.strip().lstrip("@").lower()
        anchor_cfg = self.load_anchor_config(clean_account)

        # Resolve Genre
        if style_genre is not None:
            if isinstance(style_genre, StyleGenre):
                genre = style_genre
            else:
                try:
                    genre = StyleGenre(style_genre.lower())
                except ValueError:
                    genre = StyleGenre.ETHNIC_WEAR
        else:
            genre_str = anchor_cfg.get("genre", "ethnic_wear")
            try:
                genre = StyleGenre(genre_str)
            except ValueError:
                genre = StyleGenre.ETHNIC_WEAR

        character_name = anchor_cfg.get("name", clean_account)

        # Resolve Anchors
        face_anchor_path = self.resolve_anchor_path(clean_account, "face_primary")
        body_anchor_path = self.resolve_anchor_path(clean_account, "body_canonical") or self.resolve_anchor_path(clean_account, "character_sheet")

        garment_img_str = str(Path(garment_image).resolve()) if garment_image and Path(garment_image).exists() else (str(garment_image) if garment_image else None)

        # Face Anchor text description
        phys = anchor_cfg.get("physical_appearance", {})
        face_desc_parts = [
            f"{character_name}",
            phys.get("face_structure", "high cheekbones"),
            phys.get("eyes", "expressive almond eyes"),
            phys.get("skin", "warm natural skin texture with visible pores"),
            phys.get("hair", "dark silky styled hair"),
        ]
        face_desc = ", ".join(face_desc_parts)

        # Determine shot sequence
        shot_types: List[ShotType] = []
        if num_shots == 4:
            shot_types = list(self.DEFAULT_SHOT_ORDER_4)
        elif num_shots == 5:
            shot_types = list(self.DEFAULT_SHOT_ORDER_5)
        elif num_shots <= 0:
            shot_types = [ShotType.HOOK]
        else:
            pool = [
                ShotType.HOOK,
                ShotType.WIDE_WALK,
                ShotType.MACRO_DETAIL,
                ShotType.PAN,
                ShotType.FINAL_POSE,
                ShotType.MEDIUM_TRACKING,
            ]
            for i in range(num_shots):
                shot_types.append(pool[i % len(pool)])

        genre_templates = SHOT_TEMPLATES.get(genre, SHOT_TEMPLATES[StyleGenre.ETHNIC_WEAR])
        shots: List[ShotSpec] = []

        if not concept_title:
            concept_title = f"{character_name} Editorial Reel - {garment_description[:40]}..."

        for idx, shot_type in enumerate(shot_types, start=1):
            tmpl = genre_templates.get(shot_type, genre_templates[ShotType.HOOK])

            # Adjust action if custom user prompt is provided
            action = tmpl.action_template
            if prompt and idx == 1:
                action = f"{action}. Scene concept: {prompt}"

            # Build dual conditioning spec
            dual_cond = DualConditioningSpec(
                face_anchor_path=face_anchor_path,
                garment_image_path=garment_img_str,
                face_weight=0.95,
                garment_weight=0.88,
                prompt_syntax=f"face_anchor:{Path(face_anchor_path).name if face_anchor_path else 'none'} + garment:{Path(garment_img_str).name if garment_img_str else 'none'}",
            )

            # Generate Google Flow / Veo prompt
            veo_prompt = self.prompt_generator.generate_shot_prompt(
                genre=genre,
                character_name=character_name,
                face_anchor_desc=face_desc,
                garment_desc=garment_description,
                framing=tmpl.default_framing,
                camera_motion=tmpl.default_camera_motion,
                action=action,
                camera_lens=tmpl.lens_template,
                lighting=tmpl.lighting_template,
                environment=tmpl.environment_template,
            )

            negative_prompt = self.prompt_generator.get_negative_prompt(genre)

            shot_spec = ShotSpec(
                shot_index=idx,
                shot_type=shot_type,
                duration_sec=duration_per_shot,
                framing=tmpl.default_framing,
                camera_motion=tmpl.default_camera_motion,
                action_description=action,
                camera_and_lens=tmpl.lens_template,
                lighting_and_atmosphere=tmpl.lighting_template,
                veo_prompt=veo_prompt,
                negative_prompt=negative_prompt,
                dual_conditioning=dual_cond,
                metadata={
                    "shot_name": tmpl.name,
                    "environment": tmpl.environment_template,
                },
            )
            shots.append(shot_spec)

        audio_moods = {
            StyleGenre.ETHNIC_WEAR: "Cinematic sitar and ambient bass pads, regal Indian lounge, graceful crescendo",
            StyleGenre.WESTERN_LUXURY: "Sensual minimal deep house, low-tempo runway pulse, high-fashion baseline",
            StyleGenre.MENSWEAR_CLASSIC: "Sophisticated jazz brass, warm Rhodes chords, confident speakeasy tempo",
        }

        total_dur = sum(s.duration_sec for s in shots)
        project_id = f"reel_{clean_account}_{uuid.uuid4().hex[:6]}"

        return StoryboardPlan(
            project_id=project_id,
            account=clean_account,
            character_name=character_name,
            genre=genre,
            concept_title=concept_title,
            garment_description=garment_description,
            garment_image_path=garment_img_str,
            primary_face_anchor=face_anchor_path,
            primary_body_anchor=body_anchor_path,
            shots=shots,
            total_duration=total_dur,
            aspect_ratio="9:16",
            resolution=resolution,
            fps=fps,
            audio_mood=audio_moods.get(genre, "Sensual, modern luxury pacing"),
            metadata={
                "planner_version": "2.1.0",
                "custom_prompt": prompt,
                "anchor_vault_path": str(self.anchors_dir),
                "ranking_signal_alignment": "sends_per_reach_and_watch_time",
                "hook_window_sec": 3.0,
                "loop_optimized": True,
            },
        )

    def export_storyboard_json(self, plan: StoryboardPlan, output_path: Union[str, Path]) -> Path:
        """Export plan to JSON file."""
        return plan.save(output_path)

    def load_storyboard_json(self, json_path: Union[str, Path]) -> StoryboardPlan:
        """Load plan from JSON file."""
        p = Path(json_path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return StoryboardPlan.from_dict(data)


# ==============================================================================
# Helper Functions for Swarm & Pipeline Integration
# ==============================================================================

def create_storyboard(
    account: str,
    garment_description: str,
    garment_image: Optional[Union[str, Path]] = None,
    prompt: Optional[str] = None,
    num_shots: int = 4,
    duration_per_shot: float = 8.0,
    style_genre: Optional[str] = None,
    concept_title: Optional[str] = None,
    output_json: Optional[Union[str, Path]] = None,
) -> StoryboardPlan:
    """Convenience helper to plan and optionally save a storyboard reel."""
    planner = StoryboardPlanner()
    plan = planner.plan_storyboard(
        account=account,
        garment_description=garment_description,
        garment_image=garment_image,
        prompt=prompt,
        num_shots=num_shots,
        duration_per_shot=duration_per_shot,
        style_genre=style_genre,
        concept_title=concept_title,
    )
    if output_json:
        plan.save(output_json)
    return plan


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resrise Studio - Storyboard Planner & Video Director")
    parser.add_argument("--account", type=str, default="brand_beta", help="Account handle")
    parser.add_argument("--garment", type=str, default="Emerald green liquid satin silk saree with scalloped gold zari border", help="Garment description")
    parser.add_argument("--garment-image", type=str, default=None, help="Path to garment image reference")
    parser.add_argument("--prompt", type=str, default=None, help="Custom scene or concept prompt")
    parser.add_argument("--num-shots", type=int, default=4, help="Number of shots (default: 4)")
    parser.add_argument("--duration", type=float, default=8.0, help="Duration per shot in seconds")
    parser.add_argument("--genre", type=str, default=None, help="Genre: ethnic_wear, western_luxury, menswear_classic")
    parser.add_argument("--output", type=str, default=None, help="Output path for storyboard JSON")

    args = parser.parse_args()

    plan = create_storyboard(
        account=args.account,
        garment_description=args.garment,
        garment_image=args.garment_image,
        prompt=args.prompt,
        num_shots=args.num_shots,
        duration_per_shot=args.duration,
        style_genre=args.genre,
        output_json=args.output,
    )

    print(f"\n[Video Director] Generated Storyboard for @{plan.account} ({plan.character_name})")
    print(f"Genre: {plan.genre.value} | Total Shots: {len(plan.shots)} | Duration: {plan.total_duration}s")
    print(f"Garment: {plan.garment_description}")
    print(f"Face Anchor: {plan.primary_face_anchor}\n")

    for shot in plan.shots:
        print(f"--- Shot {shot.shot_index}: {shot.shot_type.value.upper()} ({shot.duration_sec}s) ---")
        print(f"Framing: {shot.framing}")
        print(f"Camera Motion: {shot.camera_motion.value}")
        print(f"Veo Prompt: {shot.veo_prompt[:120]}...\n")

    if args.output:
        print(f"Saved storyboard to: {args.output}")
