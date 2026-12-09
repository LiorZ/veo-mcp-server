"""Shared data models: enums, model capability specs, requests, results, errors.

This module is backend-agnostic. Each backend declares its models as
``ModelSpec`` entries; ``validate_generate_request`` checks a request against
a spec so the same table drives validation and ``list_models`` output.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Backend(StrEnum):
    OMNI = "omni"  # Gemini Omni Flash via the Gemini API (Interactions API)
    VERTEX = "vertex"  # Veo via Vertex AI / Gemini Enterprise Agent Platform


class AspectRatio(StrEnum):
    LANDSCAPE = "16:9"
    PORTRAIT = "9:16"


class Resolution(StrEnum):
    SD_360P = "360p"
    HD_720P = "720p"
    FHD_1080P = "1080p"
    UHD_4K = "4k"


class PersonGeneration(StrEnum):
    ALLOW_ALL = "allow_all"
    ALLOW_ADULT = "allow_adult"
    DONT_ALLOW = "dont_allow"


class ReferenceImageType(StrEnum):
    ASSET = "asset"
    STYLE = "style"


class Feature(StrEnum):
    TEXT_TO_VIDEO = "text-to-video"
    IMAGE_TO_VIDEO = "image-to-video"
    FIRST_LAST_FRAME = "first-last-frame"
    REFERENCE_IMAGES = "reference-images"
    EXTEND = "video-extension"
    EDIT = "video-editing"
    NATIVE_AUDIO = "native-audio"


class VideoGenerationError(Exception):
    """A generation failed. The message is safe to show to the MCP client."""


class UnsupportedFeatureError(VideoGenerationError):
    """The request asks for something the chosen model/backend cannot do."""


class ConfigurationError(VideoGenerationError):
    """The server is missing configuration (credentials, project, ...)."""


class ModelSpec(BaseModel):
    """Capabilities of one model. Single source of truth for validation and listing."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    backend: Backend
    description: str
    features: tuple[Feature, ...]
    # Allowed clip lengths in whole seconds for a plain generation.
    durations: tuple[int, ...]
    default_duration: int
    resolutions: tuple[Resolution, ...]
    aspect_ratios: tuple[AspectRatio, ...] = (AspectRatio.LANDSCAPE, AspectRatio.PORTRAIT)
    max_videos: int = 1
    max_reference_images: int = 0
    reference_image_types: tuple[ReferenceImageType, ...] = ()
    supports_negative_prompt: bool = False
    supports_seed: bool = False
    supports_person_generation: bool = False
    supports_audio_toggle: bool = False
    supports_enhance_prompt: bool = False
    notes: tuple[str, ...] = ()

    def has(self, feature: Feature) -> bool:
        return feature in self.features


class ReferenceImage(BaseModel):
    image_path: str
    reference_type: ReferenceImageType = ReferenceImageType.ASSET


class GenerateRequest(BaseModel):
    """Text-to-video, image-to-video, first/last-frame and reference-image generation.

    Optional fields left as ``None`` mean "use the model's default".
    """

    prompt: str = Field(..., min_length=1, max_length=5000)
    model: str
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE
    resolution: Resolution = Resolution.HD_720P
    duration_seconds: int | None = None
    number_of_videos: int = Field(default=1, ge=1)
    negative_prompt: str | None = None
    seed: int | None = None
    person_generation: PersonGeneration | None = None
    generate_audio: bool | None = None
    enhance_prompt: bool | None = None
    image_path: str | None = None  # first frame
    last_frame_path: str | None = None  # requires image_path
    reference_images: list[ReferenceImage] = Field(default_factory=list)


class ExtendRequest(BaseModel):
    """Continue an existing video. Exactly one of ``source_id`` / ``video_path``."""

    prompt: str = Field(..., min_length=1, max_length=5000)
    model: str
    source_id: str | None = None  # VideoResult.source_id from an earlier call
    video_path: str | None = None  # local file (not every backend accepts this)
    duration_seconds: int | None = None
    resolution: Resolution | None = None


class EditRequest(BaseModel):
    """Change an existing video by instruction. Exactly one of ``source_id`` / ``video_path``."""

    prompt: str = Field(..., min_length=1, max_length=5000)
    model: str
    source_id: str | None = None
    video_path: str | None = None
    resolution: Resolution | None = None


class VideoResult(BaseModel):
    video_path: str
    model: str
    backend: Backend
    prompt: str
    duration_seconds: float | None = None
    # Opaque handle that the same backend accepts as ``source_id`` to extend or
    # edit this video later (Omni: interaction id; Vertex: the video's URI).
    source_id: str | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise UnsupportedFeatureError(message)


def validate_source(request: ExtendRequest | EditRequest) -> None:
    if bool(request.source_id) == bool(request.video_path):
        raise VideoGenerationError("Provide exactly one of source_id or video_path.")


def validate_generate_request(spec: ModelSpec, request: GenerateRequest) -> None:
    """Generic checks of a request against a model's capabilities.

    Raises ``UnsupportedFeatureError`` with a message naming the allowed
    values. Backends add their own cross-field rules on top of this.
    """
    m = spec.id
    _require(
        request.aspect_ratio in spec.aspect_ratios,
        f"{m} supports aspect ratios: {', '.join(spec.aspect_ratios)}.",
    )
    _require(
        request.resolution in spec.resolutions,
        f"{m} supports resolutions: {', '.join(spec.resolutions)}.",
    )
    if request.duration_seconds is not None:
        _require(
            request.duration_seconds in spec.durations,
            f"{m} supports durations (seconds): {', '.join(map(str, spec.durations))}.",
        )
    _require(
        request.number_of_videos <= spec.max_videos,
        f"{m} generates at most {spec.max_videos} video(s) per request.",
    )
    if request.negative_prompt:
        _require(
            spec.supports_negative_prompt,
            f"{m} does not support negative_prompt; describe what to avoid in the prompt instead.",
        )
    if request.seed is not None:
        _require(spec.supports_seed, f"{m} does not support seed.")
    if request.person_generation is not None:
        _require(spec.supports_person_generation, f"{m} does not support person_generation.")
    if request.generate_audio is not None:
        _require(spec.supports_audio_toggle, f"{m} does not support toggling audio.")
    if request.enhance_prompt is not None:
        _require(spec.supports_enhance_prompt, f"{m} does not support enhance_prompt.")
    if request.image_path:
        _require(spec.has(Feature.IMAGE_TO_VIDEO), f"{m} does not support image-to-video.")
    if request.last_frame_path:
        if not request.image_path:
            raise VideoGenerationError("last_frame_path requires image_path (the first frame).")
        _require(
            spec.has(Feature.FIRST_LAST_FRAME),
            f"{m} does not support first/last frame interpolation.",
        )
    if request.reference_images:
        _require(spec.has(Feature.REFERENCE_IMAGES), f"{m} does not support reference images.")
        _require(
            len(request.reference_images) <= spec.max_reference_images,
            f"{m} accepts at most {spec.max_reference_images} reference images.",
        )
        for ref in request.reference_images:
            _require(
                ref.reference_type in spec.reference_image_types,
                f"{m} supports reference types: {', '.join(spec.reference_image_types)}.",
            )
        if request.image_path:
            raise VideoGenerationError(
                "Use either image_path (first frame) or reference_images, not both."
            )
