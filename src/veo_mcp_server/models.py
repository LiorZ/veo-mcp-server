from enum import StrEnum
from pydantic import BaseModel, Field


class VeoModel(StrEnum):
    VEO_3_1_PREVIEW = "veo-3.1-generate-preview"
    VEO_3_1_FAST_PREVIEW = "veo-3.1-fast-generate-preview"
    VEO_3_0 = "veo-3.0-generate-001"
    VEO_3_0_FAST = "veo-3.0-fast-generate-001"
    VEO_2_0 = "veo-2.0-generate-001"


class AspectRatio(StrEnum):
    LANDSCAPE = "16:9"
    PORTRAIT = "9:16"


class Resolution(StrEnum):
    HD_720P = "720p"
    FHD_1080P = "1080p"


class Duration(StrEnum):
    SHORT_4S = "4"
    MEDIUM_6S = "6"
    LONG_8S = "8"


class PersonGeneration(StrEnum):
    ALLOW_ALL = "allow_all"
    ALLOW_ADULT = "allow_adult"


class ReferenceImageType(StrEnum):
    ASSET = "asset"
    STYLE = "style"


class VideoGenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    model: VeoModel = VeoModel.VEO_3_1_PREVIEW
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE
    duration_seconds: Duration = Duration.LONG_8S
    resolution: Resolution = Resolution.HD_720P
    negative_prompt: str | None = None
    person_generation: PersonGeneration = PersonGeneration.ALLOW_ALL
    number_of_videos: int = Field(default=1, ge=1, le=4)


class ImageToVideoRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    image_path: str
    model: VeoModel = VeoModel.VEO_3_1_PREVIEW
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE
    duration_seconds: Duration = Duration.LONG_8S
    resolution: Resolution = Resolution.HD_720P
    negative_prompt: str | None = None
    person_generation: PersonGeneration = PersonGeneration.ALLOW_ADULT
    last_frame_path: str | None = None


class ExtendVideoRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    video_path: str
    model: VeoModel = VeoModel.VEO_3_1_PREVIEW
    resolution: Resolution = Resolution.HD_720P
    person_generation: PersonGeneration = PersonGeneration.ALLOW_ALL


class ReferenceImageConfig(BaseModel):
    image_path: str
    reference_type: ReferenceImageType = ReferenceImageType.ASSET


class ReferenceImageVideoRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    reference_images: list[ReferenceImageConfig] = Field(..., min_length=1, max_length=3)
    model: VeoModel = VeoModel.VEO_3_1_PREVIEW
    aspect_ratio: AspectRatio = AspectRatio.LANDSCAPE
    duration_seconds: Duration = Duration.LONG_8S
    resolution: Resolution = Resolution.HD_720P
    negative_prompt: str | None = None
    person_generation: PersonGeneration = PersonGeneration.ALLOW_ADULT


class VideoGenerationResult(BaseModel):
    video_path: str
    duration_seconds: float
    model_used: str
    prompt_used: str
