import pytest
from pydantic import ValidationError

from veo_mcp_server.models import (
    AspectRatio,
    Backend,
    EditRequest,
    ExtendRequest,
    Feature,
    GenerateRequest,
    ModelSpec,
    PersonGeneration,
    ReferenceImage,
    ReferenceImageType,
    Resolution,
    UnsupportedFeatureError,
    VideoGenerationError,
    validate_generate_request,
    validate_source,
)

FULL = ModelSpec(
    id="full",
    name="Full",
    backend=Backend.VERTEX,
    description="supports everything",
    features=tuple(Feature),
    durations=(4, 6, 8),
    default_duration=8,
    resolutions=(Resolution.HD_720P, Resolution.FHD_1080P),
    max_videos=4,
    max_reference_images=3,
    reference_image_types=(ReferenceImageType.ASSET,),
    supports_negative_prompt=True,
    supports_seed=True,
    supports_person_generation=True,
    supports_audio_toggle=True,
    supports_enhance_prompt=True,
)
MINIMAL = ModelSpec(
    id="minimal",
    name="Minimal",
    backend=Backend.OMNI,
    description="text only",
    features=(Feature.TEXT_TO_VIDEO,),
    durations=(5,),
    default_duration=5,
    resolutions=(Resolution.HD_720P,),
    aspect_ratios=(AspectRatio.LANDSCAPE,),
)


def req(**kwargs) -> GenerateRequest:
    return GenerateRequest(prompt="p", model="m", **kwargs)


def ref(kind=ReferenceImageType.ASSET) -> ReferenceImage:
    return ReferenceImage(image_path="/r.png", reference_type=kind)


def test_defaults_pass():
    validate_generate_request(FULL, req())
    validate_generate_request(MINIMAL, req())


def test_everything_allowed_on_full_spec():
    validate_generate_request(
        FULL,
        req(
            aspect_ratio=AspectRatio.PORTRAIT,
            resolution=Resolution.FHD_1080P,
            duration_seconds=6,
            number_of_videos=4,
            negative_prompt="n",
            seed=1,
            person_generation=PersonGeneration.ALLOW_ADULT,
            generate_audio=False,
            enhance_prompt=True,
            image_path="/a.png",
            last_frame_path="/b.png",
        ),
    )
    validate_generate_request(FULL, req(reference_images=[ref(), ref(), ref()]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"aspect_ratio": AspectRatio.PORTRAIT}, "aspect ratios: 16:9"),
        ({"resolution": Resolution.UHD_4K}, "resolutions: 720p"),
        ({"duration_seconds": 8}, "durations (seconds): 5"),
        ({"number_of_videos": 2}, "at most 1 video"),
        ({"negative_prompt": "x"}, "negative_prompt"),
        ({"seed": 3}, "seed"),
        ({"person_generation": PersonGeneration.ALLOW_ALL}, "person_generation"),
        ({"generate_audio": True}, "audio"),
        ({"enhance_prompt": False}, "enhance_prompt"),
        ({"image_path": "/a.png"}, "image-to-video"),
        ({"reference_images": [ReferenceImage(image_path="/r.png")]}, "reference images"),
    ],
)
def test_unsupported_on_minimal(kwargs, message):
    with pytest.raises(UnsupportedFeatureError) as exc:
        validate_generate_request(MINIMAL, req(**kwargs))
    assert message in str(exc.value)
    assert "minimal" in str(exc.value)


def test_falsy_optionals_are_not_requests():
    # An empty negative prompt is "not given"; seed=0 is a real seed.
    validate_generate_request(MINIMAL, req(negative_prompt=""))
    with pytest.raises(UnsupportedFeatureError):
        validate_generate_request(MINIMAL, req(seed=0))


def test_last_frame_requires_first_frame():
    with pytest.raises(VideoGenerationError, match="requires image_path"):
        validate_generate_request(FULL, req(last_frame_path="/b.png"))


def test_last_frame_needs_feature():
    spec = FULL.model_copy(update={"features": (Feature.TEXT_TO_VIDEO, Feature.IMAGE_TO_VIDEO)})
    with pytest.raises(UnsupportedFeatureError, match="first/last frame"):
        validate_generate_request(spec, req(image_path="/a.png", last_frame_path="/b.png"))


def test_too_many_reference_images():
    with pytest.raises(UnsupportedFeatureError, match="at most 3 reference images"):
        validate_generate_request(FULL, req(reference_images=[ref()] * 4))


def test_reference_type_not_supported():
    with pytest.raises(UnsupportedFeatureError, match="reference types: asset"):
        validate_generate_request(FULL, req(reference_images=[ref(ReferenceImageType.STYLE)]))


def test_reference_images_and_first_frame_are_exclusive():
    with pytest.raises(VideoGenerationError, match="not both"):
        validate_generate_request(FULL, req(image_path="/a.png", reference_images=[ref()]))


def test_request_field_validation():
    with pytest.raises(ValidationError):
        GenerateRequest(prompt="", model="m")
    with pytest.raises(ValidationError):
        req(number_of_videos=0)
    with pytest.raises(ValidationError):
        req(aspect_ratio="4:3")


@pytest.mark.parametrize("cls", [ExtendRequest, EditRequest])
def test_validate_source(cls):
    validate_source(cls(prompt="p", model="m", source_id="s"))
    validate_source(cls(prompt="p", model="m", video_path="/v.mp4"))
    for bad in ({}, {"source_id": "s", "video_path": "/v.mp4"}, {"source_id": "", "video_path": ""}):
        with pytest.raises(VideoGenerationError, match="exactly one"):
            validate_source(cls(prompt="p", model="m", **bad))


def test_model_spec_is_frozen_and_has():
    assert MINIMAL.has(Feature.TEXT_TO_VIDEO)
    assert not MINIMAL.has(Feature.EDIT)
    with pytest.raises(ValidationError):
        MINIMAL.id = "other"  # type: ignore[misc]
