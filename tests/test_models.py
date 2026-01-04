import pytest
from pydantic import ValidationError

from veo_mcp_server.models import (
    AspectRatio,
    Duration,
    ExtendVideoRequest,
    ImageToVideoRequest,
    ReferenceImageConfig,
    ReferenceImageType,
    ReferenceImageVideoRequest,
    Resolution,
    VeoModel,
    VideoGenerationRequest,
    VideoGenerationResult,
)


def test_video_generation_request_defaults():
    request = VideoGenerationRequest(prompt="A sunset over the ocean")
    assert request.prompt == "A sunset over the ocean"
    assert request.model == VeoModel.VEO_3_1_PREVIEW
    assert request.aspect_ratio == AspectRatio.LANDSCAPE
    assert request.duration_seconds == Duration.LONG_8S
    assert request.resolution == Resolution.HD_720P
    assert request.number_of_videos == 1


def test_video_generation_request_validation():
    with pytest.raises(ValidationError):
        VideoGenerationRequest(prompt="")

    with pytest.raises(ValidationError):
        VideoGenerationRequest(prompt="A" * 6000)

    with pytest.raises(ValidationError):
        VideoGenerationRequest(prompt="test", number_of_videos=0)

    with pytest.raises(ValidationError):
        VideoGenerationRequest(prompt="test", number_of_videos=5)


def test_image_to_video_request():
    request = ImageToVideoRequest(prompt="Animate this image", image_path="/path/to/image.jpg")
    assert request.prompt == "Animate this image"
    assert request.image_path == "/path/to/image.jpg"
    assert request.last_frame_path is None

    request_with_last_frame = ImageToVideoRequest(
        prompt="Animate", image_path="/image.jpg", last_frame_path="/last.jpg"
    )
    assert request_with_last_frame.last_frame_path == "/last.jpg"


def test_extend_video_request():
    request = ExtendVideoRequest(prompt="Continue the video", video_path="/path/to/video.mp4")
    assert request.prompt == "Continue the video"
    assert request.video_path == "/path/to/video.mp4"
    assert request.model == VeoModel.VEO_3_1_PREVIEW


def test_reference_image_config():
    config = ReferenceImageConfig(image_path="/ref.jpg")
    assert config.image_path == "/ref.jpg"
    assert config.reference_type == ReferenceImageType.ASSET

    style_config = ReferenceImageConfig(image_path="/style.jpg", reference_type=ReferenceImageType.STYLE)
    assert style_config.reference_type == ReferenceImageType.STYLE


def test_reference_image_video_request():
    refs = [
        ReferenceImageConfig(image_path="/ref1.jpg"),
        ReferenceImageConfig(image_path="/ref2.jpg", reference_type=ReferenceImageType.STYLE),
    ]
    request = ReferenceImageVideoRequest(prompt="Generate video", reference_images=refs)
    assert len(request.reference_images) == 2
    assert request.reference_images[0].reference_type == ReferenceImageType.ASSET
    assert request.reference_images[1].reference_type == ReferenceImageType.STYLE


def test_reference_image_video_request_validation():
    with pytest.raises(ValidationError):
        ReferenceImageVideoRequest(prompt="test", reference_images=[])

    with pytest.raises(ValidationError):
        refs = [ReferenceImageConfig(image_path=f"/ref{i}.jpg") for i in range(4)]
        ReferenceImageVideoRequest(prompt="test", reference_images=refs)


def test_video_generation_result():
    result = VideoGenerationResult(
        video_path="/output/video.mp4",
        duration_seconds=8.0,
        model_used="veo-3.1-generate-preview",
        prompt_used="A beautiful sunset",
    )
    assert result.video_path == "/output/video.mp4"
    assert result.duration_seconds == 8.0
    assert result.model_used == "veo-3.1-generate-preview"
    assert result.prompt_used == "A beautiful sunset"


def test_enums():
    assert VeoModel.VEO_3_1_PREVIEW == "veo-3.1-generate-preview"
    assert AspectRatio.LANDSCAPE == "16:9"
    assert AspectRatio.PORTRAIT == "9:16"
    assert Resolution.HD_720P == "720p"
    assert Resolution.FHD_1080P == "1080p"
    assert Duration.SHORT_4S == "4"
    assert Duration.MEDIUM_6S == "6"
    assert Duration.LONG_8S == "8"
