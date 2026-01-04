from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from veo_mcp_server.core import (
    build_video_config,
    extend_video,
    generate_video_from_image,
    generate_video_from_text,
    generate_video_with_references,
    poll_operation_until_done,
)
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
)


def test_build_video_config():
    config = build_video_config(
        negative_prompt="no blur",
        aspect_ratio="16:9",
        resolution="720p",
        duration_seconds="8",
        number_of_videos=2,
        person_generation="allow_adult",
    )
    assert config is not None


def test_build_video_config_minimal():
    config = build_video_config(
        negative_prompt=None,
        aspect_ratio="16:9",
        resolution="720p",
        duration_seconds="4",
        number_of_videos=1,
    )
    assert config is not None


@pytest.mark.asyncio
async def test_poll_operation_until_done():
    mock_client = Mock()
    mock_operation = Mock(done=False)

    call_count = 0

    def get_operation(op):
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            op.done = True
        return op

    mock_client.operations.get = get_operation

    result = await poll_operation_until_done(mock_client, mock_operation)
    assert result.done is True
    assert call_count >= 2


@pytest.mark.asyncio
async def test_poll_operation_timeout():
    mock_client = Mock()
    mock_operation = Mock(done=False)
    mock_client.operations.get = lambda op: op

    with pytest.raises(TimeoutError):
        await poll_operation_until_done(mock_client, mock_operation)


@pytest.mark.asyncio
async def test_generate_video_from_text(tmp_path):
    mock_client = Mock()
    mock_operation = Mock(done=True)
    mock_video = Mock()
    mock_generated_video = Mock(video=mock_video)
    mock_operation.response.generated_videos = [mock_generated_video]

    mock_client.models.generate_videos = Mock(return_value=mock_operation)
    mock_client.files.download = Mock()
    mock_video.save = Mock()

    request = VideoGenerationRequest(
        prompt="A beautiful landscape",
        model=VeoModel.VEO_3_1_PREVIEW,
        aspect_ratio=AspectRatio.LANDSCAPE,
        duration_seconds=Duration.LONG_8S,
        resolution=Resolution.HD_720P,
        number_of_videos=1,
    )

    results = await generate_video_from_text(mock_client, request, tmp_path)

    assert len(results) == 1
    assert results[0].prompt_used == "A beautiful landscape"
    assert results[0].duration_seconds == 8.0
    assert mock_client.models.generate_videos.called


@pytest.mark.asyncio
async def test_generate_video_from_image(tmp_path, monkeypatch):
    from google.genai import types

    mock_image = Mock()
    monkeypatch.setattr(types.Image, "from_file", Mock(return_value=mock_image))

    mock_client = Mock()
    mock_operation = Mock(done=True)
    mock_video = Mock()
    mock_generated_video = Mock(video=mock_video)
    mock_operation.response.generated_videos = [mock_generated_video]

    mock_client.models.generate_videos = Mock(return_value=mock_operation)
    mock_client.files.download = Mock()
    mock_video.save = Mock()

    request = ImageToVideoRequest(
        prompt="Animate this",
        image_path="/fake/image.jpg",
        model=VeoModel.VEO_3_1_PREVIEW,
        duration_seconds=Duration.MEDIUM_6S,
    )

    result = await generate_video_from_image(mock_client, request, tmp_path)

    assert result.prompt_used == "Animate this"
    assert result.duration_seconds == 6.0
    assert mock_client.models.generate_videos.called


@pytest.mark.asyncio
async def test_extend_video(tmp_path, monkeypatch):
    from google.genai import types

    mock_video = Mock()
    monkeypatch.setattr(types.Video, "from_file", Mock(return_value=mock_video))

    mock_client = Mock()
    mock_operation = Mock(done=True)
    mock_video_result = Mock()
    mock_generated_video = Mock(video=mock_video_result)
    mock_operation.response.generated_videos = [mock_generated_video]

    mock_client.models.generate_videos = Mock(return_value=mock_operation)
    mock_client.files.download = Mock()
    mock_video_result.save = Mock()

    request = ExtendVideoRequest(
        prompt="Continue the story", video_path="/fake/video.mp4", model=VeoModel.VEO_3_1_PREVIEW
    )

    result = await extend_video(mock_client, request, tmp_path)

    assert result.prompt_used == "Continue the story"
    assert result.duration_seconds == 8.0
    assert mock_client.models.generate_videos.called


@pytest.mark.asyncio
async def test_generate_video_with_references(tmp_path, monkeypatch):
    from google.genai import types

    mock_image = Mock()
    monkeypatch.setattr(types.Image, "from_file", Mock(return_value=mock_image))
    monkeypatch.setattr(types, "VideoGenerationReferenceImage", Mock)

    mock_client = Mock()
    mock_operation = Mock(done=True)
    mock_video = Mock()
    mock_generated_video = Mock(video=mock_video)
    mock_operation.response.generated_videos = [mock_generated_video]

    mock_client.models.generate_videos = Mock(return_value=mock_operation)
    mock_client.files.download = Mock()
    mock_video.save = Mock()

    refs = [
        ReferenceImageConfig(image_path="/ref1.jpg", reference_type=ReferenceImageType.ASSET),
        ReferenceImageConfig(image_path="/ref2.jpg", reference_type=ReferenceImageType.STYLE),
    ]

    request = ReferenceImageVideoRequest(
        prompt="Generate styled video",
        reference_images=refs,
        model=VeoModel.VEO_3_1_PREVIEW,
        duration_seconds=Duration.LONG_8S,
    )

    result = await generate_video_with_references(mock_client, request, tmp_path)

    assert result.prompt_used == "Generate styled video"
    assert result.duration_seconds == 8.0
    assert mock_client.models.generate_videos.called
