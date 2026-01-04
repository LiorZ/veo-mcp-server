import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

from google import genai
from google.genai import types

from veo_mcp_server.models import (
    ExtendVideoRequest,
    ImageToVideoRequest,
    ReferenceImageVideoRequest,
    VideoGenerationRequest,
    VideoGenerationResult,
)

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 10
MAX_POLL_ATTEMPTS = 60


class GenAIClient(Protocol):
    @property
    def models(self) -> Any: ...

    @property
    def operations(self) -> Any: ...

    @property
    def files(self) -> Any: ...


def create_client(api_key: str | None = None) -> genai.Client:
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()


def build_video_config(
    negative_prompt: str | None,
    aspect_ratio: str,
    resolution: str,
    duration_seconds: str,
    number_of_videos: int = 1,
    person_generation: str | None = None,
    last_frame: Any | None = None,
    reference_images: list[Any] | None = None,
) -> types.GenerateVideosConfig:
    config_kwargs: dict[str, Any] = {
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "duration_seconds": duration_seconds,
        "number_of_videos": number_of_videos,
    }

    if negative_prompt:
        config_kwargs["negative_prompt"] = negative_prompt
    if person_generation:
        config_kwargs["person_generation"] = person_generation
    if last_frame:
        config_kwargs["last_frame"] = last_frame
    if reference_images:
        config_kwargs["reference_images"] = reference_images

    return types.GenerateVideosConfig(**config_kwargs)


async def poll_operation_until_done(
    client: GenAIClient,
    operation: Any,
    progress_callback: Callable[[float, str], Any] | None = None,
) -> Any:
    poll_count = 0

    while not operation.done:
        if poll_count >= MAX_POLL_ATTEMPTS:
            raise TimeoutError(
                f"Video generation timed out after {MAX_POLL_ATTEMPTS * POLL_INTERVAL_SECONDS} seconds"
            )

        await asyncio.sleep(POLL_INTERVAL_SECONDS)
        operation = client.operations.get(operation)
        poll_count += 1

        progress = min(poll_count / MAX_POLL_ATTEMPTS, 0.99)
        if progress_callback:
            await progress_callback(
                progress, f"Generating video... ({poll_count * POLL_INTERVAL_SECONDS}s elapsed)"
            )

        logger.info(f"Poll {poll_count}: operation.done={operation.done}")

    return operation


def generate_unique_filename(prefix: str, output_directory: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{prefix}_{timestamp}"
    output_path = output_directory / f"{base_name}.mp4"

    counter = 1
    while output_path.exists():
        output_path = output_directory / f"{base_name}_{counter}.mp4"
        counter += 1

    return output_path


async def save_video_to_file(
    client: GenAIClient,
    video: Any,
    output_path: Path,
) -> Path:
    client.files.download(file=video)
    video.save(str(output_path))
    return output_path


async def generate_video_from_text(
    client: GenAIClient,
    request: VideoGenerationRequest,
    output_directory: Path,
    progress_callback: Callable[[float, str], Any] | None = None,
) -> list[VideoGenerationResult]:
    config = build_video_config(
        negative_prompt=request.negative_prompt,
        aspect_ratio=request.aspect_ratio,
        resolution=request.resolution,
        duration_seconds=request.duration_seconds,
        number_of_videos=request.number_of_videos,
        person_generation=request.person_generation,
    )

    operation = client.models.generate_videos(
        model=request.model,
        prompt=request.prompt,
        config=config,
    )

    operation = await poll_operation_until_done(client, operation, progress_callback)

    results: list[VideoGenerationResult] = []
    for generated_video in operation.response.generated_videos:
        output_path = generate_unique_filename("video", output_directory)
        await save_video_to_file(client, generated_video.video, output_path)
        results.append(
            VideoGenerationResult(
                video_path=str(output_path),
                duration_seconds=float(request.duration_seconds),
                model_used=request.model,
                prompt_used=request.prompt,
            )
        )

    return results


async def generate_video_from_image(
    client: GenAIClient,
    request: ImageToVideoRequest,
    output_directory: Path,
    progress_callback: Callable[[float, str], Any] | None = None,
) -> VideoGenerationResult:
    image = types.Image.from_file(request.image_path)

    config_kwargs: dict[str, Any] = {
        "negative_prompt": request.negative_prompt,
        "aspect_ratio": request.aspect_ratio,
        "resolution": request.resolution,
        "duration_seconds": request.duration_seconds,
        "number_of_videos": 1,
        "person_generation": request.person_generation,
    }

    if request.last_frame_path:
        config_kwargs["last_frame"] = types.Image.from_file(request.last_frame_path)

    config = build_video_config(**config_kwargs)

    operation = client.models.generate_videos(
        model=request.model,
        prompt=request.prompt,
        image=image,
        config=config,
    )

    operation = await poll_operation_until_done(client, operation, progress_callback)

    output_path = generate_unique_filename("video_from_image", output_directory)
    generated_video = operation.response.generated_videos[0]
    await save_video_to_file(client, generated_video.video, output_path)

    return VideoGenerationResult(
        video_path=str(output_path),
        duration_seconds=float(request.duration_seconds),
        model_used=request.model,
        prompt_used=request.prompt,
    )


async def extend_video(
    client: GenAIClient,
    request: ExtendVideoRequest,
    output_directory: Path,
    progress_callback: Callable[[float, str], Any] | None = None,
) -> VideoGenerationResult:
    video = types.Video.from_file(request.video_path)

    config = build_video_config(
        negative_prompt=None,
        aspect_ratio="16:9",
        resolution=request.resolution,
        duration_seconds="8",
        number_of_videos=1,
        person_generation=request.person_generation,
    )

    operation = client.models.generate_videos(
        model=request.model,
        prompt=request.prompt,
        video=video,
        config=config,
    )

    operation = await poll_operation_until_done(client, operation, progress_callback)

    output_path = generate_unique_filename("extended_video", output_directory)
    generated_video = operation.response.generated_videos[0]
    await save_video_to_file(client, generated_video.video, output_path)

    return VideoGenerationResult(
        video_path=str(output_path),
        duration_seconds=8.0,
        model_used=request.model,
        prompt_used=request.prompt,
    )


async def generate_video_with_references(
    client: GenAIClient,
    request: ReferenceImageVideoRequest,
    output_directory: Path,
    progress_callback: Callable[[float, str], Any] | None = None,
) -> VideoGenerationResult:
    reference_images = [
        types.VideoGenerationReferenceImage(
            image=types.Image.from_file(ref.image_path),
            reference_type=ref.reference_type,
        )
        for ref in request.reference_images
    ]

    config = build_video_config(
        negative_prompt=request.negative_prompt,
        aspect_ratio=request.aspect_ratio,
        resolution=request.resolution,
        duration_seconds=request.duration_seconds,
        number_of_videos=1,
        person_generation=request.person_generation,
        reference_images=reference_images,
    )

    operation = client.models.generate_videos(
        model=request.model,
        prompt=request.prompt,
        config=config,
    )

    operation = await poll_operation_until_done(client, operation, progress_callback)

    output_path = generate_unique_filename("video_with_style", output_directory)
    generated_video = operation.response.generated_videos[0]
    await save_video_to_file(client, generated_video.video, output_path)

    return VideoGenerationResult(
        video_path=str(output_path),
        duration_seconds=float(request.duration_seconds),
        model_used=request.model,
        prompt_used=request.prompt,
    )
