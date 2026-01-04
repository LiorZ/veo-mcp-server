import logging
import os
from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import Context, FastMCP
from pydantic import Field

from veo_mcp_server.core import (
    create_client,
    extend_video,
    generate_video_from_image,
    generate_video_from_text,
    generate_video_with_references,
)
from veo_mcp_server.models import (
    AspectRatio,
    Duration,
    ExtendVideoRequest,
    ImageToVideoRequest,
    ReferenceImageConfig,
    ReferenceImageVideoRequest,
    Resolution,
    VeoModel,
    VideoGenerationRequest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

mcp = FastMCP("veo-mcp-server")

OUTPUT_DIRECTORY = Path(os.environ.get("VEO_OUTPUT_DIR", "./generated_videos"))


def get_client():
    api_key = os.environ.get("GOOGLE_API_KEY")
    return create_client(api_key)


def ensure_output_directory() -> Path:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIRECTORY


@mcp.tool()
async def generate_video(
    ctx: Context,
    prompt: Annotated[str, Field(description="Text description of the video to generate")],
    model: Annotated[str, Field(description="Veo model to use")] = VeoModel.VEO_3_1_PREVIEW,
    aspect_ratio: Annotated[
        str, Field(description="Video aspect ratio: '16:9' or '9:16'")
    ] = AspectRatio.LANDSCAPE,
    duration_seconds: Annotated[
        str, Field(description="Video duration: '4', '6', or '8' seconds")
    ] = Duration.LONG_8S,
    resolution: Annotated[
        str, Field(description="Video resolution: '720p' or '1080p'")
    ] = Resolution.HD_720P,
    negative_prompt: Annotated[
        str | None, Field(description="Elements to exclude from the video")
    ] = None,
    number_of_videos: Annotated[
        int, Field(description="Number of videos to generate (1-4)", ge=1, le=4)
    ] = 1,
) -> dict:
    """Generate video from a text prompt using Google Veo.

    Creates AI-generated video based on the provided text description.
    Videos are saved to the configured output directory.
    Generation typically takes 11 seconds to 6 minutes.
    """
    client = get_client()
    output_dir = ensure_output_directory()

    async def progress_callback(progress: float, message: str):
        await ctx.report_progress(progress=progress, message=message)

    request = VideoGenerationRequest(
        prompt=prompt,
        model=VeoModel(model),
        aspect_ratio=AspectRatio(aspect_ratio),
        duration_seconds=Duration(duration_seconds),
        resolution=Resolution(resolution),
        negative_prompt=negative_prompt,
        number_of_videos=number_of_videos,
    )

    await ctx.info(f"Starting video generation with model {model}")

    results = await generate_video_from_text(
        client=client,
        request=request,
        output_directory=output_dir,
        progress_callback=progress_callback,
    )

    return {
        "status": "success",
        "videos": [
            {
                "path": r.video_path,
                "duration_seconds": r.duration_seconds,
                "model": r.model_used,
            }
            for r in results
        ],
    }


@mcp.tool()
async def animate_image(
    ctx: Context,
    prompt: Annotated[str, Field(description="Text description of the animation")],
    image_path: Annotated[str, Field(description="Path to the source image to animate")],
    model: Annotated[str, Field(description="Veo model to use")] = VeoModel.VEO_3_1_PREVIEW,
    aspect_ratio: Annotated[
        str, Field(description="Video aspect ratio: '16:9' or '9:16'")
    ] = AspectRatio.LANDSCAPE,
    duration_seconds: Annotated[
        str, Field(description="Video duration: '4', '6', or '8' seconds")
    ] = Duration.LONG_8S,
    resolution: Annotated[
        str, Field(description="Video resolution: '720p' or '1080p'")
    ] = Resolution.HD_720P,
    negative_prompt: Annotated[
        str | None, Field(description="Elements to exclude from the video")
    ] = None,
    last_frame_path: Annotated[
        str | None, Field(description="Optional path to image for final frame interpolation")
    ] = None,
) -> dict:
    """Animate a static image into video using Google Veo.

    Creates video that animates the provided image based on the text prompt.
    Optionally specify a last frame for first-to-last frame interpolation.
    """
    client = get_client()
    output_dir = ensure_output_directory()

    async def progress_callback(progress: float, message: str):
        await ctx.report_progress(progress=progress, message=message)

    request = ImageToVideoRequest(
        prompt=prompt,
        image_path=image_path,
        model=VeoModel(model),
        aspect_ratio=AspectRatio(aspect_ratio),
        duration_seconds=Duration(duration_seconds),
        resolution=Resolution(resolution),
        negative_prompt=negative_prompt,
        last_frame_path=last_frame_path,
    )

    await ctx.info(f"Starting image animation with model {model}")

    result = await generate_video_from_image(
        client=client,
        request=request,
        output_directory=output_dir,
        progress_callback=progress_callback,
    )

    return {
        "status": "success",
        "video": {
            "path": result.video_path,
            "duration_seconds": result.duration_seconds,
            "model": result.model_used,
        },
    }


@mcp.tool()
async def extend_video_clip(
    ctx: Context,
    prompt: Annotated[str, Field(description="Text description for the video extension")],
    video_path: Annotated[str, Field(description="Path to the source video to extend")],
    model: Annotated[str, Field(description="Veo model to use")] = VeoModel.VEO_3_1_PREVIEW,
    resolution: Annotated[
        str, Field(description="Video resolution: '720p' or '1080p'")
    ] = Resolution.HD_720P,
) -> dict:
    """Extend an existing video with additional generated content.

    Creates a new video segment that continues from the source video.
    The extension is based on the final second of the source video.
    Only available with Veo 3.1 models.
    """
    client = get_client()
    output_dir = ensure_output_directory()

    async def progress_callback(progress: float, message: str):
        await ctx.report_progress(progress=progress, message=message)

    request = ExtendVideoRequest(
        prompt=prompt,
        video_path=video_path,
        model=VeoModel(model),
        resolution=Resolution(resolution),
    )

    await ctx.info(f"Starting video extension with model {model}")

    result = await extend_video(
        client=client,
        request=request,
        output_directory=output_dir,
        progress_callback=progress_callback,
    )

    return {
        "status": "success",
        "video": {
            "path": result.video_path,
            "duration_seconds": result.duration_seconds,
            "model": result.model_used,
        },
    }


@mcp.tool()
async def generate_video_with_style(
    ctx: Context,
    prompt: Annotated[str, Field(description="Text description of the video to generate")],
    reference_image_paths: Annotated[
        list[str], Field(description="List of image paths for style/character reference (1-3 images)")
    ],
    reference_types: Annotated[
        list[str], Field(description="Type for each reference: 'asset' or 'style'")
    ]
    | None = None,
    model: Annotated[str, Field(description="Veo model to use")] = VeoModel.VEO_3_1_PREVIEW,
    aspect_ratio: Annotated[
        str, Field(description="Video aspect ratio: '16:9' or '9:16'")
    ] = AspectRatio.LANDSCAPE,
    duration_seconds: Annotated[
        str, Field(description="Video duration: '4', '6', or '8' seconds")
    ] = Duration.LONG_8S,
    resolution: Annotated[
        str, Field(description="Video resolution: '720p' or '1080p'")
    ] = Resolution.HD_720P,
    negative_prompt: Annotated[
        str | None, Field(description="Elements to exclude from the video")
    ] = None,
) -> dict:
    """Generate video using reference images for style or character consistency.

    Uses up to 3 reference images to guide the video generation.
    Reference types can be 'asset' (for objects/characters) or 'style' (for visual style).
    Only available with Veo 3.1 models.
    """
    client = get_client()
    output_dir = ensure_output_directory()

    if reference_types is None:
        reference_types = ["asset"] * len(reference_image_paths)

    if len(reference_image_paths) > 3:
        return {"status": "error", "message": "Maximum 3 reference images allowed"}

    if len(reference_types) != len(reference_image_paths):
        return {
            "status": "error",
            "message": "reference_types must match reference_image_paths length",
        }

    async def progress_callback(progress: float, message: str):
        await ctx.report_progress(progress=progress, message=message)

    reference_configs = [
        ReferenceImageConfig(image_path=path, reference_type=ref_type)
        for path, ref_type in zip(reference_image_paths, reference_types)
    ]

    request = ReferenceImageVideoRequest(
        prompt=prompt,
        reference_images=reference_configs,
        model=VeoModel(model),
        aspect_ratio=AspectRatio(aspect_ratio),
        duration_seconds=Duration(duration_seconds),
        resolution=Resolution(resolution),
        negative_prompt=negative_prompt,
    )

    await ctx.info(f"Starting styled video generation with model {model}")

    result = await generate_video_with_references(
        client=client,
        request=request,
        output_directory=output_dir,
        progress_callback=progress_callback,
    )

    return {
        "status": "success",
        "video": {
            "path": result.video_path,
            "duration_seconds": result.duration_seconds,
            "model": result.model_used,
        },
    }


@mcp.tool()
async def list_veo_models() -> dict:
    """List all available Veo models and their capabilities.

    Returns information about each model including features,
    supported durations, and recommended use cases.
    """
    return {
        "models": [
            {
                "id": VeoModel.VEO_3_1_PREVIEW,
                "name": "Veo 3.1 Preview",
                "features": [
                    "text-to-video",
                    "image-to-video",
                    "video-extension",
                    "reference-images",
                    "interpolation",
                    "native-audio",
                ],
                "description": "Latest model with reference images and scene extension support",
            },
            {
                "id": VeoModel.VEO_3_1_FAST_PREVIEW,
                "name": "Veo 3.1 Fast Preview",
                "features": [
                    "text-to-video",
                    "image-to-video",
                    "video-extension",
                    "reference-images",
                    "interpolation",
                    "native-audio",
                ],
                "description": "Speed-optimized version of Veo 3.1",
            },
            {
                "id": VeoModel.VEO_3_0,
                "name": "Veo 3.0",
                "features": ["text-to-video", "image-to-video", "native-audio"],
                "description": "Stable production model with native audio",
            },
            {
                "id": VeoModel.VEO_3_0_FAST,
                "name": "Veo 3.0 Fast",
                "features": ["text-to-video", "image-to-video", "native-audio"],
                "description": "Fast stable version of Veo 3.0",
            },
            {
                "id": VeoModel.VEO_2_0,
                "name": "Veo 2.0",
                "features": ["text-to-video", "image-to-video"],
                "description": "Basic video generation model",
            },
        ],
    }


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
