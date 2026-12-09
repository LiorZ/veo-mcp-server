"""MCP server exposing Google video generation (Gemini Omni Flash, Veo 3.1 on Vertex AI).

Tools are thin: they resolve which backend/model to use, build a request model
from ``veo_mcp_server.models``, call the backend and convert the result. Model
capabilities live in each backend's ``ModelSpec`` table, never here.

Logging goes to stderr only: the stdio transport owns stdout.
"""

import logging
import sys
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypeVar

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field, ValidationError

from veo_mcp_server.backends import create_configured_backends
from veo_mcp_server.backends.base import ProgressCallback, Settings, VideoBackend, find_spec
from veo_mcp_server.models import (
    AspectRatio,
    Backend,
    ConfigurationError,
    EditRequest,
    ExtendRequest,
    GenerateRequest,
    ModelSpec,
    PersonGeneration,
    ReferenceImage,
    ReferenceImageType,
    Resolution,
    UnsupportedFeatureError,
    VideoGenerationError,
    VideoResult,
    validate_generate_request,
    validate_source,
)

logger = logging.getLogger("veo_mcp_server")

# How to enable each backend; reported by list_models for unconfigured ones.
BACKEND_SETUP: dict[Backend, str] = {
    Backend.OMNI: "Set GEMINI_API_KEY (or GOOGLE_API_KEY) to enable Gemini Omni Flash.",
    Backend.VERTEX: (
        "Set GOOGLE_CLOUD_PROJECT (and authenticate with Application Default Credentials, "
        "e.g. `gcloud auth application-default login`) to enable Veo 3.1 on Vertex AI."
    ),
}

mcp = MCPServer(
    "veo-mcp-server",
    instructions=(
        "Generate videos with Google models. Call list_models first to see which backends "
        "and models are configured and what each supports. Generation takes minutes. "
        "Results are saved as local MP4 files; pass a result's source_id to "
        "extend_video_clip or edit_video on the same backend to continue working on it."
    ),
)


# --------------------------------------------------------------------------- #
# Settings and backends: created lazily on first use, replaceable in tests.
# --------------------------------------------------------------------------- #

_settings: Settings | None = None
_backends: dict[Backend, VideoBackend] | None = None


def configure(
    settings: Settings | None = None,
    backends: dict[Backend, VideoBackend] | None = None,
) -> None:
    """Replace the cached settings and/or backends (``None`` = read lazily again).

    Tests call this to inject fake backends; ``configure()`` resets everything.
    The first backend in ``backends`` is the default.
    """
    global _settings, _backends
    _settings = settings
    _backends = backends


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.from_env()
    return _settings


def get_backends() -> dict[Backend, VideoBackend]:
    """Configured backends, default first. Created on first call, then cached."""
    global _backends
    if _backends is None:
        _backends = create_configured_backends(get_settings())
        logger.info("Configured backends: %s", ", ".join(_backends))
    return _backends


def _available_ids(backends: dict[Backend, VideoBackend]) -> str:
    return ", ".join(spec.id for b in backends.values() for spec in b.models)


def resolve_model(
    model: str | None = None, backend: Backend | None = None
) -> tuple[VideoBackend, ModelSpec]:
    """Pick the backend and model for a call.

    ``model`` wins and selects its backend; otherwise ``backend`` (or the
    default backend) is used with its default model. A ``model`` that does not
    belong to the given ``backend`` is an error.
    """
    backends = get_backends()
    if backend is not None and backend not in backends:
        configured = ", ".join(backends)
        raise ConfigurationError(
            f"The {backend} backend is not configured (configured: {configured}). "
            f"{BACKEND_SETUP[backend]}"
        )
    if model:
        owner = next(
            (b for b in backends.values() if any(s.id == model for s in b.models)), None
        )
        if owner is None:
            missing = [b for b in Backend if b not in backends]
            hint = (
                " Not configured: " + "; ".join(BACKEND_SETUP[b] for b in missing)
                if missing
                else ""
            )
            raise UnsupportedFeatureError(
                f"Unknown model {model!r}. Available: {_available_ids(backends)}.{hint}"
            )
        if backend is not None and owner.name != backend:
            raise UnsupportedFeatureError(
                f"Model {model!r} belongs to the {owner.name} backend, not {backend}. "
                f"Omit backend or pick a {backend} model."
            )
        return owner, find_spec(owner.models, model)
    chosen = backends[backend] if backend is not None else next(iter(backends.values()))
    return chosen, find_spec(chosen.models, chosen.default_model)


# --------------------------------------------------------------------------- #
# Results, progress and error conversion
# --------------------------------------------------------------------------- #


class VideoInfo(BaseModel):
    path: str = Field(description="Local path of the saved MP4 file.")
    model: str
    backend: Backend
    duration_seconds: float | None = None
    source_id: str | None = Field(
        default=None,
        description="Pass to extend_video_clip / edit_video (same backend) to continue this video.",
    )


class VideoToolResult(BaseModel):
    videos: list[VideoInfo]


def _to_output(results: list[VideoResult]) -> VideoToolResult:
    return VideoToolResult(
        videos=[
            VideoInfo(
                path=r.video_path,
                model=r.model,
                backend=r.backend,
                duration_seconds=r.duration_seconds,
                source_id=r.source_id,
            )
            for r in results
        ]
    )


def _progress_relay(ctx: Context) -> ProgressCallback:
    """Forward backend progress (elapsed seconds + message) to the MCP client.

    There is no meaningful completion fraction, so no total is sent. Clients
    that did not ask for progress simply get nothing.
    """

    async def relay(elapsed_seconds: float, message: str) -> None:
        logger.debug("progress %.0fs: %s", elapsed_seconds, message)
        try:
            await ctx.report_progress(elapsed_seconds, None, message)
        except Exception:  # progress is best effort; never fail the generation
            logger.debug("Could not deliver progress notification", exc_info=True)

    return relay


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "input"
        parts.append(f"{loc}: {err['msg']}")
    return "Invalid request: " + "; ".join(parts)


T = TypeVar("T")


async def _run_tool(name: str, call: Callable[[], Awaitable[T]]) -> T:
    """Run a tool body, converting failures into MCP tool errors (isError)."""
    try:
        return await call()
    except ToolError:
        raise
    except VideoGenerationError as exc:
        raise ToolError(str(exc)) from exc
    except ValidationError as exc:
        raise ToolError(_format_validation_error(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error in tool %s", name)
        raise ToolError(
            f"Unexpected internal error ({type(exc).__name__}); see the server log for details."
        ) from exc


# --------------------------------------------------------------------------- #
# Parameter types
# --------------------------------------------------------------------------- #

Prompt = Annotated[
    str,
    Field(description="What the video should show: subject, action, camera, style, sound."),
]
ModelParam = Annotated[
    str | None,
    Field(
        description=(
            "Model id as shown by list_models; it also selects the backend. "
            "Default: the default model of the chosen backend."
        )
    ),
]
BackendParam = Annotated[
    Backend | None,
    Field(
        description=(
            "Backend to use when model is omitted: 'omni' (Gemini Omni Flash, Gemini API) or "
            "'vertex' (Veo 3.1 on Vertex AI). Default: the first configured backend."
        )
    ),
]
AspectRatioParam = Annotated[AspectRatio, Field(description="Aspect ratio of the video.")]
DurationParam = Annotated[
    int | None,
    Field(
        description=(
            "Clip length in seconds. Omni: 3-15; Vertex Veo: 4, 6 or 8. "
            "Default: the model's default (see list_models)."
        )
    ),
]
ResolutionParam = Annotated[
    Resolution,
    Field(
        description=(
            "Output resolution. Omni: 360p/720p/1080p/4k (1080p and 4k are upscaled); "
            "Vertex: 720p/1080p, 4k on the standard model only."
        )
    ),
]
NegativePromptParam = Annotated[
    str | None,
    Field(
        description="What to avoid. Vertex only; for Omni describe what to avoid in the prompt."
    ),
]
NumberOfVideosParam = Annotated[
    int,
    Field(
        ge=1,
        description="How many videos to generate. Vertex: up to 4; see list_models (max_videos).",
    ),
]
SeedParam = Annotated[
    int | None,
    Field(description="Seed for more repeatable results (Vertex Veo; see list_models)."),
]
PersonGenerationParam = Annotated[
    PersonGeneration | None,
    Field(description="Whether people may be generated (where the model supports it)."),
]
GenerateAudioParam = Annotated[
    bool | None,
    Field(
        description=(
            "Turn native audio on/off where the model supports it. "
            "Omni always produces audio; leave unset."
        )
    ),
]
EnhancePromptParam = Annotated[
    bool | None,
    Field(description="Let the service rewrite the prompt for quality (where supported)."),
]
SourceIdParam = Annotated[
    str | None,
    Field(
        description=(
            "source_id returned by an earlier call on the same backend "
            "(Omni: interaction id; Vertex: video URI). Give this or video_path."
        )
    ),
]
VideoPathParam = Annotated[
    str | None,
    Field(
        description=(
            "Local video file to work on instead of source_id (not every backend accepts "
            "local files). Give this or source_id."
        )
    ),
]
OptionalResolutionParam = Annotated[
    Resolution | None,
    Field(description="Output resolution. Default: the backend's choice for this operation."),
]


async def _generate(
    ctx: Context, model: str | None, backend: Backend | None, **fields: Any
) -> VideoToolResult:
    chosen, spec = resolve_model(model, backend)
    request = GenerateRequest(model=spec.id, **fields)
    validate_generate_request(spec, request)
    logger.info("generate on %s/%s", chosen.name, spec.id)
    results = await chosen.generate(request, get_settings().output_dir, _progress_relay(ctx))
    return _to_output(results)


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


@mcp.tool()
async def generate_video(
    ctx: Context,
    prompt: Prompt,
    model: ModelParam = None,
    backend: BackendParam = None,
    aspect_ratio: AspectRatioParam = AspectRatio.LANDSCAPE,
    duration_seconds: DurationParam = None,
    resolution: ResolutionParam = Resolution.HD_720P,
    negative_prompt: NegativePromptParam = None,
    number_of_videos: NumberOfVideosParam = 1,
    seed: SeedParam = None,
    person_generation: PersonGenerationParam = None,
    generate_audio: GenerateAudioParam = None,
    enhance_prompt: EnhancePromptParam = None,
) -> VideoToolResult:
    """Generate video(s) from a text prompt and save them as MP4 files.

    Takes from tens of seconds to several minutes. Each returned video has a
    local path and a source_id; pass the source_id to extend_video_clip or
    edit_video on the same backend to continue or change that video.
    """
    return await _run_tool(
        "generate_video",
        lambda: _generate(
            ctx,
            model,
            backend,
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            resolution=resolution,
            negative_prompt=negative_prompt,
            number_of_videos=number_of_videos,
            seed=seed,
            person_generation=person_generation,
            generate_audio=generate_audio,
            enhance_prompt=enhance_prompt,
        ),
    )


@mcp.tool()
async def animate_image(
    ctx: Context,
    prompt: Prompt,
    image_path: Annotated[
        str, Field(description="Local image file used as the first frame of the video.")
    ],
    last_frame_path: Annotated[
        str | None,
        Field(
            description=(
                "Optional local image used as the last frame; the video interpolates between "
                "the two. Omni: 3-10 s clips only."
            )
        ),
    ] = None,
    model: ModelParam = None,
    backend: BackendParam = None,
    aspect_ratio: AspectRatioParam = AspectRatio.LANDSCAPE,
    duration_seconds: DurationParam = None,
    resolution: ResolutionParam = Resolution.HD_720P,
    negative_prompt: NegativePromptParam = None,
    number_of_videos: NumberOfVideosParam = 1,
    seed: SeedParam = None,
    person_generation: PersonGenerationParam = None,
    generate_audio: GenerateAudioParam = None,
    enhance_prompt: EnhancePromptParam = None,
) -> VideoToolResult:
    """Animate an image (optionally towards a last frame) into video.

    Returns the saved video(s); each source_id can be passed to
    extend_video_clip or edit_video on the same backend.
    """
    return await _run_tool(
        "animate_image",
        lambda: _generate(
            ctx,
            model,
            backend,
            prompt=prompt,
            image_path=image_path,
            last_frame_path=last_frame_path,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            resolution=resolution,
            negative_prompt=negative_prompt,
            number_of_videos=number_of_videos,
            seed=seed,
            person_generation=person_generation,
            generate_audio=generate_audio,
            enhance_prompt=enhance_prompt,
        ),
    )


@mcp.tool()
async def generate_video_with_style(
    ctx: Context,
    prompt: Prompt,
    reference_image_paths: Annotated[
        list[str],
        Field(
            min_length=1,
            description=(
                "Local reference images (characters, objects, style). "
                "Omni: up to 6; Vertex: up to 4 asset images, 8 s clips, not on the lite model."
            ),
        ),
    ],
    reference_types: Annotated[
        list[ReferenceImageType] | None,
        Field(
            description=(
                "Type of each reference image, same length and order as reference_image_paths. "
                "Default: 'asset' for every image. See list_models for supported types."
            )
        ),
    ] = None,
    model: ModelParam = None,
    backend: BackendParam = None,
    aspect_ratio: AspectRatioParam = AspectRatio.LANDSCAPE,
    duration_seconds: DurationParam = None,
    resolution: ResolutionParam = Resolution.HD_720P,
    negative_prompt: NegativePromptParam = None,
    number_of_videos: NumberOfVideosParam = 1,
    seed: SeedParam = None,
    person_generation: PersonGenerationParam = None,
    generate_audio: GenerateAudioParam = None,
    enhance_prompt: EnhancePromptParam = None,
) -> VideoToolResult:
    """Generate video guided by reference images (consistent characters, objects or style).

    Returns the saved video(s); each source_id can be passed to
    extend_video_clip or edit_video on the same backend.
    """

    async def body() -> VideoToolResult:
        types = reference_types or [ReferenceImageType.ASSET] * len(reference_image_paths)
        if len(types) != len(reference_image_paths):
            raise VideoGenerationError(
                f"reference_types has {len(types)} entries but reference_image_paths has "
                f"{len(reference_image_paths)}; give one type per image or omit reference_types."
            )
        refs = [
            ReferenceImage(image_path=path, reference_type=kind)
            for path, kind in zip(reference_image_paths, types, strict=True)
        ]
        return await _generate(
            ctx,
            model,
            backend,
            prompt=prompt,
            reference_images=refs,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            resolution=resolution,
            negative_prompt=negative_prompt,
            number_of_videos=number_of_videos,
            seed=seed,
            person_generation=person_generation,
            generate_audio=generate_audio,
            enhance_prompt=enhance_prompt,
        )

    return await _run_tool("generate_video_with_style", body)


@mcp.tool()
async def extend_video_clip(
    ctx: Context,
    prompt: Annotated[str, Field(description="What should happen next in the video.")],
    source_id: SourceIdParam = None,
    video_path: VideoPathParam = None,
    model: ModelParam = None,
    backend: BackendParam = None,
    duration_seconds: Annotated[
        int | None,
        Field(
            description=(
                "Length of the added segment in seconds. Default: the backend's choice. "
                "Omni extends up to 30 s total."
            )
        ),
    ] = None,
    resolution: OptionalResolutionParam = None,
) -> VideoToolResult:
    """Continue an existing video and save the extended clip.

    Give exactly one of source_id (from an earlier result on the same backend)
    or video_path. The result has a new source_id that can be extended or
    edited again.
    """

    async def body() -> VideoToolResult:
        chosen, spec = resolve_model(model, backend)
        request = ExtendRequest(
            prompt=prompt,
            model=spec.id,
            source_id=source_id,
            video_path=video_path,
            duration_seconds=duration_seconds,
            resolution=resolution,
        )
        validate_source(request)
        logger.info("extend on %s/%s", chosen.name, spec.id)
        result = await chosen.extend(request, get_settings().output_dir, _progress_relay(ctx))
        return _to_output([result])

    return await _run_tool("extend_video_clip", body)


@mcp.tool()
async def edit_video(
    ctx: Context,
    prompt: Annotated[
        str,
        Field(description="The change to make, e.g. 'make it night time' or 'remove the car'."),
    ],
    source_id: SourceIdParam = None,
    video_path: VideoPathParam = None,
    model: ModelParam = None,
    backend: BackendParam = None,
    resolution: OptionalResolutionParam = None,
) -> VideoToolResult:
    """Edit an existing video by instruction and save the result (Omni only).

    Give exactly one of source_id (from an earlier result on the same backend)
    or video_path. Vertex Veo does not support editing. The result has a new
    source_id, so edits can be chained conversationally.
    """

    async def body() -> VideoToolResult:
        chosen, spec = resolve_model(model, backend)
        request = EditRequest(
            prompt=prompt,
            model=spec.id,
            source_id=source_id,
            video_path=video_path,
            resolution=resolution,
        )
        validate_source(request)
        logger.info("edit on %s/%s", chosen.name, spec.id)
        result = await chosen.edit(request, get_settings().output_dir, _progress_relay(ctx))
        return _to_output([result])

    return await _run_tool("edit_video", body)


class ModelInfo(ModelSpec):
    is_default: bool = Field(description="True for the model used when no model/backend is given.")


class UnconfiguredBackend(BaseModel):
    backend: Backend
    how_to_enable: str


class ListModelsResult(BaseModel):
    default_backend: Backend | None
    default_model: str | None
    models: list[ModelInfo]
    unconfigured_backends: list[UnconfiguredBackend]
    output_dir: str
    notes: list[str] = Field(default_factory=list)


@mcp.tool()
async def list_models() -> ListModelsResult:
    """List the configured backends' models and what each supports.

    This is the authoritative source for durations, resolutions, aspect ratios,
    limits and optional parameters per model. Also lists backends that are not
    configured and the environment variable that would enable them.
    """

    async def body() -> ListModelsResult:
        settings = get_settings()
        # With nothing configured, report that instead of failing.
        nothing = _backends is None and not settings.configured_backends()
        backends = {} if nothing else get_backends()
        default = next(iter(backends.values()), None)
        models = [
            ModelInfo(
                **spec.model_dump(),
                is_default=default is not None
                and b is default
                and spec.id == default.default_model,
            )
            for b in backends.values()
            for spec in b.models
        ]
        notes = []
        if not backends:
            notes.append("No backend is configured, so no model can be used yet.")
        if settings.default_backend is not None and settings.default_backend not in backends:
            notes.append(
                f"VEO_BACKEND={settings.default_backend} is set but that backend is not "
                "configured; it is ignored."
            )
        return ListModelsResult(
            default_backend=default.name if default else None,
            default_model=default.default_model if default else None,
            models=models,
            unconfigured_backends=[
                UnconfiguredBackend(backend=b, how_to_enable=BACKEND_SETUP[b])
                for b in Backend
                if b not in backends
            ],
            output_dir=str(settings.output_dir),
            notes=notes,
        )

    return await _run_tool("list_models", body)


def main() -> None:
    """Run the server over stdio. Logs go to stderr; stdout carries the protocol."""
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        force=True,
    )
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
