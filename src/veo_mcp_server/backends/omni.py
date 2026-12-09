"""Gemini Omni Flash video generation through the Gemini API Interactions API.

One ``client.aio.interactions.create`` call produces one video (with audio).
Interactions are stored (``store=True``) so that the returned interaction id
can be passed back as ``previous_interaction_id`` to edit or extend the video.
Local videos for edit/extend are uploaded through the Files API and passed as
a ``{"type": "video", "uri": ...}`` input part.
"""

import asyncio
import base64
import binascii
import io
import logging
import time
from pathlib import Path
from typing import Any, Self

from veo_mcp_server.backends.base import (
    ProgressCallback,
    Settings,
    find_spec,
    unique_output_path,
)
from veo_mcp_server.models import (
    Backend,
    EditRequest,
    ExtendRequest,
    Feature,
    GenerateRequest,
    ModelSpec,
    ReferenceImageType,
    Resolution,
    UnsupportedFeatureError,
    VideoGenerationError,
    VideoResult,
    validate_generate_request,
    validate_source,
)

logger = logging.getLogger(__name__)

OMNI_MODEL_ID = "gemini-omni-1.2-flash"
DEFAULT_DURATION = 10
FIRST_LAST_FRAME_MAX_DURATION = 10
EXTEND_DURATIONS = tuple(range(3, 11))
# Inline base64 responses are limited in size; the docs recommend URI delivery
# for videos above 720p.
URI_DELIVERY_RESOLUTIONS = (Resolution.FHD_1080P, Resolution.UHD_4K)

OMNI_FLASH = ModelSpec(
    id=OMNI_MODEL_ID,
    name="Gemini Omni 1.2 Flash",
    backend=Backend.OMNI,
    description=(
        "Fast multimodal video generation with native audio: text, image, "
        "first/last frame and subject-reference to video, plus conversational "
        "editing and extension of earlier results."
    ),
    features=(
        Feature.TEXT_TO_VIDEO,
        Feature.IMAGE_TO_VIDEO,
        Feature.FIRST_LAST_FRAME,
        Feature.REFERENCE_IMAGES,
        Feature.EXTEND,
        Feature.EDIT,
        Feature.NATIVE_AUDIO,
    ),
    durations=tuple(range(3, 16)),
    default_duration=DEFAULT_DURATION,
    resolutions=(
        Resolution.SD_360P,
        Resolution.HD_720P,
        Resolution.FHD_1080P,
        Resolution.UHD_4K,
    ),
    max_videos=1,
    max_reference_images=6,
    reference_image_types=(ReferenceImageType.ASSET,),
    notes=(
        "One video per request; audio is always generated.",
        "1080p and 4k are upscaled from the native output.",
        "First/last frame interpolation supports 3-10 seconds.",
        "Reference images: up to 6 (up to 3 per character, up to 2 characters).",
        (
            "Extension adds 3-10 seconds per call (default 10), up to 30 seconds total; "
            "the model uses the last 10 seconds of the input video as context."
        ),
        (
            "Edit/extend inputs must be 15 seconds or shorter. Editing or extending "
            "uploaded videos is unavailable in the EEA, Switzerland and the UK."
        ),
        "No negative prompt, seed or person-generation control: put negatives in the prompt.",
    ),
)

_IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

_VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpg",
    ".mov": "video/mov",
    ".avi": "video/avi",
    ".flv": "video/x-flv",
    ".webm": "video/webm",
    ".wmv": "video/wmv",
    ".3gp": "video/3gpp",
}

_FAILED_STATUSES = {"failed", "cancelled", "incomplete", "budget_exceeded", "requires_action"}


def _mime_type(path: Path, table: dict[str, str], kind: str) -> str:
    mime = table.get(path.suffix.lower())
    if mime is None:
        raise VideoGenerationError(
            f"Unsupported {kind} type {path.suffix or '(none)'!r} for {path}. "
            f"Supported extensions: {', '.join(sorted(table))}."
        )
    return mime


def _resolve_file(path_str: str, kind: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise VideoGenerationError(f"{kind.capitalize()} file not found: {path}")
    return path


def _state_name(state: Any) -> str:
    value = getattr(state, "value", state)
    return str(value).upper()


def _describe_exception(exc: BaseException) -> str:
    text = str(exc).strip()
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    name = type(exc).__name__
    if code and str(code) not in text:
        return f"{name} ({code}): {text}" if text else f"{name} ({code})"
    return f"{name}: {text}" if text else name


class _Heartbeat:
    """Reports elapsed time through ``progress`` every ``interval`` seconds."""

    def __init__(self, progress: ProgressCallback | None, interval: float) -> None:
        self._progress = progress
        self._interval = max(interval, 0.001)
        self._start = time.monotonic()
        self._task: asyncio.Task[None] | None = None
        self.message = "Starting"

    def elapsed(self) -> float:
        return time.monotonic() - self._start

    async def report(self, message: str) -> None:
        self.message = message
        await self._emit()

    async def _emit(self) -> None:
        if self._progress is None:
            return
        try:
            await self._progress(self.elapsed(), self.message)
        except Exception:  # a broken progress sink must not fail the generation
            logger.warning("progress callback failed", exc_info=True)

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self._emit()

    async def __aenter__(self) -> Self:
        if self._progress is not None:
            self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass


class OmniBackend:
    """``VideoBackend`` for Gemini Omni Flash on the Gemini API."""

    name = Backend.OMNI
    models: tuple[ModelSpec, ...] = (OMNI_FLASH,)
    default_model = OMNI_MODEL_ID

    def __init__(self, settings: Settings, client: Any = None) -> None:
        self._settings = settings
        if client is None:
            from google import genai

            # gemini-omni-1.2-flash is served on v1beta only; the SDK's default
            # (v1) answers 404 "model not found".
            client = genai.Client(
                api_key=settings.api_key, http_options={"api_version": "v1beta"}
            )
        self._client = client

    # ------------------------------------------------------------------ public

    async def generate(
        self,
        request: GenerateRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> list[VideoResult]:
        spec = find_spec(self.models, request.model)
        validate_generate_request(spec, request)
        if request.last_frame_path:
            duration = request.duration_seconds or spec.default_duration
            if duration > FIRST_LAST_FRAME_MAX_DURATION:
                raise UnsupportedFeatureError(
                    f"{spec.id} supports first/last frame interpolation only for "
                    f"3-{FIRST_LAST_FRAME_MAX_DURATION} seconds (got {duration})."
                )

        response_format: dict[str, Any] = {
            "type": "video",
            "aspect_ratio": request.aspect_ratio.value,
            "resolution": request.resolution.value,
        }
        if request.duration_seconds is not None:
            response_format["duration"] = f"{request.duration_seconds}s"
        if request.resolution in URI_DELIVERY_RESOLUTIONS:
            response_format["delivery"] = "uri"

        task: str | None = None
        if request.reference_images:
            task = "reference_to_video"
        elif request.image_path and not request.last_frame_path:
            task = "image_to_video"

        async def run(hb: _Heartbeat) -> VideoResult:
            await hb.report("Preparing inputs")
            images: list[str] = []
            if request.image_path:
                images.append(request.image_path)
                if request.last_frame_path:
                    images.append(request.last_frame_path)
            images.extend(ref.image_path for ref in request.reference_images)
            parts = [await self._image_part(p) for p in images]
            input_: Any = (
                [*parts, {"type": "text", "text": request.prompt}] if parts else request.prompt
            )
            interaction = await self._create(
                hb,
                "Generating video",
                spec.id,
                input_=input_,
                response_format=response_format,
                task=task,
            )
            path = await self._save(hb, interaction, "omni", output_dir)
            return VideoResult(
                video_path=str(path),
                model=spec.id,
                backend=self.name,
                prompt=request.prompt,
                duration_seconds=float(request.duration_seconds or spec.default_duration),
                source_id=interaction.id,
            )

        return [await self._with_limits(progress, run)]

    async def extend(
        self,
        request: ExtendRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> VideoResult:
        spec = find_spec(self.models, request.model)
        validate_source(request)
        if (
            request.duration_seconds is not None
            and request.duration_seconds not in EXTEND_DURATIONS
        ):
            raise UnsupportedFeatureError(
                f"{spec.id} extends a video by 3-10 seconds per call "
                f"(got {request.duration_seconds}); the total video may be at most 30 seconds."
            )
        response_format = self._followup_format(spec, request.resolution, request.duration_seconds)
        return await self._followup(
            spec, request, output_dir, progress, "extend", "omni_extended", response_format
        )

    async def edit(
        self,
        request: EditRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> VideoResult:
        spec = find_spec(self.models, request.model)
        validate_source(request)
        response_format = self._followup_format(spec, request.resolution)
        return await self._followup(
            spec, request, output_dir, progress, "edit", "omni_edited", response_format
        )

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _followup_format(
        spec: ModelSpec, resolution: Resolution | None, duration: int | None = None
    ) -> dict[str, Any]:
        """response_format for edit/extend; empty when nothing is overridden."""
        fmt: dict[str, Any] = {}
        if resolution is not None:
            if resolution not in spec.resolutions:
                raise UnsupportedFeatureError(
                    f"{spec.id} supports resolutions: {', '.join(spec.resolutions)}."
                )
            fmt["resolution"] = resolution.value
            if resolution in URI_DELIVERY_RESOLUTIONS:
                fmt["delivery"] = "uri"
        if duration is not None:
            fmt["duration"] = f"{duration}s"
        return {"type": "video", **fmt} if fmt else {}

    async def _followup(
        self,
        spec: ModelSpec,
        request: ExtendRequest | EditRequest,
        output_dir: Path,
        progress: ProgressCallback | None,
        task: str,
        prefix: str,
        response_format: dict[str, Any],
    ) -> VideoResult:
        verb = "Extending" if task == "extend" else "Editing"

        async def run(hb: _Heartbeat) -> VideoResult:
            previous_id: str | None = None
            input_: Any
            if request.source_id:
                previous_id = request.source_id
                input_ = request.prompt
            else:
                assert request.video_path is not None
                uri = await self._upload_video(hb, request.video_path)
                input_ = [
                    {"type": "video", "uri": uri},
                    {"type": "text", "text": request.prompt},
                ]
            interaction = await self._create(
                hb,
                f"{verb} video",
                spec.id,
                input_=input_,
                response_format=response_format or None,
                task=task,
                previous_interaction_id=previous_id,
            )
            path = await self._save(hb, interaction, prefix, output_dir)
            return VideoResult(
                video_path=str(path),
                model=spec.id,
                backend=self.name,
                prompt=request.prompt,
                duration_seconds=None,
                source_id=interaction.id,
            )

        return await self._with_limits(progress, run)

    async def _with_limits(self, progress: ProgressCallback | None, run: Any) -> VideoResult:
        """Run ``run(heartbeat)`` under the configured timeout with progress reports."""
        timeout = self._settings.timeout_seconds
        try:
            async with _Heartbeat(progress, self._settings.poll_interval_seconds) as hb:
                async with asyncio.timeout(timeout):
                    return await run(hb)
        except TimeoutError:
            raise VideoGenerationError(
                f"Gemini Omni did not finish within {timeout:g} seconds "
                "(VEO_TIMEOUT_SECONDS). Try a shorter clip or lower resolution, or raise the timeout."
            ) from None

    async def _image_part(self, path_str: str) -> dict[str, Any]:
        path = _resolve_file(path_str, "image")
        mime = _mime_type(path, _IMAGE_MIME_TYPES, "image")

        def load() -> str:
            return base64.b64encode(path.read_bytes()).decode("ascii")

        try:
            data = await asyncio.to_thread(load)
        except OSError as exc:
            raise VideoGenerationError(f"Could not read image {path}: {exc}") from exc
        return {"type": "image", "data": data, "mime_type": mime}

    async def _upload_video(self, hb: _Heartbeat, path_str: str) -> str:
        path = _resolve_file(path_str, "video")
        mime = _mime_type(path, _VIDEO_MIME_TYPES, "video")
        try:
            data = await asyncio.to_thread(path.read_bytes)
        except OSError as exc:
            raise VideoGenerationError(f"Could not read video {path}: {exc}") from exc
        await hb.report(f"Uploading {path.name}")
        try:
            file = await self._client.aio.files.upload(
                file=io.BytesIO(data),
                config={"mime_type": mime, "display_name": path.name},
            )
            file = await self._wait_for_file(hb, file, "Processing uploaded video")
        except VideoGenerationError:
            raise
        except Exception as exc:
            raise VideoGenerationError(
                f"Uploading {path.name} to the Gemini Files API failed: {_describe_exception(exc)}"
            ) from exc
        if not getattr(file, "uri", None):
            raise VideoGenerationError(f"The Files API returned no URI for {path.name}.")
        return file.uri

    async def _wait_for_file(self, hb: _Heartbeat, file: Any, message: str) -> Any:
        """Poll the Files API until ``file`` leaves PROCESSING; raise if it FAILED."""
        await hb.report(message)
        while True:
            state = _state_name(getattr(file, "state", None))
            if state.endswith("ACTIVE"):
                return file
            if state.endswith("FAILED"):
                error = getattr(file, "error", None)
                detail = f": {getattr(error, 'message', None) or error}" if error else ""
                raise VideoGenerationError(f"File {file.name} failed processing{detail}.")
            await asyncio.sleep(self._settings.poll_interval_seconds)
            file = await self._client.aio.files.get(name=file.name)

    async def _create(
        self,
        hb: _Heartbeat,
        message: str,
        model: str,
        *,
        input_: Any,
        response_format: dict[str, Any] | None,
        task: str | None,
        previous_interaction_id: str | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "input": input_,
            # Stored interactions can be edited/extended via previous_interaction_id,
            # and service-hosted URI delivery requires it.
            "store": True,
            "timeout": self._settings.timeout_seconds,
        }
        if response_format:
            kwargs["response_format"] = response_format
        if task:
            kwargs["generation_config"] = {"video_config": {"task": task}}
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        await hb.report(message)
        try:
            return await self._client.aio.interactions.create(**kwargs)
        except VideoGenerationError:
            raise
        except Exception as exc:
            hint = ""
            if previous_interaction_id and getattr(exc, "status_code", None) == 404:
                hint = (
                    f" Interaction {previous_interaction_id!r} was not found; source_id must be "
                    "the source_id of an earlier Omni result."
                )
            raise VideoGenerationError(
                f"Gemini Omni request failed: {_describe_exception(exc)}.{hint}"
            ) from exc

    async def _save(self, hb: _Heartbeat, interaction: Any, prefix: str, output_dir: Path) -> Path:
        video = self._video_of(interaction)
        if getattr(video, "data", None):
            try:
                content = await asyncio.to_thread(base64.b64decode, video.data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise VideoGenerationError(
                    f"Gemini Omni returned undecodable video data: {exc}"
                ) from exc
        else:
            content = await self._download(hb, video.uri)
        if not content:
            raise VideoGenerationError("Gemini Omni returned an empty video.")
        await hb.report("Saving video")

        def write() -> Path:
            path = unique_output_path(prefix, output_dir)
            path.write_bytes(content)
            return path

        try:
            return await asyncio.to_thread(write)
        except OSError as exc:
            raise VideoGenerationError(f"Could not save the video to {output_dir}: {exc}") from exc

    async def _download(self, hb: _Heartbeat, uri: str) -> bytes:
        file_id = uri.split("?", 1)[0].rstrip("/").split("/")[-1].split(":", 1)[0]
        try:
            file = await self._client.aio.files.get(name=f"files/{file_id}")
            await self._wait_for_file(hb, file, "Waiting for the video file")
            await hb.report("Downloading video")
            content = await self._client.aio.files.download(file=uri)
        except VideoGenerationError:
            raise
        except Exception as exc:
            raise VideoGenerationError(
                f"Downloading the generated video failed: {_describe_exception(exc)}"
            ) from exc
        return content or b""

    @staticmethod
    def _video_of(interaction: Any) -> Any:
        status = str(getattr(interaction, "status", "") or "")
        video = getattr(interaction, "output_video", None)
        has_video = video is not None and (
            getattr(video, "data", None) or getattr(video, "uri", None)
        )
        if has_video and status not in _FAILED_STATUSES:
            return video

        details = [f"status: {status or 'unknown'}"]
        errors = getattr(interaction, "errors", None) or []
        if errors:
            details.append(
                "errors: "
                + "; ".join(
                    ": ".join(
                        str(x) for x in (getattr(e, "code", None), getattr(e, "message", None)) if x
                    )
                    or str(e)
                    for e in errors
                )
            )
        text = (getattr(interaction, "output_text", None) or "").strip()
        if text:
            details.append(f"model said: {text[:500]}")
        interaction_id = getattr(interaction, "id", None)
        if interaction_id:
            details.append(f"interaction id: {interaction_id}")
        raise VideoGenerationError(
            "Gemini Omni returned no video (possibly blocked by safety filters; "
            + ", ".join(details)
            + ")."
        )
