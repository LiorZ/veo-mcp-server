"""Veo 3.1 on Vertex AI (Gemini Enterprise Agent Platform) via the google-genai SDK.

Calling details verified against google-genai 3.8.0 and the Vertex Veo docs
(model reference ``veo-video-generation``, the generate/extend/reference-image
how-tos and the ``VideoGenerationModel*`` REST types):

* ``client.aio.models.generate_videos(model=..., source=GenerateVideosSource(
  prompt, image, video), config=GenerateVideosConfig(...))`` starts a
  ``predictLongRunning`` operation, polled with ``client.aio.operations.get``.
* Without ``output_gcs_uri`` (``storageUri``) the videos come back inline as
  base64 bytes (``Video.video_bytes``); with it, as ``gs://`` URIs
  (``Video.uri``).
* Resolution values are ``"720p"``, ``"1080p"``, ``"4k"``.
* Veo 3.1 reference images: up to 3, ``asset`` only (``style`` is Veo 2 only),
  and the clip must be 8 seconds.
* ``enhancePrompt`` is documented as Veo 2 only, so it is not offered here.
* ``personGeneration``: ``allow_adult`` (default), ``dont_allow``,
  ``allow_all`` (allowlisted projects only).
* Extension: the input ``video`` may be a ``gcsUri`` or inline bytes (MP4,
  1-30 s, 24 fps, 720p/1080p/4k); the model adds 7 seconds.
"""

from __future__ import annotations

import asyncio
import mimetypes
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from veo_mcp_server.backends.base import (
    ProgressCallback,
    Settings,
    find_spec,
    unique_output_path,
)
from veo_mcp_server.models import (
    AspectRatio,
    Backend,
    ConfigurationError,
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

MAX_IMAGE_BYTES = 20 * 1024 * 1024
IMAGE_MIME_TYPES = ("image/jpeg", "image/png")
REFERENCE_IMAGE_DURATION = 8
EXTENSION_SECONDS = 7
MAX_SEED = 4_294_967_295
GCS_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

_COMMON_NOTES = (
    "Available in us-central1 only (GOOGLE_CLOUD_LOCATION).",
    "Without VEO_OUTPUT_GCS_URI videos are returned inline and saved locally, but "
    "results have no source_id; set it to get gs:// URIs usable as extend source_id.",
    "Input images: JPEG or PNG, at most 20 MB.",
    "person_generation: allow_adult is the default; allow_all requires an allowlisted project.",
    "Prompt enhancement (enhance_prompt) is not supported by Veo 3.x on Vertex AI.",
    "Video extension adds 7 seconds to an MP4 input of 1-30 s at 24 fps "
    "(720p, 1080p or 4k); docs describe the input as a Veo-generated video.",
)

_FULL_FEATURES = (
    Feature.TEXT_TO_VIDEO,
    Feature.IMAGE_TO_VIDEO,
    Feature.FIRST_LAST_FRAME,
    Feature.REFERENCE_IMAGES,
    Feature.EXTEND,
    Feature.NATIVE_AUDIO,
)

_SPEC_DEFAULTS: dict[str, Any] = dict(
    backend=Backend.VERTEX,
    durations=(4, 6, 8),
    default_duration=8,
    aspect_ratios=(AspectRatio.LANDSCAPE, AspectRatio.PORTRAIT),
    max_videos=4,
    supports_negative_prompt=True,
    supports_seed=True,
    supports_person_generation=True,
    supports_audio_toggle=True,
    supports_enhance_prompt=False,
)

VERTEX_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="veo-3.1-generate-001",
        name="Veo 3.1",
        description="Highest-quality Veo 3.1 model (GA) with native audio and 4K output.",
        features=_FULL_FEATURES,
        resolutions=(Resolution.HD_720P, Resolution.FHD_1080P, Resolution.UHD_4K),
        max_reference_images=3,
        reference_image_types=(ReferenceImageType.ASSET,),
        notes=(
            "Reference images: up to 3 asset images (no style), 8-second clips only, "
            "not combinable with image_path/last_frame_path.",
            *_COMMON_NOTES,
        ),
        **_SPEC_DEFAULTS,
    ),
    ModelSpec(
        id="veo-3.1-fast-generate-001",
        name="Veo 3.1 Fast",
        description="Faster, cheaper Veo 3.1 model (GA) with native audio; up to 1080p.",
        features=_FULL_FEATURES,
        resolutions=(Resolution.HD_720P, Resolution.FHD_1080P),
        max_reference_images=3,
        reference_image_types=(ReferenceImageType.ASSET,),
        notes=(
            "No 4K output.",
            "Reference images: up to 3 asset images (no style), 8-second clips only, "
            "not combinable with image_path/last_frame_path.",
            *_COMMON_NOTES,
        ),
        **_SPEC_DEFAULTS,
    ),
    ModelSpec(
        id="veo-3.1-lite-generate-001",
        name="Veo 3.1 Lite (Preview)",
        description="Lowest-cost Veo 3.1 model (Preview) with native audio; up to 1080p.",
        features=(
            Feature.TEXT_TO_VIDEO,
            Feature.IMAGE_TO_VIDEO,
            Feature.FIRST_LAST_FRAME,
            Feature.EXTEND,
            Feature.NATIVE_AUDIO,
        ),
        resolutions=(Resolution.HD_720P, Resolution.FHD_1080P),
        notes=(
            "Preview model: behaviour and availability may change.",
            "No reference images and no 4K output.",
            "Image-to-video and first/last frame are listed as supported by the how-to "
            "guides, but the model page lists image input as not supported; may be rejected.",
            *_COMMON_NOTES,
        ),
        **_SPEC_DEFAULTS,
    ),
)


def download_gcs_object(uri: str, dest: Path) -> None:
    """Download ``gs://bucket/object`` to ``dest`` with Application Default Credentials.

    Blocking; call it through ``asyncio.to_thread``. Uses the Cloud Storage
    JSON API through google-auth's ``AuthorizedSession`` (google-genai depends
    on ``google-auth[requests]``), so no extra dependency is needed.
    """
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    bucket, _, name = uri.removeprefix("gs://").partition("/")
    if not bucket or not name:
        raise VideoGenerationError(f"Not a gs://bucket/object URI: {uri}")
    credentials, _ = google.auth.default(scopes=[GCS_SCOPE])
    url = (
        f"https://storage.googleapis.com/storage/v1/b/{quote(bucket, safe='')}"
        f"/o/{quote(name, safe='')}?alt=media"
    )
    with AuthorizedSession(credentials) as session:
        with session.get(url, stream=True, timeout=300) as response:
            if response.status_code != 200:
                raise VideoGenerationError(
                    f"Could not download {uri} (HTTP {response.status_code}); "
                    "the video is still available at that Cloud Storage URI."
                )
            with open(dest, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)


def _api_error_message(exc: Exception) -> str:
    if isinstance(exc, genai_errors.APIError):
        parts = [str(p) for p in (exc.code, exc.status) if p]
        head = " ".join(parts)
        detail = exc.message or str(exc)
        return f"Vertex AI request failed ({head}): {detail}" if head else detail
    return f"Vertex AI request failed: {exc}"


class VertexVeoBackend:
    """Veo 3.1 models on Vertex AI."""

    name = Backend.VERTEX
    models: Sequence[ModelSpec] = VERTEX_MODELS
    default_model = "veo-3.1-generate-001"

    def __init__(self, settings: Settings, client: Any = None) -> None:
        self._settings = settings
        if client is None:
            client = genai.Client(
                vertexai=True, project=settings.project, location=settings.location
            )
        self._client = client

    # ------------------------------------------------------------------ generate

    async def generate(
        self,
        request: GenerateRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> list[VideoResult]:
        spec = find_spec(self.models, request.model)
        validate_generate_request(spec, request)
        self._validate_vertex_rules(request)

        image = await _load_image(request.image_path) if request.image_path else None
        config: dict[str, Any] = {
            "aspect_ratio": request.aspect_ratio.value,
            "resolution": request.resolution.value,
        }
        if request.number_of_videos != 1:
            config["number_of_videos"] = request.number_of_videos
        if request.duration_seconds is not None:
            config["duration_seconds"] = request.duration_seconds
        elif request.reference_images:
            config["duration_seconds"] = REFERENCE_IMAGE_DURATION
        if request.negative_prompt:
            config["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            config["seed"] = request.seed
        if request.person_generation is not None:
            config["person_generation"] = request.person_generation.value
        if request.generate_audio is not None:
            config["generate_audio"] = request.generate_audio
        if request.enhance_prompt is not None:
            config["enhance_prompt"] = request.enhance_prompt
        if request.last_frame_path:
            config["last_frame"] = await _load_image(request.last_frame_path)
        if request.reference_images:
            config["reference_images"] = [
                types.VideoGenerationReferenceImage(
                    image=await _load_image(ref.image_path),
                    reference_type=types.VideoGenerationReferenceType(
                        ref.reference_type.value.upper()
                    ),
                )
                for ref in request.reference_images
            ]
        if self._settings.output_gcs_uri:
            config["output_gcs_uri"] = self._settings.output_gcs_uri

        source = types.GenerateVideosSource(prompt=request.prompt, image=image)
        videos = await self._run(
            request.model, source, types.GenerateVideosConfig(**config), progress
        )
        duration = float(config.get("duration_seconds", spec.default_duration))
        results = []
        for video in videos:
            path, uri = await self._save(video, output_dir, "veo")
            results.append(
                VideoResult(
                    video_path=str(path),
                    model=request.model,
                    backend=self.name,
                    prompt=request.prompt,
                    duration_seconds=duration,
                    source_id=uri,
                )
            )
        return results

    def _validate_vertex_rules(self, request: GenerateRequest) -> None:
        if request.reference_images:
            if request.duration_seconds not in (None, REFERENCE_IMAGE_DURATION):
                raise UnsupportedFeatureError(
                    f"{request.model} only generates {REFERENCE_IMAGE_DURATION}-second "
                    "videos when reference images are used."
                )
            if request.last_frame_path:
                raise VideoGenerationError(
                    "reference_images cannot be combined with last_frame_path."
                )
        if request.seed is not None and not 0 <= request.seed <= MAX_SEED:
            raise VideoGenerationError(f"seed must be between 0 and {MAX_SEED}.")

    # ------------------------------------------------------------------ extend

    async def extend(
        self,
        request: ExtendRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> VideoResult:
        validate_source(request)
        spec = find_spec(self.models, request.model)
        m = spec.id
        if not spec.has(Feature.EXTEND):
            raise UnsupportedFeatureError(f"{m} does not support video extension.")
        if request.duration_seconds not in (None, EXTENSION_SECONDS):
            raise UnsupportedFeatureError(
                f"Veo extends a video by exactly {EXTENSION_SECONDS} seconds."
            )
        if request.resolution is not None and request.resolution not in spec.resolutions:
            raise UnsupportedFeatureError(
                f"{m} supports resolutions: {', '.join(spec.resolutions)}."
            )

        if request.source_id:
            if not request.source_id.startswith("gs://"):
                raise VideoGenerationError(
                    "For the vertex backend, source_id must be the gs:// URI of a video "
                    "(returned when VEO_OUTPUT_GCS_URI is set); use video_path for a local file."
                )
            video = types.Video(uri=request.source_id, mime_type="video/mp4")
        else:
            video = await _load_video(request.video_path or "")

        config: dict[str, Any] = {}
        if request.resolution is not None:
            config["resolution"] = request.resolution.value
        if self._settings.output_gcs_uri:
            config["output_gcs_uri"] = self._settings.output_gcs_uri

        source = types.GenerateVideosSource(prompt=request.prompt, video=video)
        videos = await self._run(
            request.model, source, types.GenerateVideosConfig(**config), progress
        )
        path, uri = await self._save(videos[0], output_dir, "veo_extended")
        return VideoResult(
            video_path=str(path),
            model=request.model,
            backend=self.name,
            prompt=request.prompt,
            duration_seconds=None,  # input length + 7 s; input length is unknown here
            source_id=uri,
        )

    # ------------------------------------------------------------------ edit

    async def edit(
        self,
        request: EditRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> VideoResult:
        raise UnsupportedFeatureError(
            "Veo 3.1 on Vertex AI does not support instruction-based editing; "
            "video editing is available on the omni backend."
        )

    # ------------------------------------------------------------------ internals

    async def _run(
        self,
        model: str,
        source: types.GenerateVideosSource,
        config: types.GenerateVideosConfig,
        progress: ProgressCallback | None,
    ) -> list[types.Video]:
        """Start the operation, poll until done, and return the generated videos."""
        try:
            operation = await self._client.aio.models.generate_videos(
                model=model, source=source, config=config
            )
            operation = await self._wait(operation, progress)
        except VideoGenerationError:
            raise
        except Exception as exc:  # SDK, auth and transport errors
            raise _convert_exception(exc) from exc
        return _extract_videos(operation)

    async def _wait(self, operation: Any, progress: ProgressCallback | None) -> Any:
        timeout = self._settings.timeout_seconds
        interval = self._settings.poll_interval_seconds
        start = time.monotonic()
        while not operation.done:
            elapsed = time.monotonic() - start
            if elapsed >= timeout:
                name = getattr(operation, "name", None) or "unknown"
                raise VideoGenerationError(
                    f"Video generation did not finish within {timeout:g} seconds "
                    f"(operation {name}). Increase VEO_TIMEOUT_SECONDS to wait longer."
                )
            if progress is not None:
                await progress(elapsed, f"Generating video with Veo ({elapsed:.0f}s elapsed)")
            await asyncio.sleep(max(0.0, min(interval, timeout - elapsed)))
            operation = await self._client.aio.operations.get(operation)
        return operation

    async def _save(
        self, video: types.Video, output_dir: Path, prefix: str
    ) -> tuple[Path, str | None]:
        path = await asyncio.to_thread(unique_output_path, prefix, output_dir)
        uri = video.uri or None
        if video.video_bytes:
            await asyncio.to_thread(path.write_bytes, video.video_bytes)
        elif uri and uri.startswith("gs://"):
            try:
                await asyncio.to_thread(download_gcs_object, uri, path)
            except VideoGenerationError:
                raise
            except Exception as exc:
                raise VideoGenerationError(
                    f"The video was generated at {uri} but could not be downloaded "
                    f"({exc}). Fetch it with: gcloud storage cp {uri} ."
                ) from exc
        else:
            raise VideoGenerationError(
                f"Vertex AI returned a video without data or a usable URI ({uri!r})."
            )
        return path, uri


def _convert_exception(exc: Exception) -> VideoGenerationError:
    try:
        from google.auth import exceptions as auth_exceptions

        if isinstance(exc, auth_exceptions.DefaultCredentialsError | auth_exceptions.RefreshError):
            return ConfigurationError(
                "Google Cloud credentials are missing or invalid for the vertex backend. "
                f"Run `gcloud auth application-default login` or set "
                f"GOOGLE_APPLICATION_CREDENTIALS. ({exc})"
            )
    except ImportError:  # pragma: no cover - google-auth is a google-genai dependency
        pass
    return VideoGenerationError(_api_error_message(exc))


def _extract_videos(operation: Any) -> list[types.Video]:
    if operation.error:
        err = operation.error
        message = err.get("message") if isinstance(err, dict) else None
        code = err.get("code") if isinstance(err, dict) else None
        detail = message or str(err)
        raise VideoGenerationError(
            f"Video generation failed{f' (code {code})' if code is not None else ''}: {detail}"
        )
    response = operation.response or getattr(operation, "result", None)
    if response is None:
        raise VideoGenerationError("Video generation finished without a response.")
    videos = [g.video for g in (response.generated_videos or []) if g.video is not None]
    if videos:
        return videos
    reasons = [r for r in (response.rai_media_filtered_reasons or []) if r]
    if reasons or response.rai_media_filtered_count:
        why = "; ".join(reasons) if reasons else "no reason given"
        raise VideoGenerationError(
            f"All videos were blocked by Responsible AI safety filters: {why}. "
            "Rephrase the prompt or change the input images."
        )
    raise VideoGenerationError("Video generation finished but returned no videos.")


async def _load_image(path_str: str) -> types.Image:
    return await asyncio.to_thread(_load_image_sync, path_str)


def _load_image_sync(path_str: str) -> types.Image:
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise VideoGenerationError(f"Image file not found: {path_str}")
    mime, _ = mimetypes.guess_type(path.name)
    if mime not in IMAGE_MIME_TYPES:
        raise UnsupportedFeatureError(
            f"Veo accepts JPEG or PNG images; {path.name} looks like {mime or 'an unknown type'}."
        )
    size = path.stat().st_size
    if size > MAX_IMAGE_BYTES:
        raise UnsupportedFeatureError(
            f"Image {path.name} is {size / 1_048_576:.1f} MB; Veo accepts at most 20 MB."
        )
    return types.Image(image_bytes=path.read_bytes(), mime_type=mime)


async def _load_video(path_str: str) -> types.Video:
    return await asyncio.to_thread(_load_video_sync, path_str)


def _load_video_sync(path_str: str) -> types.Video:
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise VideoGenerationError(f"Video file not found: {path_str}")
    if path.suffix.lower() != ".mp4":
        raise UnsupportedFeatureError("Veo extends MP4 videos only.")
    return types.Video(video_bytes=path.read_bytes(), mime_type="video/mp4")
