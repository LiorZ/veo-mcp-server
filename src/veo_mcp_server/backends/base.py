"""The interface every video backend implements, plus shared helpers."""

import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from veo_mcp_server.models import (
    Backend,
    ConfigurationError,
    EditRequest,
    ExtendRequest,
    GenerateRequest,
    ModelSpec,
    UnsupportedFeatureError,
    VideoResult,
)

# progress(elapsed_seconds, message). Backends call this while waiting; there
# is no reliable completion fraction, so only elapsed time is reported.
ProgressCallback = Callable[[float, str], Awaitable[None]]


@dataclass(frozen=True)
class Settings:
    """Server configuration, read from the environment by ``Settings.from_env``."""

    api_key: str | None = None  # GEMINI_API_KEY or GOOGLE_API_KEY (Omni)
    project: str | None = None  # GOOGLE_CLOUD_PROJECT (Vertex)
    location: str = "us-central1"  # GOOGLE_CLOUD_LOCATION (Vertex)
    output_gcs_uri: str | None = None  # VEO_OUTPUT_GCS_URI (Vertex, optional)
    default_backend: Backend | None = None  # VEO_BACKEND; None = auto
    output_dir: Path = field(default_factory=lambda: Path("./generated_videos"))
    timeout_seconds: float = 600.0  # VEO_TIMEOUT_SECONDS
    poll_interval_seconds: float = 10.0  # VEO_POLL_INTERVAL_SECONDS

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        raw_backend = (e.get("VEO_BACKEND") or "").strip().lower()
        try:
            default_backend = Backend(raw_backend) if raw_backend else None
        except ValueError:
            raise ConfigurationError(
                f"VEO_BACKEND must be one of: {', '.join(Backend)} (got {raw_backend!r})."
            ) from None
        try:
            timeout = float(e.get("VEO_TIMEOUT_SECONDS") or 600)
            poll = float(e.get("VEO_POLL_INTERVAL_SECONDS") or 10)
        except ValueError:
            raise ConfigurationError(
                "VEO_TIMEOUT_SECONDS and VEO_POLL_INTERVAL_SECONDS must be numbers."
            ) from None
        return cls(
            api_key=e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or None,
            project=e.get("GOOGLE_CLOUD_PROJECT") or None,
            location=e.get("GOOGLE_CLOUD_LOCATION") or "us-central1",
            output_gcs_uri=e.get("VEO_OUTPUT_GCS_URI") or None,
            default_backend=default_backend,
            output_dir=Path(e.get("VEO_OUTPUT_DIR") or "./generated_videos"),
            timeout_seconds=timeout,
            poll_interval_seconds=poll,
        )

    def configured_backends(self) -> list[Backend]:
        """Backends that have the credentials they need, default first."""
        available = []
        if self.api_key:
            available.append(Backend.OMNI)
        if self.project:
            available.append(Backend.VERTEX)
        if self.default_backend in available:
            available.remove(self.default_backend)
            available.insert(0, self.default_backend)
        return available


@runtime_checkable
class VideoBackend(Protocol):
    """One video generation service.

    Implementations must not block the event loop: use the SDK's async client
    (``client.aio``) or ``asyncio.to_thread`` for network and file I/O.

    Failures are raised as ``VideoGenerationError`` (or a subclass) with a
    message fit to show the MCP client: API errors, safety-filtered or empty
    results, timeouts (after ``settings.timeout_seconds``) and unsupported
    requests. Never return an empty list or a result without a saved file.
    """

    name: Backend
    models: Sequence[ModelSpec]
    default_model: str

    async def generate(
        self,
        request: GenerateRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> list[VideoResult]:
        """Generate ``request.number_of_videos`` videos and save them as files."""
        ...

    async def extend(
        self,
        request: ExtendRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> VideoResult:
        """Continue an existing video and save the result."""
        ...

    async def edit(
        self,
        request: EditRequest,
        output_dir: Path,
        progress: ProgressCallback | None = None,
    ) -> VideoResult:
        """Edit an existing video by instruction, or raise UnsupportedFeatureError."""
        ...


def find_spec(models: Sequence[ModelSpec], model_id: str) -> ModelSpec:
    for spec in models:
        if spec.id == model_id:
            return spec
    known = ", ".join(s.id for s in models)
    raise UnsupportedFeatureError(f"Unknown model {model_id!r}. Available: {known}.")


def unique_output_path(prefix: str, output_dir: Path, suffix: str = ".mp4") -> Path:
    """A path in ``output_dir`` that does not exist yet; creates the directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    path = output_dir / f"{base}{suffix}"
    counter = 1
    while path.exists():
        path = output_dir / f"{base}_{counter}{suffix}"
        counter += 1
    return path
