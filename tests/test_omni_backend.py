import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import interactions as gi

from veo_mcp_server.backends.base import Settings, VideoBackend
from veo_mcp_server.backends.omni import OMNI_MODEL_ID, OmniBackend
from veo_mcp_server.models import (
    AspectRatio,
    Backend,
    EditRequest,
    ExtendRequest,
    GenerateRequest,
    ReferenceImage,
    Resolution,
    UnsupportedFeatureError,
    VideoGenerationError,
)

VIDEO_BYTES = b"\x00\x00\x00\x20ftypisom-fake-mp4-bytes"


def interaction(
    *,
    id: str = "v1_abc",
    status: str = "completed",
    data: bytes | None = VIDEO_BYTES,
    uri: str | None = None,
    text: str | None = None,
    errors: list[dict] | None = None,
) -> gi.Interaction:
    content: list[dict] = []
    if text:
        content.append({"type": "text", "text": text})
    if data is not None or uri is not None:
        video: dict[str, Any] = {"type": "video", "mime_type": "video/mp4"}
        if data is not None:
            video["data"] = base64.b64encode(data).decode()
        if uri is not None:
            video["uri"] = uri
        content.append(video)
    payload: dict[str, Any] = {
        "id": id,
        "status": status,
        "steps": [{"type": "model_output", "content": content}] if content else [],
    }
    if errors:
        payload["errors"] = errors
    return gi.Interaction.model_validate(payload)


class FakeInteractions:
    def __init__(self, result: Any = None, delay: float = 0.0) -> None:
        self.result = result if result is not None else interaction()
        self.delay = delay
        self.calls: list[dict] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class FakeFiles:
    def __init__(self, states: list[str] | None = None) -> None:
        self.states = list(states or ["ACTIVE"])
        self.uploads: list[dict] = []
        self.gets: list[str] = []
        self.downloads: list[Any] = []

    def _file(self) -> SimpleNamespace:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return SimpleNamespace(
            name="files/abc123",
            uri="https://generativelanguage.googleapis.com/v1beta/files/abc123",
            state=state,
            error=None,
        )

    async def upload(self, *, file: Any, config: Any = None) -> SimpleNamespace:
        self.uploads.append({"content": file.read(), "config": config})
        return self._file()

    async def get(self, *, name: str) -> SimpleNamespace:
        self.gets.append(name)
        return self._file()

    async def download(self, *, file: Any) -> bytes:
        self.downloads.append(file)
        return VIDEO_BYTES


class FakeClient:
    def __init__(
        self, interactions: FakeInteractions | None = None, files: FakeFiles | None = None
    ):
        self.aio = SimpleNamespace(
            interactions=interactions or FakeInteractions(), files=files or FakeFiles()
        )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        api_key="test", output_dir=tmp_path, timeout_seconds=2.0, poll_interval_seconds=0.001
    )


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "first.png"
    path.write_bytes(b"png-bytes")
    return path


def make(settings: Settings, **kw: Any) -> tuple[OmniBackend, FakeClient]:
    client = FakeClient(**kw)
    return OmniBackend(settings, client=client), client


def req(**kw: Any) -> GenerateRequest:
    return GenerateRequest(prompt=kw.pop("prompt", "A marble rolling"), model=OMNI_MODEL_ID, **kw)


def test_satisfies_protocol(settings: Settings) -> None:
    backend, _ = make(settings)
    assert isinstance(backend, VideoBackend)
    assert backend.name is Backend.OMNI
    spec = backend.models[0]
    assert spec.id == backend.default_model == "gemini-omni-1.2-flash"
    assert spec.durations == tuple(range(3, 16))
    assert spec.max_reference_images == 6
    assert spec.max_videos == 1


async def test_text_to_video_writes_file(settings: Settings, tmp_path: Path) -> None:
    backend, client = make(settings)
    results = await backend.generate(req(), tmp_path / "out")
    assert len(results) == 1
    result = results[0]
    assert Path(result.video_path).read_bytes() == VIDEO_BYTES
    assert Path(result.video_path).parent == tmp_path / "out"
    assert result.source_id == "v1_abc"
    assert result.backend is Backend.OMNI
    assert result.duration_seconds == 10.0
    call = client.aio.interactions.calls[0]
    assert call["model"] == OMNI_MODEL_ID
    assert call["input"] == "A marble rolling"
    assert call["store"] is True
    assert call["response_format"] == {
        "type": "video",
        "aspect_ratio": "16:9",
        "resolution": "720p",
    }
    assert "generation_config" not in call
    assert "previous_interaction_id" not in call


async def test_format_mapping(settings: Settings, tmp_path: Path) -> None:
    backend, client = make(settings)
    await backend.generate(
        req(aspect_ratio=AspectRatio.PORTRAIT, resolution=Resolution.SD_360P, duration_seconds=15),
        tmp_path,
    )
    assert client.aio.interactions.calls[0]["response_format"] == {
        "type": "video",
        "aspect_ratio": "9:16",
        "resolution": "360p",
        "duration": "15s",
    }


async def test_image_to_video(settings: Settings, tmp_path: Path, image: Path) -> None:
    backend, client = make(settings)
    await backend.generate(req(image_path=str(image)), tmp_path)
    call = client.aio.interactions.calls[0]
    assert call["input"] == [
        {
            "type": "image",
            "data": base64.b64encode(b"png-bytes").decode(),
            "mime_type": "image/png",
        },
        {"type": "text", "text": "A marble rolling"},
    ]
    assert call["generation_config"] == {"video_config": {"task": "image_to_video"}}


async def test_first_last_frame(settings: Settings, tmp_path: Path, image: Path) -> None:
    last = tmp_path / "last.JPG"
    last.write_bytes(b"jpg")
    backend, client = make(settings)
    await backend.generate(
        req(image_path=str(image), last_frame_path=str(last), duration_seconds=8), tmp_path
    )
    call = client.aio.interactions.calls[0]
    assert [p["type"] for p in call["input"]] == ["image", "image", "text"]
    assert call["input"][1]["mime_type"] == "image/jpeg"
    assert "generation_config" not in call
    assert call["response_format"]["duration"] == "8s"


@pytest.mark.parametrize("duration", [None, 11, 15])
async def test_first_last_frame_duration_limit(
    settings: Settings, tmp_path: Path, image: Path, duration: int | None
) -> None:
    backend, client = make(settings)
    request = req(image_path=str(image), last_frame_path=str(image), duration_seconds=duration)
    if duration is None:  # default 10 s is allowed
        await backend.generate(request, tmp_path)
        return
    with pytest.raises(UnsupportedFeatureError, match="3-10"):
        await backend.generate(request, tmp_path)
    assert client.aio.interactions.calls == []


async def test_reference_images(settings: Settings, tmp_path: Path, image: Path) -> None:
    other = tmp_path / "yarn.webp"
    other.write_bytes(b"webp")
    backend, client = make(settings)
    await backend.generate(
        req(
            reference_images=[
                ReferenceImage(image_path=str(image)),
                ReferenceImage(image_path=str(other)),
            ]
        ),
        tmp_path,
    )
    call = client.aio.interactions.calls[0]
    assert [p.get("mime_type") for p in call["input"]] == ["image/png", "image/webp", None]
    assert call["generation_config"] == {"video_config": {"task": "reference_to_video"}}


async def test_high_resolution_uses_uri_delivery(settings: Settings, tmp_path: Path) -> None:
    uri = "https://generativelanguage.googleapis.com/v1beta/files/abc123:download?alt=media"
    files = FakeFiles(states=["PROCESSING", "ACTIVE"])
    backend, client = make(
        settings, interactions=FakeInteractions(interaction(data=None, uri=uri)), files=files
    )
    [result] = await backend.generate(req(resolution=Resolution.UHD_4K), tmp_path)
    assert client.aio.interactions.calls[0]["response_format"]["delivery"] == "uri"
    assert files.gets[0] == "files/abc123"
    assert files.downloads == [uri]
    assert Path(result.video_path).read_bytes() == VIDEO_BYTES


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"model": "veo-3"}, "Unknown model"),
        ({"duration_seconds": 2}, "durations"),
        ({"duration_seconds": 16}, "durations"),
        ({"number_of_videos": 2}, "at most 1"),
        ({"negative_prompt": "blur"}, "negative_prompt"),
        ({"seed": 1}, "seed"),
        ({"generate_audio": False}, "audio"),
        ({"reference_images": [ReferenceImage(image_path="x.png")] * 7}, "at most 6"),
        (
            {"reference_images": [ReferenceImage(image_path="x.png", reference_type="style")]},
            "reference types",
        ),
    ],
)
async def test_validation_errors(
    settings: Settings, tmp_path: Path, kwargs: dict, match: str
) -> None:
    backend, client = make(settings)
    request = GenerateRequest(prompt="p", **{"model": OMNI_MODEL_ID, **kwargs})
    with pytest.raises(VideoGenerationError, match=match):
        await backend.generate(request, tmp_path)
    assert client.aio.interactions.calls == []


async def test_missing_image(settings: Settings, tmp_path: Path) -> None:
    backend, client = make(settings)
    with pytest.raises(VideoGenerationError, match="not found"):
        await backend.generate(req(image_path=str(tmp_path / "nope.png")), tmp_path)
    assert client.aio.interactions.calls == []


async def test_unsupported_image_type(settings: Settings, tmp_path: Path) -> None:
    bad = tmp_path / "doc.txt"
    bad.write_text("x")
    backend, _ = make(settings)
    with pytest.raises(VideoGenerationError, match="Unsupported image type"):
        await backend.generate(req(image_path=str(bad)), tmp_path)


async def test_blocked_response(settings: Settings, tmp_path: Path) -> None:
    blocked = interaction(
        id="v1_blocked",
        status="failed",
        data=None,
        text="I can't make that video.",
        errors=[{"code": "SAFETY", "message": "Prompt blocked"}],
    )
    backend, _ = make(settings, interactions=FakeInteractions(blocked))
    with pytest.raises(VideoGenerationError) as info:
        await backend.generate(req(), tmp_path)
    message = str(info.value)
    for fragment in ("no video", "failed", "SAFETY: Prompt blocked", "can't make", "v1_blocked"):
        assert fragment in message
    assert list(tmp_path.iterdir()) == []


async def test_completed_without_video(settings: Settings, tmp_path: Path) -> None:
    backend, _ = make(settings, interactions=FakeInteractions(interaction(data=None)))
    with pytest.raises(VideoGenerationError, match="status: completed"):
        await backend.generate(req(), tmp_path)


async def test_api_exception(settings: Settings, tmp_path: Path) -> None:
    backend, _ = make(settings, interactions=FakeInteractions(RuntimeError("quota exhausted")))
    with pytest.raises(VideoGenerationError, match="quota exhausted") as info:
        await backend.generate(req(), tmp_path)
    assert isinstance(info.value.__cause__, RuntimeError)


async def test_timeout_and_progress(tmp_path: Path) -> None:
    settings = Settings(
        api_key="k", output_dir=tmp_path, timeout_seconds=0.05, poll_interval_seconds=0.01
    )
    backend, _ = make(settings, interactions=FakeInteractions(delay=5))
    reports: list[tuple[float, str]] = []

    async def progress(elapsed: float, message: str) -> None:
        reports.append((elapsed, message))

    with pytest.raises(VideoGenerationError, match="did not finish within"):
        await backend.generate(req(), tmp_path, progress)
    heartbeats = [r for r in reports if r[1] == "Generating video"]
    assert len(heartbeats) >= 2
    assert heartbeats[-1][0] > heartbeats[0][0]


async def test_failing_progress_callback_is_ignored(settings: Settings, tmp_path: Path) -> None:
    backend, _ = make(settings)

    async def progress(elapsed: float, message: str) -> None:
        raise RuntimeError("sink closed")

    [result] = await backend.generate(req(), tmp_path, progress)
    assert Path(result.video_path).exists()


async def test_extend_via_source_id(settings: Settings, tmp_path: Path) -> None:
    backend, client = make(settings, interactions=FakeInteractions(interaction(id="v1_ext")))
    result = await backend.extend(
        ExtendRequest(
            prompt="Continue the scene", model=OMNI_MODEL_ID, source_id="v1_abc", duration_seconds=5
        ),
        tmp_path,
    )
    call = client.aio.interactions.calls[0]
    assert call["previous_interaction_id"] == "v1_abc"
    assert call["input"] == "Continue the scene"
    assert call["store"] is True
    assert call["response_format"] == {"type": "video", "duration": "5s"}
    assert call["generation_config"] == {"video_config": {"task": "extend"}}
    assert result.source_id == "v1_ext"
    assert Path(result.video_path).read_bytes() == VIDEO_BYTES
    assert Path(result.video_path).name.startswith("omni_extended_")


async def test_extend_duration_limit(settings: Settings, tmp_path: Path) -> None:
    backend, client = make(settings)
    with pytest.raises(UnsupportedFeatureError, match="3-10"):
        await backend.extend(
            ExtendRequest(prompt="go", model=OMNI_MODEL_ID, source_id="v1", duration_seconds=12),
            tmp_path,
        )
    assert client.aio.interactions.calls == []


async def test_extend_local_video_uploads(settings: Settings, tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"local-video")
    files = FakeFiles(states=["PROCESSING", "PROCESSING", "ACTIVE"])
    backend, client = make(settings, files=files)
    result = await backend.extend(
        ExtendRequest(prompt="Continue", model=OMNI_MODEL_ID, video_path=str(clip)), tmp_path
    )
    assert files.uploads[0]["content"] == b"local-video"
    assert files.uploads[0]["config"]["mime_type"] == "video/mp4"
    call = client.aio.interactions.calls[0]
    assert call["input"][0] == {
        "type": "video",
        "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc123",
    }
    assert call["input"][1] == {"type": "text", "text": "Continue"}
    assert "previous_interaction_id" not in call
    assert "response_format" not in call
    assert result.source_id == "v1_abc"


async def test_upload_processing_failed(settings: Settings, tmp_path: Path) -> None:
    clip = tmp_path / "clip.mov"
    clip.write_bytes(b"v")
    backend, client = make(settings, files=FakeFiles(states=["PROCESSING", "FAILED"]))
    with pytest.raises(VideoGenerationError, match="failed processing"):
        await backend.edit(
            EditRequest(prompt="x", model=OMNI_MODEL_ID, video_path=str(clip)), tmp_path
        )
    assert client.aio.interactions.calls == []


async def test_edit_via_source_id(settings: Settings, tmp_path: Path) -> None:
    backend, client = make(settings, interactions=FakeInteractions(interaction(id="v1_edit")))
    result = await backend.edit(
        EditRequest(
            prompt="Make the violin invisible",
            model=OMNI_MODEL_ID,
            source_id="v1_abc",
            resolution=Resolution.SD_360P,
        ),
        tmp_path,
    )
    call = client.aio.interactions.calls[0]
    assert call["previous_interaction_id"] == "v1_abc"
    assert call["response_format"] == {"type": "video", "resolution": "360p"}
    assert call["generation_config"] == {"video_config": {"task": "edit"}}
    assert result.source_id == "v1_edit"
    assert Path(result.video_path).name.startswith("omni_edited_")


@pytest.mark.parametrize("kwargs", [{}, {"source_id": "v1", "video_path": "a.mp4"}])
async def test_edit_requires_exactly_one_source(
    settings: Settings, tmp_path: Path, kwargs: dict
) -> None:
    backend, _ = make(settings)
    with pytest.raises(VideoGenerationError, match="exactly one"):
        await backend.edit(EditRequest(prompt="x", model=OMNI_MODEL_ID, **kwargs), tmp_path)


async def test_edit_unsupported_video_type(settings: Settings, tmp_path: Path) -> None:
    clip = tmp_path / "clip.mkv"
    clip.write_bytes(b"v")
    backend, _ = make(settings)
    with pytest.raises(VideoGenerationError, match="Unsupported video type"):
        await backend.edit(
            EditRequest(prompt="x", model=OMNI_MODEL_ID, video_path=str(clip)), tmp_path
        )
