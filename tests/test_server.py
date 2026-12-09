"""Server tests: tools are called through the MCP server's own in-process client,
so argument schemas, structured output and error conversion are exercised for real."""

import json
from pathlib import Path
from typing import Any

import pytest
from mcp.client import Client

from veo_mcp_server import server
from veo_mcp_server.backends.base import Settings, VideoBackend
from veo_mcp_server.models import (
    AspectRatio,
    Backend,
    EditRequest,
    ExtendRequest,
    Feature,
    GenerateRequest,
    ModelSpec,
    PersonGeneration,
    ReferenceImageType,
    Resolution,
    UnsupportedFeatureError,
    VideoGenerationError,
    VideoResult,
)

OMNI_SPEC = ModelSpec(
    id="fake-omni",
    name="Fake Omni",
    backend=Backend.OMNI,
    description="Omni-like test model",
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
    default_duration=8,
    resolutions=(Resolution.SD_360P, Resolution.HD_720P, Resolution.FHD_1080P, Resolution.UHD_4K),
    max_reference_images=6,
    reference_image_types=(ReferenceImageType.ASSET, ReferenceImageType.STYLE),
    notes=("always has audio",),
)
VERTEX_SPEC = ModelSpec(
    id="fake-veo",
    name="Fake Veo",
    backend=Backend.VERTEX,
    description="Veo-like test model",
    features=(Feature.TEXT_TO_VIDEO, Feature.IMAGE_TO_VIDEO, Feature.EXTEND),
    durations=(4, 6, 8),
    default_duration=8,
    resolutions=(Resolution.HD_720P, Resolution.FHD_1080P),
    max_videos=4,
    supports_negative_prompt=True,
    supports_seed=True,
    supports_person_generation=True,
    supports_audio_toggle=True,
    supports_enhance_prompt=True,
)
VERTEX_FAST_SPEC = VERTEX_SPEC.model_copy(update={"id": "fake-veo-fast", "name": "Fake Veo Fast"})


class FakeBackend:
    """Implements the VideoBackend protocol; records requests, reports progress."""

    def __init__(self, name: Backend, models: list[ModelSpec], error: Exception | None = None):
        self.name = name
        self.models = models
        self.default_model = models[0].id
        self.error = error
        self.calls: list[tuple[str, Any, Path]] = []

    def _result(self, request: Any, n: int = 0) -> VideoResult:
        return VideoResult(
            video_path=f"/out/{self.name}_{n}.mp4",
            model=request.model,
            backend=self.name,
            prompt=request.prompt,
            duration_seconds=8.0,
            source_id=f"{self.name}-src-{n}",
        )

    async def _run(self, kind: str, request: Any, output_dir: Path, progress) -> None:
        self.calls.append((kind, request, output_dir))
        if progress is not None:
            await progress(10.0, "working")
            await progress(20.0, "still working")
        if self.error is not None:
            raise self.error

    async def generate(self, request: GenerateRequest, output_dir: Path, progress=None):
        await self._run("generate", request, output_dir, progress)
        return [self._result(request, i) for i in range(request.number_of_videos)]

    async def extend(self, request: ExtendRequest, output_dir: Path, progress=None):
        await self._run("extend", request, output_dir, progress)
        return self._result(request)

    async def edit(self, request: EditRequest, output_dir: Path, progress=None):
        await self._run("edit", request, output_dir, progress)
        if self.name is Backend.VERTEX:
            raise UnsupportedFeatureError("Vertex Veo does not support editing.")
        return self._result(request)


@pytest.fixture
def omni() -> FakeBackend:
    return FakeBackend(Backend.OMNI, [OMNI_SPEC])


@pytest.fixture
def vertex() -> FakeBackend:
    return FakeBackend(Backend.VERTEX, [VERTEX_SPEC, VERTEX_FAST_SPEC])


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(api_key="k", project="p", output_dir=tmp_path / "videos")


@pytest.fixture(autouse=True)
def reset_server():
    server.configure()
    yield
    server.configure()


@pytest.fixture
def both(settings, omni, vertex):
    server.configure(settings, {Backend.OMNI: omni, Backend.VERTEX: vertex})
    return omni, vertex


async def call(name: str, args: dict[str, Any], **kwargs):
    async with Client(server.mcp) as client:
        return await client.call_tool(name, args, **kwargs)


def error_text(result) -> str:
    assert result.is_error, result
    return result.content[0].text


def test_fake_backend_matches_protocol(omni):
    assert isinstance(omni, VideoBackend)


# --------------------------------------------------------------------------- #
# Model / backend resolution
# --------------------------------------------------------------------------- #


def test_resolve_default_is_first_backend_and_its_default_model(both):
    backend, spec = server.resolve_model()
    assert backend.name is Backend.OMNI
    assert spec.id == "fake-omni"


def test_resolve_by_model_picks_owning_backend(both):
    backend, spec = server.resolve_model("fake-veo-fast")
    assert backend.name is Backend.VERTEX
    assert spec.id == "fake-veo-fast"


def test_resolve_by_backend_uses_its_default_model(both):
    backend, spec = server.resolve_model(backend=Backend.VERTEX)
    assert backend.name is Backend.VERTEX
    assert spec.id == "fake-veo"


def test_resolve_model_and_matching_backend(both):
    backend, spec = server.resolve_model("fake-veo", Backend.VERTEX)
    assert (backend.name, spec.id) == (Backend.VERTEX, "fake-veo")


def test_resolve_unknown_model_lists_available(both):
    with pytest.raises(UnsupportedFeatureError) as exc:
        server.resolve_model("veo-2.0")
    msg = str(exc.value)
    assert "veo-2.0" in msg
    assert "fake-omni" in msg and "fake-veo" in msg and "fake-veo-fast" in msg


def test_resolve_contradiction(both):
    with pytest.raises(VideoGenerationError, match="belongs to the omni backend"):
        server.resolve_model("fake-omni", Backend.VERTEX)


def test_resolve_unconfigured_backend(settings, omni):
    server.configure(settings, {Backend.OMNI: omni})
    with pytest.raises(VideoGenerationError, match="GOOGLE_CLOUD_PROJECT"):
        server.resolve_model(backend=Backend.VERTEX)


def test_unknown_model_mentions_unconfigured_backend(settings, omni):
    server.configure(settings, {Backend.OMNI: omni})
    with pytest.raises(UnsupportedFeatureError, match="GOOGLE_CLOUD_PROJECT"):
        server.resolve_model("fake-veo")


def test_backends_created_lazily_once_from_env(monkeypatch, omni):
    calls = []

    def fake_create(settings):
        calls.append(settings)
        return {Backend.OMNI: omni}

    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.setattr(server, "create_configured_backends", fake_create)
    assert calls == []
    assert server.get_backends() == {Backend.OMNI: omni}
    server.get_backends()
    assert len(calls) == 1
    assert calls[0].api_key == "key"


def test_failed_backend_creation_is_not_cached(monkeypatch, omni):
    attempts = []

    def flaky(settings):
        attempts.append(1)
        if len(attempts) == 1:
            raise VideoGenerationError("boom")
        return {Backend.OMNI: omni}

    monkeypatch.setattr(server, "create_configured_backends", flaky)
    server.configure(Settings(api_key="k"))
    with pytest.raises(VideoGenerationError):
        server.get_backends()
    assert server.get_backends() == {Backend.OMNI: omni}


# --------------------------------------------------------------------------- #
# Tools build the right requests
# --------------------------------------------------------------------------- #


async def test_generate_video_defaults(both, settings):
    omni, vertex = both
    result = await call("generate_video", {"prompt": "a cat"})
    assert not result.is_error
    kind, request, output_dir = omni.calls[0]
    assert kind == "generate"
    assert output_dir == settings.output_dir
    assert request == GenerateRequest(prompt="a cat", model="fake-omni")
    assert vertex.calls == []
    assert result.structured_content == {
        "videos": [
            {
                "path": "/out/omni_0.mp4",
                "model": "fake-omni",
                "backend": "omni",
                "duration_seconds": 8.0,
                "source_id": "omni-src-0",
            }
        ]
    }


async def test_generate_video_all_options_on_vertex(both):
    _, vertex = both
    result = await call(
        "generate_video",
        {
            "prompt": "a dog",
            "model": "fake-veo-fast",
            "aspect_ratio": "9:16",
            "duration_seconds": 6,
            "resolution": "1080p",
            "negative_prompt": "blur",
            "number_of_videos": 2,
            "seed": 7,
            "person_generation": "allow_adult",
            "generate_audio": False,
            "enhance_prompt": True,
        },
    )
    assert not result.is_error, result.content
    request = vertex.calls[0][1]
    assert request == GenerateRequest(
        prompt="a dog",
        model="fake-veo-fast",
        aspect_ratio=AspectRatio.PORTRAIT,
        duration_seconds=6,
        resolution=Resolution.FHD_1080P,
        negative_prompt="blur",
        number_of_videos=2,
        seed=7,
        person_generation=PersonGeneration.ALLOW_ADULT,
        generate_audio=False,
        enhance_prompt=True,
    )
    assert [v["path"] for v in result.structured_content["videos"]] == [
        "/out/vertex_0.mp4",
        "/out/vertex_1.mp4",
    ]


async def test_generate_video_by_backend(both):
    _, vertex = both
    result = await call("generate_video", {"prompt": "x", "backend": "vertex"})
    assert not result.is_error
    assert vertex.calls[0][1].model == "fake-veo"


async def test_animate_image(both):
    omni, _ = both
    result = await call(
        "animate_image",
        {"prompt": "wave", "image_path": "/a.png", "last_frame_path": "/b.png", "duration_seconds": 5},
    )
    assert not result.is_error, result.content
    request = omni.calls[0][1]
    assert request.image_path == "/a.png"
    assert request.last_frame_path == "/b.png"
    assert request.duration_seconds == 5


async def test_generate_video_with_style_default_types(both):
    omni, _ = both
    result = await call(
        "generate_video_with_style",
        {"prompt": "hero walks", "reference_image_paths": ["/a.png", "/b.png"]},
    )
    assert not result.is_error, result.content
    refs = omni.calls[0][1].reference_images
    assert [(r.image_path, r.reference_type) for r in refs] == [
        ("/a.png", ReferenceImageType.ASSET),
        ("/b.png", ReferenceImageType.ASSET),
    ]


async def test_generate_video_with_style_explicit_types(both):
    omni, _ = both
    result = await call(
        "generate_video_with_style",
        {
            "prompt": "p",
            "reference_image_paths": ["/a.png", "/b.png"],
            "reference_types": ["asset", "style"],
        },
    )
    assert not result.is_error, result.content
    refs = omni.calls[0][1].reference_images
    assert [r.reference_type for r in refs] == [ReferenceImageType.ASSET, ReferenceImageType.STYLE]


async def test_generate_video_with_style_length_mismatch(both):
    omni, _ = both
    result = await call(
        "generate_video_with_style",
        {"prompt": "p", "reference_image_paths": ["/a.png", "/b.png"], "reference_types": ["style"]},
    )
    assert "reference_types has 1 entries" in error_text(result)
    assert omni.calls == []


async def test_extend_video_clip(both):
    _, vertex = both
    result = await call(
        "extend_video_clip",
        {"prompt": "more", "source_id": "gs://b/v.mp4", "backend": "vertex", "resolution": "720p"},
    )
    assert not result.is_error, result.content
    kind, request, _ = vertex.calls[0]
    assert kind == "extend"
    assert request == ExtendRequest(
        prompt="more", model="fake-veo", source_id="gs://b/v.mp4", resolution=Resolution.HD_720P
    )
    assert result.structured_content["videos"][0]["source_id"] == "vertex-src-0"


async def test_edit_video(both):
    omni, _ = both
    result = await call("edit_video", {"prompt": "night", "video_path": "/v.mp4"})
    assert not result.is_error, result.content
    kind, request, _ = omni.calls[0]
    assert kind == "edit"
    assert request == EditRequest(prompt="night", model="fake-omni", video_path="/v.mp4")


@pytest.mark.parametrize("tool", ["extend_video_clip", "edit_video"])
@pytest.mark.parametrize("args", [{}, {"source_id": "s", "video_path": "/v.mp4"}])
async def test_source_must_be_exactly_one(both, tool, args):
    omni, _ = both
    result = await call(tool, {"prompt": "p", **args})
    assert "exactly one of source_id or video_path" in error_text(result)
    assert omni.calls == []


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #


async def test_progress_is_relayed_as_elapsed_seconds(both):
    updates = []

    async def on_progress(progress, total, message):
        updates.append((progress, total, message))

    result = await call("generate_video", {"prompt": "x"}, progress_callback=on_progress)
    assert not result.is_error
    assert sorted(updates) == [(10.0, None, "working"), (20.0, None, "still working")]


async def test_progress_without_client_callback_is_fine(both):
    result = await call("extend_video_clip", {"prompt": "x", "source_id": "s"})
    assert not result.is_error


async def test_progress_relay_swallows_delivery_errors():
    class BrokenContext:
        async def report_progress(self, *args, **kwargs):
            raise RuntimeError("no request")

    await server._progress_relay(BrokenContext())(1.0, "m")  # does not raise


# --------------------------------------------------------------------------- #
# Errors surface as tool errors
# --------------------------------------------------------------------------- #


async def test_backend_error_is_tool_error(settings):
    failing = FakeBackend(Backend.OMNI, [OMNI_SPEC], error=VideoGenerationError("Blocked by safety filter."))
    server.configure(settings, {Backend.OMNI: failing})
    result = await call("generate_video", {"prompt": "x"})
    assert "Blocked by safety filter." in error_text(result)
    assert result.structured_content is None


async def test_unexpected_error_is_short_tool_error_and_logged(settings, caplog):
    failing = FakeBackend(Backend.OMNI, [OMNI_SPEC], error=KeyError("secret-internal"))
    server.configure(settings, {Backend.OMNI: failing})
    with caplog.at_level("ERROR", logger="veo_mcp_server"):
        result = await call("generate_video", {"prompt": "x"})
    text = error_text(result)
    assert "Unexpected internal error (KeyError)" in text
    assert "Traceback" not in text and "secret-internal" not in text
    assert any(r.exc_info for r in caplog.records if r.name == "veo_mcp_server")


async def test_unknown_model_is_tool_error(both):
    text = error_text(await call("generate_video", {"prompt": "x", "model": "veo-2.0"}))
    assert "Unknown model 'veo-2.0'" in text and "fake-veo-fast" in text


async def test_contradiction_is_tool_error(both):
    text = error_text(await call("generate_video", {"prompt": "x", "model": "fake-omni", "backend": "vertex"}))
    assert "belongs to the omni backend" in text


async def test_capability_violation_is_tool_error(both):
    omni, _ = both
    text = error_text(await call("generate_video", {"prompt": "x", "negative_prompt": "blur"}))
    assert "does not support negative_prompt" in text
    assert omni.calls == []


async def test_request_validation_error_is_readable_tool_error(both):
    text = error_text(await call("generate_video", {"prompt": ""}))
    assert "Invalid request: prompt:" in text
    assert "Traceback" not in text


async def test_schema_rejects_bad_enum_value(both):
    text = error_text(await call("generate_video", {"prompt": "x", "aspect_ratio": "4:3"}))
    assert "aspect_ratio" in text


async def test_unsupported_edit_is_tool_error(both):
    text = error_text(await call("edit_video", {"prompt": "x", "source_id": "s", "backend": "vertex"}))
    assert "does not support editing" in text


async def test_no_backend_configured_is_tool_error(tmp_path):
    server.configure(Settings(output_dir=tmp_path))
    text = error_text(await call("generate_video", {"prompt": "x"}))
    assert "No backend is configured" in text


# --------------------------------------------------------------------------- #
# list_models
# --------------------------------------------------------------------------- #


async def test_list_models_both_backends(both, settings):
    result = await call("list_models", {})
    assert not result.is_error
    data = result.structured_content
    assert data["default_backend"] == "omni"
    assert data["default_model"] == "fake-omni"
    assert data["unconfigured_backends"] == []
    assert data["output_dir"] == str(settings.output_dir)
    by_id = {m["id"]: m for m in data["models"]}
    assert list(by_id) == ["fake-omni", "fake-veo", "fake-veo-fast"]
    assert [m["is_default"] for m in data["models"]] == [True, False, False]
    veo = by_id["fake-veo"]
    assert veo["backend"] == "vertex"
    assert veo["durations"] == [4, 6, 8]
    assert veo["resolutions"] == ["720p", "1080p"]
    assert veo["aspect_ratios"] == ["16:9", "9:16"]
    assert veo["max_videos"] == 4
    assert veo["supports_negative_prompt"] is True
    assert "video-extension" in veo["features"]
    omni = by_id["fake-omni"]
    assert omni["max_reference_images"] == 6
    assert omni["reference_image_types"] == ["asset", "style"]
    assert omni["notes"] == ["always has audio"]
    assert omni["description"] == "Omni-like test model"


async def test_list_models_reports_unconfigured_backend(tmp_path, vertex):
    server.configure(Settings(project="p", output_dir=tmp_path), {Backend.VERTEX: vertex})
    data = (await call("list_models", {})).structured_content
    assert data["default_backend"] == "vertex"
    assert [m["id"] for m in data["models"]] == ["fake-veo", "fake-veo-fast"]
    assert data["unconfigured_backends"] == [
        {"backend": "omni", "how_to_enable": server.BACKEND_SETUP[Backend.OMNI]}
    ]
    assert "GEMINI_API_KEY" in server.BACKEND_SETUP[Backend.OMNI]


async def test_list_models_with_nothing_configured(tmp_path):
    server.configure(Settings(output_dir=tmp_path, default_backend=Backend.VERTEX))
    result = await call("list_models", {})
    assert not result.is_error
    data = result.structured_content
    assert data["models"] == []
    assert data["default_model"] is None
    assert {u["backend"] for u in data["unconfigured_backends"]} == {"omni", "vertex"}
    assert any("No backend is configured" in n for n in data["notes"])
    assert any("VEO_BACKEND=vertex" in n for n in data["notes"])


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


async def test_tool_list_and_schemas_expose_enums():
    async with Client(server.mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {
        "generate_video",
        "animate_image",
        "generate_video_with_style",
        "extend_video_clip",
        "edit_video",
        "list_models",
    }
    schema = tools["generate_video"].input_schema
    defs = schema["$defs"]
    assert defs["AspectRatio"]["enum"] == ["16:9", "9:16"]
    assert defs["Resolution"]["enum"] == ["360p", "720p", "1080p", "4k"]
    assert defs["PersonGeneration"]["enum"] == ["allow_all", "allow_adult", "dont_allow"]
    assert defs["Backend"]["enum"] == ["omni", "vertex"]
    props = schema["properties"]
    assert schema["required"] == ["prompt"]
    assert {"type": "integer"} in props["duration_seconds"]["anyOf"]
    for name in ("generate_video", "animate_image", "generate_video_with_style", "extend_video_clip", "edit_video"):
        for pname, prop in tools[name].input_schema["properties"].items():
            assert prop.get("description"), f"{name}.{pname} has no description"
    style = tools["generate_video_with_style"].input_schema
    assert style["$defs"]["ReferenceImageType"]["enum"] == ["asset", "style"]
    assert "source_id" in tools["extend_video_clip"].description
    assert "source_id" in json.dumps(tools["generate_video"].output_schema)
