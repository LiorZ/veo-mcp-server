"""Tests for the Vertex AI Veo backend, using a fake google-genai client (no network)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from veo_mcp_server.backends import vertex as vertex_module
from veo_mcp_server.backends.base import Settings, VideoBackend
from veo_mcp_server.backends.vertex import VertexVeoBackend
from veo_mcp_server.models import (
    Backend,
    ConfigurationError,
    EditRequest,
    ExtendRequest,
    GenerateRequest,
    PersonGeneration,
    ReferenceImage,
    ReferenceImageType,
    Resolution,
    UnsupportedFeatureError,
    VideoGenerationError,
)

PNG = b"\x89PNG\r\n\x1a\nfake"


def make_op(done=True, videos=None, error=None, filtered_count=None, reasons=None, response=True):
    resp = None
    if response:
        resp = types.GenerateVideosResponse(
            generated_videos=None
            if videos is None
            else [types.GeneratedVideo(video=v) for v in videos],
            rai_media_filtered_count=filtered_count,
            rai_media_filtered_reasons=reasons,
        )
    return types.GenerateVideosOperation(
        name="projects/p/locations/us-central1/operations/op1",
        done=done,
        error=error,
        response=resp if done else None,
    )


class FakeModels:
    def __init__(self, client):
        self.client = client

    async def generate_videos(self, **kwargs):
        self.client.calls.append(kwargs)
        if self.client.raise_on_generate is not None:
            raise self.client.raise_on_generate
        return self.client.ops.pop(0)


class FakeOperations:
    def __init__(self, client):
        self.client = client

    async def get(self, operation):
        self.client.polls += 1
        return self.client.ops.pop(0)


class FakeClient:
    def __init__(self, ops, raise_on_generate=None):
        self.ops = list(ops)
        self.calls = []
        self.polls = 0
        self.raise_on_generate = raise_on_generate
        self.aio = SimpleNamespace(models=FakeModels(self), operations=FakeOperations(self))


def settings(**kw):
    base = dict(project="p", poll_interval_seconds=0.001, timeout_seconds=2.0)
    base.update(kw)
    return Settings(**base)


def video_bytes(data=b"mp4data"):
    return types.Video(video_bytes=data, mime_type="video/mp4")


def backend_with(ops, **settings_kw):
    client = FakeClient(ops)
    return VertexVeoBackend(settings(**settings_kw), client=client), client


@pytest.fixture
def png(tmp_path):
    def _make(name="img.png"):
        p = tmp_path / name
        p.write_bytes(PNG)
        return str(p)

    return _make


def req(**kw):
    base = dict(prompt="a cat", model="veo-3.1-generate-001")
    base.update(kw)
    return GenerateRequest(**base)


# --------------------------------------------------------------------------- basics


def test_protocol_and_specs():
    b = VertexVeoBackend(settings(), client=FakeClient([]))
    assert isinstance(b, VideoBackend)
    assert b.name is Backend.VERTEX
    assert b.default_model == "veo-3.1-generate-001"
    ids = {s.id: s for s in b.models}
    assert set(ids) == {
        "veo-3.1-generate-001",
        "veo-3.1-fast-generate-001",
        "veo-3.1-lite-generate-001",
    }
    assert Resolution.UHD_4K in ids["veo-3.1-generate-001"].resolutions
    assert Resolution.UHD_4K not in ids["veo-3.1-fast-generate-001"].resolutions
    assert ids["veo-3.1-lite-generate-001"].max_reference_images == 0
    assert all(s.max_videos == 4 for s in b.models)
    assert ids["veo-3.1-generate-001"].reference_image_types == (ReferenceImageType.ASSET,)


async def test_text_to_video_saves_bytes(tmp_path):
    b, client = backend_with([make_op(videos=[video_bytes(b"hello")])])
    results = await b.generate(req(), tmp_path)
    assert len(results) == 1
    r = results[0]
    assert Path(r.video_path).read_bytes() == b"hello"
    assert r.backend is Backend.VERTEX
    assert r.source_id is None
    assert r.duration_seconds == 8
    call = client.calls[0]
    assert call["model"] == "veo-3.1-generate-001"
    assert call["source"].prompt == "a cat"
    assert call["source"].image is None


async def test_unset_optional_fields_not_sent(tmp_path):
    b, client = backend_with([make_op(videos=[video_bytes()])])
    await b.generate(req(), tmp_path)
    sent = client.calls[0]["config"].model_dump(exclude_none=True)
    assert sent == {"aspect_ratio": "16:9", "resolution": "720p"}


async def test_all_optional_fields_mapped(tmp_path):
    b, client = backend_with(
        [make_op(videos=[video_bytes()] * 2)], output_gcs_uri="gs://bucket/out/"
    )
    # Bytes are returned alongside the gs:// setting here only to keep the fake simple.
    await b.generate(
        req(
            aspect_ratio="9:16",
            resolution="4k",
            duration_seconds=6,
            number_of_videos=2,
            negative_prompt="blur",
            seed=42,
            person_generation=PersonGeneration.DONT_ALLOW,
            generate_audio=False,
        ),
        tmp_path,
    )
    cfg = client.calls[0]["config"]
    assert cfg.aspect_ratio == "9:16"
    assert cfg.resolution == "4k"
    assert cfg.duration_seconds == 6
    assert cfg.number_of_videos == 2
    assert cfg.negative_prompt == "blur"
    assert cfg.seed == 42
    assert cfg.person_generation == "dont_allow"
    assert cfg.generate_audio is False
    assert cfg.output_gcs_uri == "gs://bucket/out/"
    assert cfg.enhance_prompt is None


async def test_image_and_last_frame(tmp_path, png):
    b, client = backend_with([make_op(videos=[video_bytes()])])
    await b.generate(req(image_path=png("first.png"), last_frame_path=png("last.png")), tmp_path)
    call = client.calls[0]
    assert call["source"].image.image_bytes == PNG
    assert call["source"].image.mime_type == "image/png"
    assert call["config"].last_frame.image_bytes == PNG


async def test_reference_images(tmp_path, png):
    b, client = backend_with([make_op(videos=[video_bytes()])])
    refs = [ReferenceImage(image_path=png(f"r{i}.png")) for i in range(3)]
    results = await b.generate(req(reference_images=refs), tmp_path)
    cfg = client.calls[0]["config"]
    assert len(cfg.reference_images) == 3
    assert cfg.reference_images[0].reference_type == types.VideoGenerationReferenceType.ASSET
    assert cfg.reference_images[0].image.image_bytes == PNG
    assert cfg.duration_seconds == 8
    assert results[0].duration_seconds == 8


async def test_multiple_videos(tmp_path):
    b, _ = backend_with([make_op(videos=[video_bytes(b"a"), video_bytes(b"b"), video_bytes(b"c")])])
    results = await b.generate(req(number_of_videos=3), tmp_path)
    assert [Path(r.video_path).read_bytes() for r in results] == [b"a", b"b", b"c"]
    assert len({r.video_path for r in results}) == 3


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(model="veo-3.1-fast-generate-001", resolution="4k"),
        dict(model="veo-3.1-lite-generate-001", resolution="4k"),
        dict(resolution="360p"),
        dict(duration_seconds=5),
        dict(number_of_videos=5),
        dict(enhance_prompt=True),
        dict(model="veo-2.0-generate-001"),
    ],
)
async def test_validation_failures(tmp_path, kwargs):
    b, client = backend_with([])
    with pytest.raises(UnsupportedFeatureError):
        await b.generate(req(**kwargs), tmp_path)
    assert client.calls == []


async def test_references_rejected_on_lite(tmp_path, png):
    b, client = backend_with([])
    with pytest.raises(UnsupportedFeatureError, match="reference"):
        await b.generate(
            req(
                model="veo-3.1-lite-generate-001",
                reference_images=[ReferenceImage(image_path=png())],
            ),
            tmp_path,
        )
    assert client.calls == []


async def test_references_require_8_seconds(tmp_path, png):
    b, _ = backend_with([])
    with pytest.raises(UnsupportedFeatureError, match="8-second"):
        await b.generate(
            req(duration_seconds=4, reference_images=[ReferenceImage(image_path=png())]),
            tmp_path,
        )


async def test_style_reference_rejected(tmp_path, png):
    b, _ = backend_with([])
    ref = ReferenceImage(image_path=png(), reference_type=ReferenceImageType.STYLE)
    with pytest.raises(UnsupportedFeatureError, match="asset"):
        await b.generate(req(reference_images=[ref]), tmp_path)


async def test_bad_image_type_and_missing_file(tmp_path):
    gif = tmp_path / "x.gif"
    gif.write_bytes(b"GIF89a")
    b, client = backend_with([])
    with pytest.raises(UnsupportedFeatureError, match="JPEG or PNG"):
        await b.generate(req(image_path=str(gif)), tmp_path)
    with pytest.raises(VideoGenerationError, match="not found"):
        await b.generate(req(image_path=str(tmp_path / "missing.png")), tmp_path)
    assert client.calls == []


async def test_seed_out_of_range(tmp_path):
    b, _ = backend_with([])
    with pytest.raises(VideoGenerationError, match="seed"):
        await b.generate(req(seed=2**32), tmp_path)


# --------------------------------------------------------------------------- polling


async def test_polls_until_done_with_progress(tmp_path):
    ops = [make_op(done=False), make_op(done=False), make_op(videos=[video_bytes()])]
    b, client = backend_with(ops)
    seen = []

    async def progress(elapsed, message):
        seen.append((elapsed, message))

    results = await b.generate(req(), tmp_path, progress)
    assert len(results) == 1
    assert client.polls == 2
    assert len(seen) == 2
    assert all(isinstance(e, float) and "Veo" in m for e, m in seen)


async def test_timeout(tmp_path):
    ops = [make_op(done=False) for _ in range(10_000)]
    b, _ = backend_with(ops, timeout_seconds=0.05, poll_interval_seconds=0.01)
    with pytest.raises(VideoGenerationError, match="did not finish within"):
        await b.generate(req(), tmp_path)


# --------------------------------------------------------------------------- failures


async def test_operation_error(tmp_path):
    b, _ = backend_with([make_op(error={"code": 3, "message": "bad input"}, response=False)])
    with pytest.raises(VideoGenerationError, match="bad input"):
        await b.generate(req(), tmp_path)


async def test_missing_response(tmp_path):
    b, _ = backend_with([make_op(response=False)])
    with pytest.raises(VideoGenerationError, match="without a response"):
        await b.generate(req(), tmp_path)


async def test_empty_result(tmp_path):
    b, _ = backend_with([make_op(videos=[])])
    with pytest.raises(VideoGenerationError, match="no videos"):
        await b.generate(req(), tmp_path)


async def test_filtered_result(tmp_path):
    b, _ = backend_with([make_op(videos=None, filtered_count=1, reasons=["Child content"])])
    with pytest.raises(VideoGenerationError, match="Child content"):
        await b.generate(req(), tmp_path)
    assert not list(tmp_path.glob("*.mp4"))


async def test_api_exception_converted(tmp_path):
    err = genai_errors.ClientError(
        400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "nope"}}
    )
    client = FakeClient([], raise_on_generate=err)
    b = VertexVeoBackend(settings(), client=client)
    with pytest.raises(VideoGenerationError, match="400 INVALID_ARGUMENT.*nope"):
        await b.generate(req(), tmp_path)


async def test_auth_exception_converted(tmp_path):
    from google.auth.exceptions import DefaultCredentialsError

    client = FakeClient([], raise_on_generate=DefaultCredentialsError("no creds"))
    b = VertexVeoBackend(settings(), client=client)
    with pytest.raises(ConfigurationError, match="application-default"):
        await b.generate(req(), tmp_path)


# --------------------------------------------------------------------------- GCS results


async def test_gcs_result_downloaded_and_source_id(tmp_path, monkeypatch):
    downloaded = []

    def fake_download(uri, dest):
        downloaded.append(uri)
        Path(dest).write_bytes(b"from-gcs")

    monkeypatch.setattr(vertex_module, "download_gcs_object", fake_download)
    uri = "gs://bucket/out/sample_0.mp4"
    b, _ = backend_with(
        [make_op(videos=[types.Video(uri=uri, mime_type="video/mp4")])],
        output_gcs_uri="gs://bucket/out/",
    )
    [r] = await b.generate(req(), tmp_path)
    assert downloaded == [uri]
    assert r.source_id == uri
    assert Path(r.video_path).read_bytes() == b"from-gcs"


async def test_gcs_download_failure_names_uri(tmp_path, monkeypatch):
    def boom(uri, dest):
        raise OSError("network down")

    monkeypatch.setattr(vertex_module, "download_gcs_object", boom)
    uri = "gs://bucket/out/sample_0.mp4"
    b, _ = backend_with([make_op(videos=[types.Video(uri=uri)])])
    with pytest.raises(VideoGenerationError, match="gs://bucket/out/sample_0.mp4"):
        await b.generate(req(), tmp_path)


def test_download_gcs_object_builds_authorized_request(tmp_path, monkeypatch):
    import google.auth
    import google.auth.transport.requests as gat

    requested = []

    class FakeResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_content(self, chunk_size):
            yield b"abc"
            yield b"def"

    class FakeSession:
        def __init__(self, creds):
            assert creds == "creds"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, **kw):
            requested.append(url)
            return FakeResponse()

    monkeypatch.setattr(google.auth, "default", lambda scopes: ("creds", "proj"))
    monkeypatch.setattr(gat, "AuthorizedSession", FakeSession)
    dest = tmp_path / "v.mp4"
    vertex_module.download_gcs_object("gs://my-bucket/a dir/v.mp4", dest)
    assert dest.read_bytes() == b"abcdef"
    assert requested == [
        "https://storage.googleapis.com/storage/v1/b/my-bucket/o/a%20dir%2Fv.mp4?alt=media"
    ]


# --------------------------------------------------------------------------- extend / edit


async def test_extend_from_gcs_source_id(tmp_path):
    b, client = backend_with([make_op(videos=[video_bytes(b"longer")])])
    r = await b.extend(
        ExtendRequest(
            prompt="keep going",
            model="veo-3.1-fast-generate-001",
            source_id="gs://bucket/out/sample_0.mp4",
            resolution="1080p",
        ),
        tmp_path,
    )
    call = client.calls[0]
    assert call["source"].video.uri == "gs://bucket/out/sample_0.mp4"
    assert call["source"].video.mime_type == "video/mp4"
    assert call["source"].prompt == "keep going"
    assert call["config"].model_dump(exclude_none=True) == {"resolution": "1080p"}
    assert Path(r.video_path).read_bytes() == b"longer"


async def test_extend_from_local_file(tmp_path):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"orig")
    b, client = backend_with([make_op(videos=[video_bytes()])])
    await b.extend(
        ExtendRequest(prompt="more", model="veo-3.1-generate-001", video_path=str(src)),
        tmp_path,
    )
    assert client.calls[0]["source"].video.video_bytes == b"orig"


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        (dict(source_id="gs://b/v.mp4", duration_seconds=8), UnsupportedFeatureError),
        (dict(source_id="gs://b/v.mp4", resolution="4k", model="veo-3.1-lite-generate-001"),
         UnsupportedFeatureError),
        (dict(source_id="interaction-123"), VideoGenerationError),
        (dict(), VideoGenerationError),
        (dict(source_id="gs://b/v.mp4", video_path="x.mp4"), VideoGenerationError),
    ],
)
async def test_extend_validation(tmp_path, kwargs, exc):
    b, client = backend_with([])
    base = dict(prompt="p", model="veo-3.1-generate-001")
    base.update(kwargs)
    with pytest.raises(exc):
        await b.extend(ExtendRequest(**base), tmp_path)
    assert client.calls == []


async def test_edit_unsupported(tmp_path):
    b, _ = backend_with([])
    with pytest.raises(UnsupportedFeatureError, match="omni backend"):
        await b.edit(
            EditRequest(prompt="make it red", model="veo-3.1-generate-001", source_id="gs://b/v"),
            tmp_path,
        )
