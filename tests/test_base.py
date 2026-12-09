from pathlib import Path

import pytest

from veo_mcp_server.backends import create_backend, create_configured_backends
from veo_mcp_server.backends.base import Settings, find_spec, unique_output_path
from veo_mcp_server.models import (
    Backend,
    ConfigurationError,
    Feature,
    ModelSpec,
    Resolution,
    UnsupportedFeatureError,
)


def test_from_env_defaults():
    s = Settings.from_env({})
    assert s == Settings()
    assert s.api_key is None and s.project is None
    assert s.location == "us-central1"
    assert s.output_dir == Path("./generated_videos")
    assert s.timeout_seconds == 600.0
    assert s.poll_interval_seconds == 10.0
    assert s.configured_backends() == []


def test_from_env_reads_everything():
    s = Settings.from_env(
        {
            "GEMINI_API_KEY": "gk",
            "GOOGLE_CLOUD_PROJECT": "proj",
            "GOOGLE_CLOUD_LOCATION": "europe-west4",
            "VEO_OUTPUT_GCS_URI": "gs://bucket/out",
            "VEO_BACKEND": " Vertex ",
            "VEO_OUTPUT_DIR": "/tmp/v",
            "VEO_TIMEOUT_SECONDS": "30",
            "VEO_POLL_INTERVAL_SECONDS": "0.5",
        }
    )
    assert s.api_key == "gk"
    assert s.project == "proj"
    assert s.location == "europe-west4"
    assert s.output_gcs_uri == "gs://bucket/out"
    assert s.default_backend is Backend.VERTEX
    assert s.output_dir == Path("/tmp/v")
    assert s.timeout_seconds == 30.0
    assert s.poll_interval_seconds == 0.5


def test_google_api_key_fallback_and_precedence():
    assert Settings.from_env({"GOOGLE_API_KEY": "g"}).api_key == "g"
    assert Settings.from_env({"GOOGLE_API_KEY": "g", "GEMINI_API_KEY": "m"}).api_key == "m"
    assert Settings.from_env({"GEMINI_API_KEY": ""}).api_key is None


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"GEMINI_API_KEY": "k"}, [Backend.OMNI]),
        ({"GOOGLE_CLOUD_PROJECT": "p"}, [Backend.VERTEX]),
        ({"GEMINI_API_KEY": "k", "GOOGLE_CLOUD_PROJECT": "p"}, [Backend.OMNI, Backend.VERTEX]),
        (
            {"GEMINI_API_KEY": "k", "GOOGLE_CLOUD_PROJECT": "p", "VEO_BACKEND": "vertex"},
            [Backend.VERTEX, Backend.OMNI],
        ),
        (
            {"GEMINI_API_KEY": "k", "GOOGLE_CLOUD_PROJECT": "p", "VEO_BACKEND": "omni"},
            [Backend.OMNI, Backend.VERTEX],
        ),
        # A default that is not configured is ignored.
        ({"GEMINI_API_KEY": "k", "VEO_BACKEND": "vertex"}, [Backend.OMNI]),
        ({"VEO_BACKEND": "omni"}, []),
    ],
)
def test_configured_backends_order(env, expected):
    assert Settings.from_env(env).configured_backends() == expected


def test_bad_backend_value():
    with pytest.raises(ConfigurationError, match="VEO_BACKEND must be one of: omni, vertex"):
        Settings.from_env({"VEO_BACKEND": "gemini"})


@pytest.mark.parametrize("var", ["VEO_TIMEOUT_SECONDS", "VEO_POLL_INTERVAL_SECONDS"])
def test_bad_number(var):
    with pytest.raises(ConfigurationError, match="must be numbers"):
        Settings.from_env({var: "soon"})


SPECS = [
    ModelSpec(
        id=model_id,
        name=model_id,
        backend=Backend.VERTEX,
        description="",
        features=(Feature.TEXT_TO_VIDEO,),
        durations=(8,),
        default_duration=8,
        resolutions=(Resolution.HD_720P,),
    )
    for model_id in ("a", "b")
]


def test_find_spec():
    assert find_spec(SPECS, "b") is SPECS[1]
    with pytest.raises(UnsupportedFeatureError, match=r"Unknown model 'c'\. Available: a, b\."):
        find_spec(SPECS, "c")


def test_unique_output_path(tmp_path):
    out = tmp_path / "nested" / "dir"
    first = unique_output_path("video", out)
    assert out.is_dir()
    assert first.parent == out
    assert first.name.startswith("video_") and first.suffix == ".mp4"
    assert not first.exists()
    first.touch()
    second = unique_output_path("video", out)
    assert second != first and not second.exists()
    second.touch()
    third = unique_output_path("video", out)
    assert len({first, second, third}) == 3
    assert unique_output_path("img", out, suffix=".png").suffix == ".png"


def test_create_configured_backends_with_nothing_configured():
    with pytest.raises(ConfigurationError, match="No backend is configured"):
        create_configured_backends(Settings())


@pytest.mark.parametrize(
    ("name", "missing"), [(Backend.OMNI, "GEMINI_API_KEY"), (Backend.VERTEX, "GOOGLE_CLOUD_PROJECT")]
)
def test_create_backend_without_credentials(name, missing):
    with pytest.raises(ConfigurationError, match=missing):
        create_backend(name, Settings())
