"""Backend registry. Backends are imported lazily so one can be used without the other."""

from veo_mcp_server.backends.base import Settings, VideoBackend
from veo_mcp_server.models import Backend, ConfigurationError


def create_backend(name: Backend, settings: Settings) -> VideoBackend:
    if name is Backend.OMNI:
        if not settings.api_key:
            raise ConfigurationError(
                "The omni backend needs GEMINI_API_KEY (or GOOGLE_API_KEY) to be set."
            )
        from veo_mcp_server.backends.omni import OmniBackend

        return OmniBackend(settings)
    if name is Backend.VERTEX:
        if not settings.project:
            raise ConfigurationError("The vertex backend needs GOOGLE_CLOUD_PROJECT to be set.")
        from veo_mcp_server.backends.vertex import VertexVeoBackend

        return VertexVeoBackend(settings)
    raise ConfigurationError(f"Unknown backend {name!r}.")


def create_configured_backends(settings: Settings) -> dict[Backend, VideoBackend]:
    """All backends that have credentials, default backend first."""
    names = settings.configured_backends()
    if not names:
        raise ConfigurationError(
            "No backend is configured. Set GEMINI_API_KEY for Gemini Omni Flash, "
            "and/or GOOGLE_CLOUD_PROJECT for Veo on Vertex AI."
        )
    return {name: create_backend(name, settings) for name in names}
