<div align="center">


# Veo MCP Server

**MCP server for Google video generation: Gemini Omni Flash and Veo 3.1 on Vertex AI**

<video src="assets/video_0.mp4" width="100%" autoplay loop muted playsinline></video>

</div>

This server exposes Google video generation as MCP tools: text-to-video, image-to-video,
first/last-frame interpolation, reference-image generation, video extension and video editing.

Veo on the Gemini API has been shut down, so this server no longer uses it. It now
talks to two backends, and both can be active at the same time:

- **`omni`**: Gemini Omni Flash (`gemini-omni-1.2-flash`) through the Gemini API, with a Gemini API key.
- **`vertex`**: Veo 3.1 GA on Vertex AI (`veo-3.1-generate-001`, `veo-3.1-fast-generate-001`,
  `veo-3.1-lite-generate-001`), with a Google Cloud project.

Generated videos are saved as local MP4 files.

## Installation

```bash
git clone <repository-url>
cd veo-mcp-server
uv sync
```

`uv sync` installs the package and the dev dependency group (pytest), so `uv run pytest` works straight away.

## Configuration

Configure at least one backend. If both are configured, `VEO_BACKEND` picks the default; otherwise `omni` comes first.

| Variable | Backend | Description | Default |
|----------|---------|-------------|---------|
| `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) | omni | Gemini API key; enables the `omni` backend | none |
| `GOOGLE_CLOUD_PROJECT` | vertex | Google Cloud project id; enables the `vertex` backend | none |
| `GOOGLE_CLOUD_LOCATION` | vertex | Vertex AI region | `us-central1` |
| `VEO_OUTPUT_GCS_URI` | vertex | Optional `gs://` prefix where Vertex writes its outputs | none |
| `VEO_BACKEND` | both | Default backend when both are configured: `omni` or `vertex` | first configured |
| `VEO_OUTPUT_DIR` | both | Directory for generated videos | `./generated_videos` |
| `VEO_TIMEOUT_SECONDS` | both | Give up on a generation after this many seconds | `600` |
| `VEO_POLL_INTERVAL_SECONDS` | both | How often to check a running generation | `10` |

**Vertex AI notes**: authentication uses Application Default Credentials, so run
`gcloud auth application-default login` (or use a service account) and enable the Vertex AI API
in the project. Veo is only available in `us-central1`.

### Claude Desktop

Add the server to your Claude Desktop configuration file:

- **macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows**: `%APPDATA%\Claude\claude_desktop_config.json`

Gemini Omni Flash:

```json
{
  "mcpServers": {
    "veo": {
      "command": "uv",
      "args": ["--directory", "/path/to/veo-mcp-server", "run", "veo-mcp-server"],
      "env": {
        "GEMINI_API_KEY": "your-api-key",
        "VEO_OUTPUT_DIR": "/path/to/output/directory"
      }
    }
  }
}
```

Veo 3.1 on Vertex AI (after `gcloud auth application-default login`):

```json
{
  "mcpServers": {
    "veo": {
      "command": "uv",
      "args": ["--directory", "/path/to/veo-mcp-server", "run", "veo-mcp-server"],
      "env": {
        "GOOGLE_CLOUD_PROJECT": "your-project-id",
        "GOOGLE_CLOUD_LOCATION": "us-central1",
        "VEO_OUTPUT_DIR": "/path/to/output/directory"
      }
    }
  }
}
```

Set both `GEMINI_API_KEY` and `GOOGLE_CLOUD_PROJECT` (plus `VEO_BACKEND` if you want `vertex` to be the default) to use both backends.

## Tools

Every generating tool accepts an optional `model` and an optional `backend`. If `model` is given,
the backend that owns it is used; otherwise `backend` (or the default backend) with its default
model. A `model` that does not belong to the given `backend` is an error.

Each generating tool returns one entry per video with `path`, `model`, `backend`,
`duration_seconds` and `source_id`. Pass `source_id` to `extend_video_clip` or `edit_video`
**on the same backend** to keep working on that video. Progress (elapsed seconds and a status
message) is reported while a generation runs. Failures come back as MCP tool errors with a
readable message.

| Tool | Purpose | Parameters |
|------|---------|------------|
| `generate_video` | Text-to-video | `prompt` (required), `model`, `backend`, `aspect_ratio` (`16:9`, `9:16`), `duration_seconds`, `resolution` (`360p`, `720p`, `1080p`, `4k`), `negative_prompt`, `number_of_videos`, `seed`, `person_generation` (`allow_all`, `allow_adult`, `dont_allow`), `generate_audio`, `enhance_prompt` |
| `animate_image` | Image-to-video, optionally interpolating to a last frame | `prompt`, `image_path` (required), `last_frame_path`, plus the `generate_video` options |
| `generate_video_with_style` | Generation guided by reference images | `prompt`, `reference_image_paths` (required), `reference_types` (`asset` or `style` per image; defaults to `asset`), plus the `generate_video` options |
| `extend_video_clip` | Continue an existing video | `prompt`, exactly one of `source_id` / `video_path`, `model`, `backend`, `duration_seconds`, `resolution` |
| `edit_video` | Change an existing video by instruction (Omni only) | `prompt`, exactly one of `source_id` / `video_path`, `model`, `backend`, `resolution` |
| `list_models` | Configured models and their capabilities, the default model, and backends that are not configured (with the variable that enables them) | none |

Not every option works on every model; unsupported options are rejected with a message that
names what the model does support. Two options are accepted by the tools but not supported by
any current model: `enhance_prompt` (Veo 2 only) and the `style` reference type.

## Backend comparison

`list_models` is the authoritative source at runtime; this table is a summary.

| | Omni (`gemini-omni-1.2-flash`) | Vertex Veo 3.1 |
|---|---|---|
| Durations | 3–15 s | 4, 6 or 8 s |
| Resolutions | 360p, 720p, 1080p, 4k (1080p and 4k are upscaled) | 720p, 1080p (+4k on the standard model) |
| Videos per request | 1 | up to 4 |
| Negative prompt | no (describe what to avoid in the prompt) | yes |
| Seed | no | yes |
| Reference images | up to 6 | up to 3 asset images (8 s only, not on lite) |
| First/last frame | yes (3–10 s) | yes |
| Extension | yes, 3–10 s per call, up to 30 s total | yes, adds 7 s per call |
| Editing | yes, conversational | no |
| Audio | always included | on by default, can be turned off (`generate_audio`) |
| Person generation control | no | yes |

## Development

```bash
uv sync
uv run pytest
```

### Project structure

```
veo-mcp-server/
├── src/
│   └── veo_mcp_server/
│       ├── server.py          # MCP tools, backend/model resolution, entry point
│       ├── models.py          # Enums, ModelSpec, requests/results, errors, validation
│       └── backends/
│           ├── __init__.py    # Backend registry (create_configured_backends)
│           ├── base.py        # Settings, VideoBackend protocol, helpers
│           ├── omni.py        # Gemini Omni Flash (Gemini API)
│           └── vertex.py      # Veo 3.1 on Vertex AI
├── tests/
├── assets/
└── pyproject.toml
```

## License

MIT

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.
