"""Optional AI backend (off by default): ask Claude to read a chart image.

Used only with `run_step3 --vlm claude`, for raster figures or as a comparison baseline (the
PlotPick / PlotExtract approach). Its numbers are model estimates, not measurements: they are stored
under result["vlm"] next to the pipeline's own series and never replace them.

Backends, tried in order:
  1. Anthropic API (official `anthropic` SDK) - needs credentials: ANTHROPIC_API_KEY or an
     `ant auth login` profile. API usage is billed separately from a Claude Pro subscription.
  2. Claude Code CLI in headless mode (`claude -p`) - uses the logged-in Claude Code account
     (a Pro subscription works, within its usage limits).
If neither is available the result says so; nothing fails.

Model: VLM_MODEL env var or --vlm-model, default claude-opus-5-5 (choose a cheaper model such as
claude-haiku-4-5 yourself if cost matters more than accuracy).
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile

DEFAULT_MODEL = "claude-opus-5-5"
# models that accept the server-side refusal fallback in its "default" form
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5"}

PROMPT = (
    "This image is a figure from a scientific paper. Read it as data. For every plot panel give the "
    "x and y axis: label, unit, scale (linear or log), and the lowest and highest printed tick values. "
    "Then list every data series (use the legend name when there is a legend, otherwise describe it "
    "by colour/style) with its points as [x, y] pairs in data units, following the curve closely "
    "(about 20-60 points per curve, all markers for scatter data). Only report what is visible; use "
    "null for anything not printed."
)

AXIS = {
    "type": "object",
    "properties": {
        "label": {"type": ["string", "null"]},
        "unit": {"type": ["string", "null"]},
        "scale": {"type": "string", "enum": ["linear", "log"]},
        "min_tick": {"type": ["number", "null"]},
        "max_tick": {"type": ["number", "null"]},
    },
    "required": ["label", "unit", "scale", "min_tick", "max_tick"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "panels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": ["string", "null"]},
                    "x": AXIS,
                    "y": AXIS,
                    "series": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                            },
                            "required": ["name", "points"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["title", "x", "y", "series"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["panels"],
    "additionalProperties": False,
}


def _png_b64(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def _via_api(img, model, client=None):
    import anthropic
    client = client or anthropic.Anthropic()
    kwargs = dict(
        model=model,
        max_tokens=16000,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _png_b64(img)}},
            {"type": "text", "text": PROMPT},
        ]}],
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
    )
    if model in FALLBACK_MODELS:
        # if a safety classifier declines, re-run on Anthropic's recommended model instead of failing
        response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        response = client.messages.create(**kwargs)
    if response.stop_reason == "refusal":
        return {"status": "refused", "backend": "api", "model": model}
    if response.stop_reason == "max_tokens":
        return {"status": "truncated", "backend": "api", "model": model}
    text = next((b.text for b in response.content if b.type == "text"), "")
    return {"status": "ok", "backend": "api", "model": response.model, "data": json.loads(text),
            "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}}


def _via_cli(img, model):
    exe = shutil.which("claude")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "figure.png")
        img.convert("RGB").save(path)
        prompt = (f"Read the image file {path}. {PROMPT} Reply with ONLY a JSON object matching this JSON "
                  f"schema, no other text: {json.dumps(SCHEMA)}")
        proc = subprocess.run([exe, "-p", prompt, "--output-format", "json", "--model", model,
                               "--allowedTools", "Read"], capture_output=True, text=True, timeout=600, cwd=d)
    if proc.returncode != 0:
        return {"status": "error", "backend": "cli", "error": proc.stderr[-500:]}
    result = json.loads(proc.stdout).get("result", "")
    m = re.search(r"\{.*\}", result, re.S)
    if not m:
        return {"status": "error", "backend": "cli", "error": "no JSON in the reply"}
    return {"status": "ok", "backend": "cli", "model": model, "data": json.loads(m.group(0))}


def available():
    """Which backend would be used, or None."""
    try:
        import anthropic  # noqa: F401
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE") \
                or os.path.isdir(os.path.join(os.path.expanduser("~"), ".config", "anthropic")):
            return "api"
    except ImportError:
        pass
    if shutil.which("claude"):
        return "cli"
    return None


def extract_with_vlm(img, backend="claude", model=None, client=None):
    model = model or os.environ.get("VLM_MODEL", DEFAULT_MODEL)
    which = "api" if client is not None else available()
    if which is None:
        return {"status": "unavailable",
                "reason": "no Anthropic credentials (ANTHROPIC_API_KEY or `ant auth login`, plus `pip install anthropic`) "
                          "and no `claude` CLI on PATH - see TODO.md, optional AI tier"}
    try:
        return _via_api(img, model, client) if which == "api" else _via_cli(img, model)
    except Exception as e:                      # an optional baseline must never break the pipeline
        return {"status": "error", "backend": which, "error": f"{type(e).__name__}: {e}"}
