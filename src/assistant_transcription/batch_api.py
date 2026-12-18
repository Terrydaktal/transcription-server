"""Managed multi-clip inference. Only the GPU Whisper deployment can run it."""

import asyncio
import base64
import hashlib
import json
import time

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from .priority_lock import run_blocking

GIB = 1024**3
MAX_FRAME = 48 * 1024**2


def decode_packet(body):
    if not body.startswith(b"ASR1\n"):
        return validate_batch(json.loads(body))
    _, header, raw = body.split(b"\n", 2)
    if len(header) > 8192:
        raise ValueError
    meta = json.loads(header)
    if not isinstance(meta, dict) or not isinstance(meta.get("items"), list) or len(meta["items"]) > 16:
        raise ValueError
    offset = 0
    for row in meta["items"]:
        if (
            not isinstance(row, dict)
            or type(row.get("length")) is not int
            or not 0 < row["length"] <= len(raw) - offset
        ):
            raise ValueError
        row["audio"] = bytes(raw[offset : offset + row["length"]])
        offset += row["length"]
    if offset != len(raw):
        raise ValueError
    return validate_batch(meta, binary=True)


def validate_batch(payload, binary=False):
    if not isinstance(payload, dict):
        raise ValueError
    items = payload.get("items")
    size = payload.get("batch_size")
    recycle = payload.get("recycle_after", 32)
    if (
        type(size) is not int
        or type(recycle) is not int
        or not 1 <= recycle <= 32
        or not isinstance(items, list)
        or not 1 <= len(items) <= size <= 16
    ):
        raise ValueError
    seen = set()
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("audio"), bytes if binary else str):
            raise ValueError
        audio = item["audio"] if binary else base64.b64decode(item["audio"], validate=True)
        digest = hashlib.sha256(audio).hexdigest()
        if not audio or item.get("sha256") != digest or digest in seen:
            raise ValueError
        seen.add(digest)
        item["audio"] = audio
    return items, size, recycle


async def run_batch(app, ensure_loaded, body, lock, priority):
    try:
        items, size, recycle = await run_blocking(decode_packet, body)
    except (ValueError, RecursionError):
        raise HTTPException(422, "Invalid batch, digest or clip size") from None
    config = app.state.runtime_config
    if config is None or (config.backend, config.model_name, config.device, config.compute_type) != (
        "faster-whisper",
        "large-v3",
        "cuda",
        "float16",
    ):
        raise HTTPException(409, "Batch requires the managed large-v3 GPU worker")

    from .voice_batch import Pipeline, host_available_bytes, infer, memory_cgroup, process

    group = memory_cgroup()
    if (group / "memory.max").read_text().strip() != str(24 * GIB) or (
        group / "memory.swap.max"
    ).read_text().strip() != "0":
        raise HTTPException(503, "Missing batch memory limits")
    available = host_available_bytes()
    if available < 8 * GIB or (not app.state.transcriber and available < 32 * GIB):
        raise HTTPException(503, "Insufficient host RAM headroom")
    def primary():
        ensure_loaded()
        model = app.state.transcriber._get_primary_model()
        if model.model.device != "cuda":
            raise HTTPException(503, "Whisper GPU unavailable")
        return model

    # An already loaded worker can prepare clips while another job runs.
    # Recheck the primary under the lock as fallback may invalidate it.
    if getattr(app.state.transcriber, "model", None) is None:
        async with lock.hold(priority):
            await run_blocking(primary)

    queued = 0.0

    async def run_group(windows, results):
        nonlocal queued
        start = time.monotonic()
        async with lock.hold(priority):
            queued += time.monotonic() - start
            model = await run_blocking(primary)
            await run_blocking(infer, Pipeline(model), windows, results, len(windows))

    # Retain room for the next decoded group as the worker approaches recycle.
    prior = int((group / "memory.current").read_text())
    width = min(size, 4 if prior >= 14 * GIB else 8 if prior >= 12 * GIB else 16)
    result = await process(items, width, run_group)
    result["queue_wait_s"] = round(queued, 3)
    if "inference_s" in result:
        result["inference_s"] = max(0.0, round(result["inference_s"] - queued, 3))
    ram = int((group / "memory.current").read_text())
    free = host_available_bytes()
    result.update(
        model=config.model_name,
        backend=config.backend,
        device="GPU",
        ram_growth_bytes=ram - prior,
        effective_batch_size=width,
        ram_bytes=ram,
        ram_peak_bytes=int((group / "memory.peak").read_text()),
        host_available_bytes=free,
    )
    app.state.batch_count = getattr(app.state, "batch_count", 0) + 1
    turnover = app.state.batch_count >= recycle or ram >= 16 * GIB or free < 8 * GIB
    return JSONResponse(result, headers={"X-Aimgr-Recycle": "1"} if turnover else {})


def register_batch(app, ensure_loaded, gpu_lock, priority):
    # Bound managed preparation to one request even when its GPU lock
    # is released between groups. Raw and segment jobs use separate slots.
    batch_slot = asyncio.Lock()

    @app.post("/transcribe_batch")
    async def transcribe_batch(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_FRAME:
                raise HTTPException(413, "Audio batch too large")
            body.extend(chunk)
        async with batch_slot:
            try:
                return await run_batch(app, ensure_loaded, body, gpu_lock(), priority)
            except (RuntimeError, MemoryError) as exc:
                oom = isinstance(exc, MemoryError) or any(
                    word in str(exc).lower() for word in ("out of memory", "memory allocation")
                )
                return JSONResponse(
                    {"error": "out_of_memory" if oom else "batch_failed"},
                    status_code=507 if oom else 500,
                    headers={"X-Aimgr-Recycle": "1"},
                )
