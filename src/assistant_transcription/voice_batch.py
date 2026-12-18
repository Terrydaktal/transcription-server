"""Batched inference across independent clips using the existing Whisper model."""

import asyncio
import time
from pathlib import Path

import numpy as np
from faster_whisper import BatchedInferencePipeline
from faster_whisper.vad import VadOptions, get_speech_timestamps

from .preprocessing import decode_whisper
from .priority_lock import run_blocking

RATE = 16000
SLOT_SECONDS = 30
MAX_WINDOW = 28 * RATE
VAD = VadOptions(threshold=0.30, min_silence_duration_ms=1000, speech_pad_ms=400, max_speech_duration_s=28)


def host_available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot measure available host memory.")


def memory_cgroup():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            return Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    raise RuntimeError("The worker needs a cgroup v2 memory limit.")


class Pipeline(BatchedInferencePipeline):
    def generate_segment_batched(self, features, tokenizer, options):
        encoded, outputs = super().generate_segment_batched(features, tokenizer, options)
        self.languages = [detected[0][0][2:-2] for detected in self.model.model.detect_language(encoded)]
        return encoded, outputs


def speech_windows(audio):
    start = end = None
    for interval in get_speech_timestamps(audio, VAD, sampling_rate=RATE):
        lo, hi = interval["start"], min(interval["end"], len(audio))
        if hi <= lo:
            continue
        if start is not None and hi - start > MAX_WINDOW:
            yield start, audio[start:end].copy()
            start = None
        if start is None:
            start = lo
        while hi - start > MAX_WINDOW:
            yield start, audio[start : start + MAX_WINDOW].copy()
            start += MAX_WINDOW
        end = max(end or 0, hi)
    if start is not None and start < end:
        yield start, audio[start:end].copy()


def infer(pipeline, windows, results, batch_size):
    # Each slot has an exact seek key. Its explicit clip ends before the next note.
    slot = SLOT_SECONDS * RATE
    packed = np.zeros((len(windows) - 1) * slot + len(windows[-1][2]), dtype=np.float32)
    clips = []
    for i, (_, _, waveform) in enumerate(windows):
        packed[i * slot : i * slot + len(waveform)] = waveform
        clips.append({"start": i * SLOT_SECONDS, "end": i * SLOT_SECONDS + len(waveform) / RATE})
    pipeline.languages = []
    segments, _ = pipeline.transcribe(
        packed,
        clip_timestamps=clips,
        batch_size=batch_size,
        task="transcribe",
        vad_filter=False,
        language="en",
        multilingual=True,
        beam_size=4,
        without_timestamps=False,
        temperature=0,
    )
    segments = list(segments)
    if len(pipeline.languages) != len(windows):
        raise RuntimeError("Unexpected number of Whisper language results.")
    for i, (key, _, _) in enumerate(windows):
        if results[key]["language"] is None:
            results[key]["language"] = pipeline.languages[i]
    seek_step = SLOT_SECONDS * pipeline.model.frames_per_second
    for segment in segments:
        i, remainder = divmod(segment.seek, seek_step)
        if remainder or not 0 <= i < len(windows):
            raise RuntimeError("Whisper returned a segment outside its clip slot.")
        if segment.no_speech_prob > 0.6 and segment.avg_logprob < -1.0:
            continue
        key, start, waveform = windows[i]
        offset = start / RATE
        local_start = max(0.0, segment.start - i * SLOT_SECONDS)
        local_end = min(len(waveform) / RATE, segment.end - i * SLOT_SECONDS)
        if local_start < local_end and segment.text.strip():
            results[key]["segments"].append(
                {
                    "start": round(offset + local_start, 3),
                    "end": round(offset + local_end, 3),
                    "text": segment.text,
                    "avg_logprob": segment.avg_logprob,
                    "no_speech_prob": segment.no_speech_prob,
                    "compression_ratio": segment.compression_ratio,
                }
            )


def prepare(item):
    then = time.monotonic()
    key = item["sha256"]
    raw = item["audio"]
    try:
        audio, _ = decode_whisper(raw, max_samples=1801 * RATE)
    except (ValueError, OSError, EOFError) as exc:
        return key, [], f"Audio decode failed: {type(exc).__name__}", 0
    if not audio.size:
        return key, [], "Decoded audio is empty.", 0
    return key, list(speech_windows(audio)), None, time.monotonic() - then


async def process(items, batch_size, run_group):
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque

    results, windows, batch_widths = {}, [], []
    seconds = time.monotonic()
    cpu = compute = 0.0

    async def submit():
        nonlocal compute
        # Group similar speech durations for decoding. Whisper still reserves
        # fixed encoder slots. Reassemble chronologically, including language.
        start = time.monotonic()
        slots = {i: {"segments": [], "language": None} for i in range(len(windows))}
        ordered = sorted(range(len(windows)), key=lambda i: -len(windows[i][2]))
        for pos in range(0, len(ordered), batch_size):
            group = [(i, windows[i][1], windows[i][2]) for i in ordered[pos : pos + batch_size]]
            await run_group(group, slots)
            batch_widths.append(len(group))
        for index, (key, _, _) in enumerate(windows):
            if results[key]["language"] is None:
                results[key]["language"] = slots[index]["language"]
            results[key]["segments"].extend(slots[index]["segments"])
        windows.clear()
        compute += time.monotonic() - start

    # One model consumer. Bound CPU lookahead even for long compressed files.
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio")
    try:
        remaining = iter(items)
        pending = deque()

        def fill():
            while len(pending) < 2:
                item = next(remaining, None)
                if item is None:
                    break
                pending.append(pool.submit(prepare, item))

        fill()
        while pending:
            key, clips, error, elapsed = await asyncio.wrap_future(pending.popleft())
            fill()
            cpu += elapsed
            results[key] = {"segments": [], "language": None}
            if error:
                results[key]["error"] = error
                continue
            for offset, waveform in clips:
                windows.append((key, offset, waveform))
                if len(windows) >= 2 * batch_size:
                    await submit()
    finally:
        await run_blocking(pool.shutdown, wait=True, cancel_futures=True)
    if windows:
        await submit()
    return {
        "results": results,
        "gpu_widths": batch_widths,
        "elapsed_s": round(time.monotonic() - seconds, 3),
        "prepare_worker_s": round(cpu, 3),
        "inference_s": round(compute, 3),
    }
