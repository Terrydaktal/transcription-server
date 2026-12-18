"""Synthetic audio equivalence and scheduling checks. No model or GPU is needed."""

import asyncio
import io
import subprocess
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from faster_whisper.audio import decode_audio
from starlette.requests import Request

from assistant_transcription import server
from assistant_transcription.preprocessing import analyze_audio, decode_whisper, prepare_audio_for_transcription
from assistant_transcription.priority_lock import AsyncPriorityLock


def pcm(rate=16_000, seconds=2, *, offset=0):
    signal = offset + 7000 * np.sin(2 * np.pi * 370 * np.arange(rate * seconds) / rate)
    signal[:rate // 2] = 0
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "NONE"))
        out.writeframes(signal.astype("<i2").tobytes())
    return buf.getvalue()


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "input.audio"
        self.path.write_bytes(pcm())

    def test_pcm_never_requires_av_or_forced_collection(self):
        expected = decode_audio(str(self.path))
        old = analyze_audio(self.path)
        with patch("av.open", side_effect=AssertionError), patch("gc.collect", side_effect=AssertionError):
            samples, analysis = decode_whisper(self.path, analyze=True)
            binary, _ = decode_whisper(self.path.read_bytes())
        np.testing.assert_array_equal(samples, expected)
        np.testing.assert_array_equal(binary, expected)
        self.assertEqual(analysis, old)
        with self.assertRaises(ValueError):
            decode_whisper(self.path, max_samples=31_999)

    def test_compressed_and_resampled_inputs_match_whisper(self):
        import av

        for fmt in ("flac", "ogg", "mp3"):
            with self.subTest(fmt=fmt):
                data = subprocess.check_output(
                    ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "44100", "-ac", "2", "-f", fmt, "pipe:1"],
                    input=pcm(seconds=13),
                )
                self.path.write_bytes(data)
                expected = decode_audio(str(self.path))
                old = analyze_audio(self.path)
                with patch("av.open", wraps=av.open) as opened:
                    samples, analysis = decode_whisper(self.path, analyze=True)
                    self.assertEqual(opened.call_count, 1)
                np.testing.assert_array_equal(samples, expected)
                np.testing.assert_allclose(list(vars(analysis).values()), list(vars(old).values()), atol=1e-12)
                with self.assertRaises(ValueError):
                    decode_whisper(data, max_samples=100)

    def test_filtered_and_failed_open_use_the_right_waveform(self):
        self.path.write_bytes(pcm(offset=4200))
        with prepare_audio_for_transcription(self.path, whisper=True) as result:
            self.assertTrue(result.filter_applied)
            np.testing.assert_array_equal(result.samples, decode_audio(result.transcription_path))
            self.assertNotIn("samples", result.as_dict())
        with patch("subprocess.run", side_effect=OSError):
            with prepare_audio_for_transcription(self.path, whisper=True) as result:
                self.assertFalse(result.filter_applied)
                np.testing.assert_array_equal(result.samples, decode_audio(str(self.path)))


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_segment_retains_lock_and_file_until_worker_stops(self):
        lock = AsyncPriorityLock()
        started = asyncio.Event()
        finish = threading.Event()
        loop = asyncio.get_running_loop()
        paths = []

        def inference(engine, path, options):
            paths.append(Path(path))
            loop.call_soon_threadsafe(started.set)
            finish.wait(5)

        async def receive():
            return {"type": "http.request", "body": pcm(), "more_body": False}

        request = Request({"type": "http", "headers": [], "query_string": b""}, receive=receive)
        with (
            patch.object(server.app.state, "transcriber", Mock()),
            patch.object(server, "get_gpu_lock", return_value=lock),
            patch.object(server, "transcribe_with_segments", side_effect=inference),
        ):
            task = asyncio.create_task(server.transcribe_segments(request))
            try:
                await asyncio.wait_for(started.wait(), 3)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    self.assertTrue(lock.locked)
                    self.assertTrue(paths[0].exists())
            finally:
                finish.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(lock.locked)
            self.assertFalse(paths[0].exists())
