"""Synthetic audio equivalence and scheduling checks. No model or GPU is needed."""

import io
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from faster_whisper.audio import decode_audio

from assistant_transcription.preprocessing import analyze_audio, decode_whisper, prepare_audio_for_transcription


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
