import asyncio
import base64
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from assistant_transcription.batch_api import GIB, register_batch
from assistant_transcription.priority_lock import AsyncPriorityLock


class ManagedBatch(unittest.TestCase):
    def setUp(self):
        self.app = app = FastAPI()
        app.state.runtime_config = SimpleNamespace(
            backend="faster-whisper", model_name="large-v3", device="cuda", compute_type="float16"
        )
        self.model = SimpleNamespace(model=SimpleNamespace(device="cuda"))
        app.state.transcriber = SimpleNamespace(_get_primary_model=lambda: self.model)
        self.lock = AsyncPriorityLock()
        register_batch(app, Mock(), lambda: self.lock, 1)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for key, value in [("max", 24 * GIB), ("swap.max", 0), ("current", GIB), ("peak", 2 * GIB)]:
            (folder / ("memory." + key)).write_text(str(value))
        self.engine = Mock()
        self.engine.process = AsyncMock()
        self.engine.memory_cgroup.return_value = folder
        self.engine.host_available_bytes.return_value = 40 * GIB
        self.enterContext(patch.dict(sys.modules, {"assistant_transcription.voice_batch": self.engine}))
        self.client = self.enterContext(TestClient(app))
        self.item = {
            "sha256": hashlib.sha256(b"test").hexdigest(),
            "audio": base64.b64encode(b"test").decode(),
        }

    def send(self, **opts):
        return self.client.post("/transcribe_batch", json={"items": [self.item], "batch_size": 4, **opts})

    def test_existing_model_and_recycle(self):
        async def process(items, width, run_group):
            self.assertFalse(self.lock.locked)
            self.assertEqual((items, width), ([dict(self.item, audio=b"test")], 4))
            await run_group([1], {})
            return {"results": {}, "gpu_widths": []}

        self.engine.infer.side_effect = lambda *args: self.assertTrue(self.lock.locked)
        self.engine.process.side_effect = process
        response = self.send(recycle_after=1)
        self.engine.Pipeline.assert_called_once_with(self.model)
        self.assertEqual(response.json()["device"], "GPU")
        self.assertEqual(response.headers["X-Aimgr-Recycle"], "1")
        self.assertFalse(self.lock.locked)

    def test_dictation_can_run_between_groups(self):
        order = []

        async def process(items, width, run_group):
            async def live():
                async with self.lock.hold(0):
                    order.append("live")

            # Queue a live request during group one.
            loop = asyncio.get_running_loop()
            started = asyncio.Event()
            tasks = []

            def enqueue():
                tasks.append(asyncio.create_task(live()))
                started.set()

            def infer(pipeline, windows, results, size):
                order.append(windows[0])
                if windows[0] == "first":
                    loop.call_soon_threadsafe(enqueue)

            self.engine.infer.side_effect = infer
            await run_group(["first"], {})
            await asyncio.wait_for(started.wait(), 2)
            await run_group(["second"], {})
            await tasks[0]
            return {"results": {}, "gpu_widths": [1, 1]}

        self.engine.process.side_effect = process
        self.assertEqual(self.send().status_code, 200)
        self.assertEqual(order, ["first", "live", "second"])

    def test_binary_batch(self):
        import json
        from assistant_transcription.batch_api import decode_packet

        item = {"sha256": self.item["sha256"], "length": 4}
        packet = b"ASR1\n" + json.dumps({"batch_size": 2, "items": [item]}).encode() + b"\ntest"
        self.assertEqual(decode_packet(packet)[0][0]["audio"], b"test")
        for bad in (packet[:-1], packet + b"x", packet[:-1] + b"x", b"ASR1\nnull\nx"):
            with self.assertRaises(ValueError):
                decode_packet(bad)

    def test_unverified_inputs_do_not_reach_model(self):
        for changes in (
            dict(items=[self.item] * 2),
            dict(items=[dict(self.item, sha256="wrong")]),
            dict(batch_size=True),
            dict(batch_size=17),
            dict(recycle_after=0),
        ):
            self.assertEqual(self.send(**changes).status_code, 422)
        self.model.model.device = "cpu"
        self.assertEqual(self.send().status_code, 503)
        self.engine.process.assert_not_called()

    def test_memory_failure_is_distinct_from_a_bad_recording(self):
        self.engine.process.side_effect = RuntimeError("out of memory")
        response = self.send()
        self.assertEqual(response.status_code, 507)
        self.assertEqual(response.headers["X-Aimgr-Recycle"], "1")


def test_audio_pipeline_orders_windows_and_preserves_failures():
    from assistant_transcription import voice_batch as batch

    visits = []

    def prepare(item):
        if item == 2:
            return item, [], "bad clip", 0
        return item, [(n, bytes(width)) for n, width in enumerate((2, 7, 3) if item == 1 else (6,))], None, 0

    async def infer(windows, results):
        visits.append([len(wave) for _, _, wave in windows])
        for key, offset, wave in windows:
            results[key].update(language=str(offset), segments=[offset])

    with patch.object(batch, "prepare", prepare):
        response = asyncio.run(batch.process([1, 2, 3], 2, infer))
    assert visits == [[7, 6], [3, 2]]
    assert response["gpu_widths"] == [2, 2]
    assert response["results"][1] == {"language": "0", "segments": [0, 1, 2]}
    assert response["results"][2]["error"] == "bad clip"
    assert response["results"][3]["segments"] == [0]
