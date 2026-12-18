import hashlib
import io
from pathlib import Path
import runpy
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from assistant_transcription.revision import source_revision

ROOT = Path(__file__).resolve().parents[1]
deploy = runpy.run_path(str(ROOT / "deploy-ai"))


class SharedSourceTests(unittest.TestCase):
    def test_round_trip_matches_checkout_and_excludes_host_data(self):
        revision, archive = deploy["source_archive"](ROOT)
        self.assertEqual(revision, source_revision(ROOT))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                self.assertTrue(all(n.startswith("src/assistant_transcription/")
                                    or n in deploy["ARCHIVE_PATHS"] for n in tar.getnames()))
                self.assertFalse(any("__pycache__" in n for n in tar.getnames()))
                tar.extractall(target, filter="data")
            self.assertEqual(source_revision(target), revision)
            (target / "local.env").write_text("private")
            self.assertEqual(deploy["source_archive"](target), (revision, archive))
            (target / "src/assistant_transcription/batch_api.py").write_text("# revised")
            self.assertNotEqual(source_revision(target), revision)

    def test_managed_update_preserves_unit_and_does_not_wake_gpu(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = b"existing launcher"
            launcher = root / "run"
            launcher.write_bytes(old)
            new = root / "releases" / ("a" * 64)
            new.mkdir(parents=True)
            activate = deploy["activate"]
            with patch.dict(activate.__globals__, {
                "LEGACY_RUN_SHA256": hashlib.sha256(old).hexdigest(),
                "manager_unit": Mock(return_value=True),
                "install_unit": Mock(side_effect=AssertionError),
                "systemctl": Mock(side_effect=AssertionError),
                "is_active": Mock(side_effect=[True, False, False]),
                "port_in_use": Mock(return_value=False),
            }):
                with self.assertRaisesRegex(RuntimeError, "running"):
                    activate(root, new, False, 1)
                self.assertFalse((root / "current").exists())
                self.assertEqual(launcher.read_bytes(), old)
                activate(root, new, False, 1)
                activate(root, new, False, 1)
                self.assertEqual((root / "current").resolve(), new)
                self.assertEqual((root / "run.before-aimgr-releases").read_bytes(), old)
                self.assertEqual(launcher.read_bytes(), deploy["MANAGED_RUN"])
                launcher.write_text("custom")
                with self.assertRaisesRegex(RuntimeError, "Unrecognised"):
                    activate(root, new, False, 1)
