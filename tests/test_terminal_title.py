import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from assistant_transcription.terminal_title import set_terminal_title


class TerminalTitleTests(unittest.TestCase):
    def render(self, cwd, home, pwd, *, tty=True):
        output = io.StringIO()
        output.isatty = lambda: tty
        with (
            patch("assistant_transcription.terminal_title.sys.stdout", output),
            patch("assistant_transcription.terminal_title.Path.cwd", return_value=cwd),
            patch("assistant_transcription.terminal_title.Path.home", return_value=home),
            patch.dict("os.environ", {"PWD": str(pwd)}),
        ):
            set_terminal_title()
        return output.getvalue()

    def test_title_preserves_logical_path_without_abbreviating_dev(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            real = home / "Dev" / "speech" / "transcription-server"
            real.mkdir(parents=True)
            logical = home / "Dev" / "transcription-server"
            logical.symlink_to(real, target_is_directory=True)
            self.assertEqual(
                self.render(real, home, logical),
                "\033]0;transcription-server ~/Dev/transcription-server\007",
            )

    def test_stale_pwd_is_ignored(self):
        self.assertEqual(
            self.render(Path("/srv/transcription-server"), Path("/home/example"), "/stale"),
            "\033]0;transcription-server /srv/transcription-server\007",
        )

    def test_redirected_output_contains_no_title(self):
        self.assertEqual(self.render(Path("/srv"), Path("/home/example"), "/srv", tty=False), "")

    def test_path_control_characters_cannot_inject_terminal_commands(self):
        title = self.render(Path("/srv/unsafe\007\033\npath"), Path("/home/example"), "/stale")
        self.assertEqual(title, "\033]0;transcription-server /srv/unsafepath\007")

    def test_closed_terminal_does_not_prevent_startup(self):
        output = unittest.mock.Mock()
        output.isatty.return_value = True
        output.write.side_effect = OSError("closed terminal")
        with patch("assistant_transcription.terminal_title.sys.stdout", output):
            set_terminal_title()
