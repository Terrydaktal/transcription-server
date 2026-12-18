import os
from pathlib import Path
import re
import sys


def set_terminal_title() -> None:
    """Name an interactive console without putting escape sequences in log files."""
    if not sys.stdout.isatty():
        return
    try:
        directory = Path.cwd()
        logical_directory = Path(os.environ.get("PWD", ""))
        if logical_directory.is_absolute() and logical_directory.resolve() == directory:
            directory = logical_directory
        try:
            relative = directory.relative_to(Path.home())
            display_directory = "~" if relative == Path(".") else f"~/{relative}"
        except ValueError:
            display_directory = str(directory)
        title = f"transcription-server {display_directory}"
        # Filesystem paths must not be able to terminate or inject terminal commands.
        title = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", title)
        sys.stdout.write(f"\033]0;{title}\007")
        sys.stdout.flush()
    except OSError:
        pass  # A console title is never required for the service to start.
