"""Build a standalone EvalGrid CLI executable using PyInstaller."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

from evalgrid import __version__


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    entry = root / "src" / "evalgrid" / "cli.py"
    sys_name = platform.system().lower()
    out_name = f"evalgrid-{__version__}-{sys_name}"

    # Create tiny runner wrapper so package imports work cleanly in frozen binary
    runner = root / "build" / "_evalgrid_entry.py"
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("from evalgrid.cli import app\n\nif __name__ == '__main__':\n    app()\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--name",
        out_name,
        "--paths",
        str(root / "src"),
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        str(runner),
    ]
    _ = entry
    subprocess.run(cmd, cwd=root, check=True)
    print(f"Built standalone binary: dist/{out_name}")


if __name__ == "__main__":
    main()
