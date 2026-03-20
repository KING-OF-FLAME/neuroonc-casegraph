"""Simple run entrypoint for local development."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _bootstrap() -> None:
    repo_root = Path(__file__).resolve().parent
    src_dir = repo_root / "src"
    venv_python = repo_root / ".venv" / "Scripts" / "python.exe"

    if src_dir.exists():
        src_path = str(src_dir)
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

    if venv_python.exists():
        current_executable = Path(sys.executable).resolve()
        target_executable = venv_python.resolve()
        if current_executable != target_executable:
            os.execv(str(target_executable), [str(target_executable), str(repo_root / "main.py"), *sys.argv[1:]])


_bootstrap()

from neuroonc_casegraph.gradio_app import launch_app


if __name__ == "__main__":
    launch_app(server_name="127.0.0.1", server_port=7860, share=False)
