from __future__ import annotations

import json
from pathlib import Path

from neuroonc_casegraph.utils import dump_json


def test_dump_json_creates_parent_directories(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "payload.json"
    dump_json({"ok": True}, output_path)

    assert output_path.exists()
    assert json.loads(output_path.read_text(encoding="utf-8")) == {"ok": True}
