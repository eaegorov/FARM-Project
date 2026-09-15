"""The viewer is frozen by an explicit user decision; see AGENTS.md."""
import hashlib
import json
from pathlib import Path

def test_approved_viewer_files_unchanged():
    root = Path(__file__).resolve().parents[1]
    baseline = json.loads((root / "docs/VIEWER_BASELINE.json").read_text())
    changed = [path for path, digest in baseline["files"].items()
               if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest]
    assert not changed, ("Viewer changes require explicit user authorization: " + ", ".join(changed))
