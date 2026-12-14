import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from farm_runtime.worker_pool import _exchange
from farm_runtime.quality.scene_profile import main


def test_worker_local_socket_and_join():
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        address = Path(tmp) / "main"
        process = subprocess.Popen([sys.executable, "-m", "farm_runtime.worker_pool",
                                    "serve", str(address)])
        try:
            for _ in range(200):
                if address.exists():
                    break
                time.sleep(.025)
            for status, command in [(0, "scene-profile"), (1, "invalid-command")]:
                result = _exchange(address, dict(argv=["-m", "farm_runtime.cli",
                                                        "quality", command, "--help"]))
                assert bool(result["returncode"]) == bool(status)
                assert result["peak_rss_bytes"] > 0
            assert _exchange(address, {"stop": True}) == {}
            assert process.wait(timeout=10) == 0
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def test_idle_worker_exits_when_orchestrator_disappears():
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, socket.socket(socket.AF_UNIX) as owner:
        address = Path(tmp) / "geometry"
        control = str(Path(tmp) / "owner")
        owner.bind(control)
        owner.listen(1)
        process = subprocess.Popen([sys.executable, "-m", "farm_runtime.worker_pool",
                                    "serve", str(address), control])
        try:
            for _ in range(200):
                if address.exists():
                    break
                time.sleep(.025)
            assert address.exists()
            owner.close()
            assert process.wait(timeout=10) == 0
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def test_preset_compiles_without_external_launchers(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text("{}")
    path = tmp_path / "plan.json"
    main(["plan", "--scene-id", "demo", "--rgbd", "/rgbd", "--ply", "/source.ply",
          "--vlm-model", "/qwen", "--project-root", str(Path.cwd()),
          "--output-root", str(tmp_path), "--output", str(path),
          "--world-up", "0", "1", "0", "--preset", "farm-v2",
          "--initial-views", "32", "--confirmation-settings", str(settings)])
    doc = json.loads(path.read_text())
    profile = doc["quality_profile"]
    assert profile["budgets"]["initial"] == 32
    assert profile["detector"]["visual_features_used"]
    stages = {s["id"]: s for s in doc["pipeline"]["stages"]}
    assert {s["env"]["FARM_WORKER_ROLE"] for s in stages.values()} == {"detector", "geometry", "main"}
    assert all("farm_runtime.worker_pool" in s["command"] for s in stages.values())
    assert all(s["env"]["FARM_VLM_BACKEND"] == "vllm" for s in stages.values())
    assert "--separate-empty" in stages["final_geometry"]["command"]
    assert "--reuse-unchanged" in stages["label_native"]["command"]
    assert "--incremental" in stages["confirmation_lift"]["command"]
    assert "--compact-panels" in stages["appearance"]["command"]
