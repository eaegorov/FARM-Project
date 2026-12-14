"""Run-local quality workers. The orchestrator owns every process and joins it."""
from __future__ import annotations

import contextlib
import gc
import json
import os
from pathlib import Path
import resource
import select
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

ROLES = ("main", "detector", "geometry")
LIMIT = 1024 * 1024


def _exchange(address, request):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect(str(address))
        conn.sendall(json.dumps(request).encode() + b"\n")
        with conn.makefile("rb") as stream:
            return json.loads(stream.readline(LIMIT))


def _execute(argv):
    from farm_runtime.cli import main
    if not isinstance(argv, list) or argv[:3] != ["-m", "farm_runtime.cli", "quality"]:
        raise ValueError("quality CLI commands only")
    torch = sys.modules.get("torch")
    if torch and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()
    try:
        try:
            return int(main(argv[2:]) or 0)
        except SystemExit as exc:
            return int(exc.code or 0)
    except Exception:
        traceback.print_exc()
        return 1


def _preload():
    """Overlap imports and first source hashes with vocabulary decoding."""
    request = json.loads(os.environ.get("FARM_PRELOAD", "{}"))
    if not request:
        return
    from farm_runtime.quality_baseline import describe_file
    for path in request["inputs"]:
        describe_file(Path(path))
    if request["role"] == "detector":
        from farm_runtime.quality.yoloe_modern import detector_template
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor  # noqa: F401
        detector_template(Path(request["inputs"][0]))
    elif request["role"] == "geometry":
        from farm_runtime.quality import native_evidence  # noqa: F401
        import torch  # noqa: F401
        if request.get("renderer_sh_degree") is not None:
            # Stage SH coefficients in host memory while the main worker decodes.
            # Do not compete for VRAM with the detector.
            from scripts.prepare_colmap_3dgs_rgbd import load_gaussians
            load_gaussians(Path(request["inputs"][0]), "cpu", request["renderer_sh_degree"])


def serve(address, owner_path=None):
    # The host creates a private directory per pool, mounted only into its workers.
    with socket.socket(socket.AF_UNIX) as listener, contextlib.ExitStack() as stack:
        owner = None
        if owner_path is not None:
            owner = stack.enter_context(socket.socket(socket.AF_UNIX))
            owner.connect(str(owner_path))
        listener.bind(str(address))
        listener.listen(1)
        _preload()
        while True:
            # The orchestrator can disappear without ever sending a stop request.
            # EOF also wakes workers waiting between stages in separate containers.
            if owner is not None and owner in select.select([owner, listener], [], [])[0]:
                break
            conn, _ = listener.accept()
            with conn, conn.makefile("rb") as stream:
                request = json.loads(stream.readline(LIMIT))
                if request == {"stop": True}:
                    conn.sendall(b'{}\n')
                    break
                with contextlib.redirect_stdout(sys.stderr):
                    rc = _execute(request["argv"])
                    gc.collect()
                    torch = sys.modules.get("torch")
                    allocated = 0
                    if torch and torch.cuda.is_initialized():
                        torch.cuda.synchronize()
                        allocated = torch.cuda.max_memory_allocated()
                        torch.cuda.empty_cache()
                reply = dict(returncode=rc, peak_allocated_bytes=allocated,
                             peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
                print(json.dumps(reply), file=sys.stderr, flush=True)
                conn.sendall(json.dumps(reply).encode() + b"\n")
    if "farm_runtime.vllm_reviewer" in sys.modules:
        from farm_runtime.vllm_reviewer import _shutdown_engine
        _shutdown_engine()


def _docker(role, settings, root, run, sockets, name, env):
    geometry = role == "geometry"
    python = "/opt/conda/envs/rest3d/bin/python" if geometry else "/home/scene_graph/.venv/bin/python"
    command = ["docker", "run", "--rm", "--pull", "never", "--name", name,
               "--network", "none", "--read-only", "--security-opt", "no-new-privileges",
               "--cap-drop", "ALL", "--tmpfs", "/tmp:rw,exec,size=3g", "--user",
               f"{os.getuid()}:{os.getgid()}", "--gpus", "device=0", "--workdir", root]
    quality = run / "quality"
    quality.mkdir(exist_ok=True)
    for path in sorted({root, *settings["read_roots"]}):
        if not Path(path).is_absolute() or not Path(path).exists():
            raise ValueError(f"absolute worker input missing: {path}")
        command.extend(["--mount", f"type=bind,src={path},dst={path},readonly"])
    command.extend(["-v", f"{quality}:{quality}", "-v", f"{sockets}:/ipc"])
    cache = Path(settings["jit_cache"])
    cache.mkdir(parents=True, exist_ok=True)
    for name in ('jit', 'triton', 'inductor', 'vllm', 'flashinfer'):
        directory = cache / name
        directory.mkdir(exist_ok=True)
        command.extend(['-v', f'{directory}:{directory}'])
    paths = [root + "/src", root]
    if role == "detector":
        paths.insert(0, settings["detector_path"])
    variables = dict(HOME="/tmp", TMPDIR="/tmp", PYTHONDONTWRITEBYTECODE="1",
                     PYTHONPATH=":".join(paths), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                     YOLO_CONFIG_DIR="/tmp/ultralytics", MPLCONFIGDIR="/tmp/mpl",
                     OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MAX_JOBS="4",
                     TORCH_EXTENSIONS_DIR=str(cache / "jit"), TRITON_CACHE_DIR=str(cache / "triton"),
                     TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), VLLM_CACHE_ROOT=str(cache / "vllm"),
                     FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer"))
    for k in ("FARM_RUN_FINGERPRINT_CACHE", "FARM_TEXT_PE_CACHE", "FARM_PROCESS_MODEL_CACHE",
              "FARM_PROCESS_GAUSSIAN_CACHE", "FARM_VLM_BACKEND", "FARM_GPU_DESCRIPTOR_MATCH",
              "FARM_EMIT_DEBUG_VISUALS", "FARM_DETECTOR_BATCH", "FARM_VLM_BATCH_SIZE"):
        if k in env:
            variables[k] = env[k]
    if role in settings.get("preload", {}):
        variables["FARM_PRELOAD"] = json.dumps(dict(
            role=role, inputs=settings["preload"][role],
            renderer_sh_degree=settings.get("renderer_sh_degree")))
    for key, value in variables.items():
        command.extend(["-e", f"{key}={value}"])
    return [*command, "--entrypoint", python, settings["geometry_image" if geometry else "main_image"],
            "-m", "farm_runtime.worker_pool", "serve", "/ipc/" + role, "/ipc/owner"]


class WorkerPool:
    def __init__(self, plan, run_dir):
        self.settings = (plan.raw.get("quality_profile") or {}).get("workers")
        self.last = {}
        self.live = {}
        self.run = run_dir
        if self.settings:
            self.root = plan.base_context(run_dir)["execution_project_root"]
            for key in plan.stage_order:
                role = plan.stages_by_id[key].env.get("FARM_WORKER_ROLE")
                if role in ROLES:
                    self.last[role] = key
            self.sockets = tempfile.TemporaryDirectory(prefix="farm-ipc-", dir="/tmp")
            self.owner = socket.socket(socket.AF_UNIX)
            self.owner.bind(str(Path(self.sockets.name) / "owner"))
            # One pending connection per role. No payload, closing this file
            # descriptor releases all idle workers even on host process death.
            self.owner.listen(len(ROLES))

    def prepare(self, stage, env):
        role = stage.env.get("FARM_WORKER_ROLE")
        if not self.settings or role not in self.last:
            return env
        if not self.live and self.settings.get('preload'):
            for other in self.last:
                self._start(other, env)
        address = self._start(role, env)
        return dict(env, FARM_WORKER_SOCKET=str(address))

    def _start(self, role, env):
        address = Path(self.sockets.name) / role
        if role not in self.live:
            name = "farm-" + role + "-" + uuid.uuid4().hex
            command = _docker(role, self.settings, self.root, self.run, self.sockets.name, name, env)
            with (self.run / "logs" / f"worker-{role}.log").open("ab") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            self.live[role] = (process, address, name)
            deadline = time.monotonic() + 60
            while not address.exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{role} worker failed to start, see logs/worker-{role}.log")
                time.sleep(.025)
        return address

    def after(self, stage_id):
        for role, last in list(self.last.items()):
            if last == stage_id:
                del self.last[role]
                if role in self.live:
                    self._join(role)

    def _join(self, role):
        process, address, name = self.live.pop(role)
        try:
            if process.poll() is None:
                if address.exists():
                    _exchange(address, {"stop": True})
                else:
                    raise RuntimeError(f"{role} never opened its socket")
            if process.wait(timeout=45):
                raise RuntimeError(f"abnormal shutdown of {role} worker")
        finally:
            if process.poll() is None:
                subprocess.run(["docker", "stop", "--time", "5", name], check=False)
                process.wait(timeout=30)

    def close(self):
        errors = []
        for role in list(self.live):
            try:
                self._join(role)
            except Exception as exc:
                errors.append(str(exc))
        if self.settings:
            self.owner.close()
            self.sockets.cleanup()
        if errors:
            raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(*sys.argv[2:])
    else:
        response = _exchange(os.environ["FARM_WORKER_SOCKET"], dict(argv=sys.argv[1:]))
        print(json.dumps(response))
        sys.exit(response["returncode"])
