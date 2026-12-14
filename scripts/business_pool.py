"""Per-job MemCache configuration, cold MetaService and private SSD scratch.

The system configuration, installed connector, existing MetaService and stored
objects are never rewritten. All serving processes get the same per-arm paths.
"""

import ast
import contextlib
import fcntl
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from store_media_check import BACKEND, LOCAL_CONFIG, allocation_medium, installed_backend

from kvcompass_ascend.store_media import LOCAL, SHM, SHM_FULL

META_CONFIG = "/usr/local/memcache_hybrid/latest/config/mmc-meta.conf"
PREFIX = "ock.mmc.local_service."
RPC = "ock.mmc.meta_service_url"
HTTP = "ock.mmc.meta_service.metrics_url"
LOCAL_STORE = PREFIX + "config_store_url"
META_STORE = "ock.mmc.meta_service.config_store_url"
SSD = "dir_store.base_path"


def setting(path, key):
    found = []
    with path.open() as stream:
        for line in stream:
            name, eq, value = line.partition("#")[0].partition("=")
            if eq and name.strip() == key:
                found.append(value.strip())
    if len(found) != 1 or not found[0]:
        raise ValueError(f"need one {key} in {path.name}")
    return found[0]


def private_config(source, target, replacements):
    remaining = dict(replacements)
    with source.open() as lines, target.open("x") as dest:
        target.chmod(0o600)
        for line in lines:
            name, eq, _ = line.partition("#")[0].partition("=")
            name = name.strip()
            if eq and name in replacements:
                if name not in remaining:
                    raise ValueError(f"duplicate config field {name}")
                line = f"{name} = {remaining.pop(name)}\n"
            dest.write(line)
        for name, value in remaining.items():
            dest.write(f"\n{name} = {value}\n")


def connector_overlay(folder, backend):
    """Reproduce the tested batch_alloc literal in a private package tree.

    Link unchanged modules to the installed package. No writes inside site-packages.
    Do not reuse bytecode for the one copied source file.
    """
    if allocation_medium(backend) == 0:
        return None
    if allocation_medium(backend) != 1 or not backend.as_posix().endswith("/" + BACKEND.as_posix()):
        raise ValueError("unrecognized MemcacheBackend")
    package = backend.parents[len(BACKEND.parts) - 1]
    dest = folder / "vllm_ascend"
    source = package
    for step in BACKEND.parts:
        dest.mkdir()
        for entry in source.iterdir():
            if entry.name not in (step, "__pycache__"):
                (dest / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        source, dest = source / step, dest / step
    content = backend.read_bytes()
    tree = ast.parse(content)
    (medium,) = [
        call.args[2]
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "MemcacheBackend"
        for method in cls.body
        if isinstance(method, ast.FunctionDef) and method.name == "batch_alloc"
        for call in ast.walk(method)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "self.store.batch_alloc"
    ]
    lines = content.splitlines(keepends=True)
    line = lines[medium.lineno - 1]
    if line[medium.col_offset : medium.end_col_offset] != b"1":
        raise ValueError("unexpected allocation literal")
    lines[medium.lineno - 1] = line[: medium.col_offset] + b"0" + line[medium.end_col_offset :]
    dest.write_bytes(b"".join(lines))
    if allocation_medium(dest) != 0:
        raise ValueError("private backend verification failed")
    return folder


def endpoints(local, meta):
    """Isolate single-host test control sockets from any existing metadata service."""
    if setting(local, RPC) != setting(meta, RPC) or setting(local, LOCAL_STORE) != setting(meta, META_STORE):
        raise ValueError("inconsistent MetaService RPC or config store")
    with contextlib.ExitStack() as stack:
        addresses = []
        for key, scheme in ((RPC, "tcp"), (META_STORE, "tcp"), (HTTP, "http")):
            original = urlsplit(setting(meta, key))
            if original.scheme != scheme or not original.hostname or original.username or original.password:
                raise ValueError("isolated single-host trials require TCP and HTTP, no HA")
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            addresses.append(f"{scheme}://127.0.0.1:{sock.getsockname()[1]}")
        return tuple(addresses)


def write_profiles(directory, local, meta, mode, addresses, scratch=None):
    if mode not in (SHM, SHM_FULL):
        raise ValueError("no MemCache profile for local-hbm")
    rpc, store, http = addresses
    inputs = directory / "mmc-local.conf", directory / "mmc-meta.conf"
    edits = {RPC: rpc, LOCAL_STORE: store}
    if mode in (SHM, SHM_FULL):
        edits.update(
            {
                PREFIX + k: v
                for k, v in {
                    "protocol": "host_shm",
                    "hbm.size": "0GB",
                    "max.hbm.size": "0GB",
                    "dram.size": "16GB",
                    "max.dram.size": "16GB",
                    "storage.enabled": str(mode == SHM_FULL).lower(),
                }.items()
            }
        )
    if mode == SHM_FULL and scratch:
        edits[SSD] = str(scratch)
    private_config(local, inputs[0], edits)
    private_config(meta, inputs[1], {RPC: rpc, META_STORE: store, HTTP: http})
    return inputs


def stop_child(proc, *, group=False):
    if proc.poll() is None:
        if group:
            # start_new_session=True. vLLM has a separate setsid and is
            # terminated by its own launcher, never by a shared PID/name scan.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, 15)
        else:
            proc.terminate()
        try:
            proc.wait(timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("owned process has not stopped, do not start another trial") from exc


def metadata_busy():
    # v1.3 takes one advisory lock even when ports differ. A stale file is harmless.
    try:
        fd = os.open("/tmp/mmc_meta_service.lock", os.O_WRONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def cold(client, timeout=0):
    deadline = time.monotonic() + timeout
    while True:
        for endpoint in ("/get_all_segments", "/get_all_keys"):
            response = client.get(endpoint)
            response.raise_for_status()
            if response.content.strip():
                break
        else:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("MetaService has existing segments/keys. No shared data was cleared.")
        time.sleep(1)
    reply = client.get("/metrics/summary")
    reply.raise_for_status()
    if not all(key + "=" in reply.text for key in ("get_hit_dram", "get_hit_ssd", "rewarm", "rewarm_fail")):
        raise RuntimeError("calibration counters unavailable on MetaService")


@contextlib.contextmanager
def idle_metadata(base):
    # Reuse only a previously running, explicitly selected, empty test instance.
    with httpx.Client(base_url=base, timeout=5, trust_env=False) as client:
        client.get("/health").raise_for_status()
        cold(client, timeout=60)
        yield


@contextlib.contextmanager
def scratch_dir(parent=None):
    directory = Path(tempfile.mkdtemp(prefix="kvcompass-", dir=parent))
    try:
        yield directory
    finally:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", 8811))
            except OSError as exc:
                raise RuntimeError(f"8811 is still in use, kept private scratch {directory}") from exc
        shutil.rmtree(directory)


@contextlib.contextmanager
def meta_service(base, env, output):
    with output.open("x") as log, httpx.Client(base_url=base, timeout=4, trust_env=False) as client:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from memcache_hybrid import MetaService; raise SystemExit(MetaService.main())",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"MetaService exited, see {output}")
                try:
                    if client.get("/health").is_success:
                        cold(client)
                        break
                except httpx.TransportError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"MetaService not ready, see {output}")
            yield
            if proc.poll() is not None:
                raise RuntimeError("MetaService exited during the trial")
        finally:
            stop_child(proc)


class Pools:
    def __init__(self, root, *, local=None, meta=None):
        self.root = Path(root)
        self.local = Path(local or LOCAL_CONFIG)
        self.meta = Path(meta or META_CONFIG)
        self.addresses = None
        self.reuse = False

    def preflight(self, *, ssd=True, reuse=False):
        if allocation_medium(installed_backend()) not in (0, 1):
            raise ValueError("unknown batch_alloc media")
        if ssd:
            self.base = Path(setting(self.local, SSD))
            if not self.base.is_absolute() or not self.base.is_dir() or self.base.resolve() == Path("/"):
                raise ValueError("expected existing dedicated DirStore directory")
            if not setting(self.local, "dir_store.capacity"):
                raise ValueError("missing DirStore capacity")
        self.addresses = endpoints(self.local, self.meta)
        if metadata_busy():
            if not reuse:
                raise RuntimeError(
                    "MetaService already active, use --reuse-idle-meta on an empty test instance"
                )
            self.reuse = True
            self.addresses = tuple(setting(self.meta, k) for k in (RPC, META_STORE, HTTP))

    @contextlib.contextmanager
    def trial(self, mode, label, env, *, check_only=False):
        env = env.copy()
        env.pop("OCK_MMC_BACKEND_TYPE", None)
        if mode == LOCAL:
            for k in ("MMC_META_CONFIG_PATH", "MMC_LOCAL_CONFIG_PATH", "KV_TRANSFER_CONFIG"):
                env.pop(k, None)
            yield env
            return
        if mode not in (SHM, SHM_FULL) or not self.addresses or not re.fullmatch("[a-z0-9.-]+", label):
            raise ValueError("invalid media or run label")
        with contextlib.ExitStack() as stack:
            private = stack.enter_context(scratch_dir())
            if not self.reuse:
                self.addresses = endpoints(self.local, self.meta)
            if mode in (SHM, SHM_FULL):
                overlay = connector_overlay(private, installed_backend())
                if overlay:
                    env["PYTHONPATH"] = os.pathsep.join([str(overlay), env["PYTHONPATH"]])
            # Delete only a fresh directory created and owned by this context.
            scratch = stack.enter_context(scratch_dir(self.base)) if mode == SHM_FULL else None
            if mode == SHM_FULL:
                env["OCK_MMC_BACKEND_TYPE"] = "dir_store"
            local, meta = write_profiles(private, self.local, self.meta, mode, self.addresses, scratch)
            env.update(
                KVCOMPASS_TRIAL_MMC_LOCAL=str(local),
                KVCOMPASS_TRIAL_MMC_META=str(meta),
                MMC_LOCAL_CONFIG_PATH=str(local),
                MMC_META_CONFIG_PATH=str(meta),
            )
            subprocess.run(
                [sys.executable, "scripts/store_media_check.py", "inspect", "--media", mode],
                check=True,
                env=env,
            )
            if not check_only:
                if self.reuse:
                    stack.enter_context(idle_metadata(self.addresses[2]))
                else:
                    output = (
                        private / "preflight.log" if label == "preflight" else self.root / f"{label}.meta.log"
                    )
                    stack.enter_context(meta_service(self.addresses[2], env, output))
            yield env
