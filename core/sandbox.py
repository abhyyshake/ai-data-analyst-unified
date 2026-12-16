# core/sandbox.py
"""Session-isolated, persistent stateful Python REPL sandbox with strict env sanitization,
read-only raw storage, automatic artifact tracking, and context-safe output truncation.
"""

from __future__ import annotations

import json
import logging
import os
import re
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

WORKSPACES_ROOT = Path(os.getenv("WORKSPACES_DIR", "workspaces")).resolve()
WORKER_SCRIPT = Path(__file__).resolve().parent / "repl_worker.py"
MAX_WORKSPACE_MB = float(os.getenv("MAX_WORKSPACE_MB", "500"))
WORKSPACE_TTL_HOURS = float(os.getenv("WORKSPACE_TTL_HOURS", "24"))
SANDBOX_DOCKER = os.getenv("SANDBOX_DOCKER", "").lower() in ("1", "true", "yes")
SANDBOX_DOCKER_IMAGE = os.getenv("SANDBOX_DOCKER_IMAGE", "maya-sandbox:latest")
SANDBOX_MEM_LIMIT = os.getenv("SANDBOX_MEM_LIMIT", "2g")


class QuotaExceededError(Exception):
    """Raised when a session workspace exceeds its configured disk quota."""


def _rmtree_readonly_safe(path: Path) -> None:
    """Safely remove a workspace directory containing chmod-0444 read-only raw/ files."""
    if not path.exists():
        return
    for p in path.rglob("*"):
        try:
            if p.is_file() or p.is_dir():
                os.chmod(p, stat.S_IRUSR | stat.S_IWUSR | (stat.S_IXUSR if p.is_dir() else 0))
        except Exception:
            pass
    shutil.rmtree(path, ignore_errors=True)


def cleanup_stale_workspaces(
    base_dir: Optional[Path] = None,
    ttl_hours: Optional[float] = None,
) -> List[str]:
    """Evict session workspace folders whose files are all older than `ttl_hours`."""
    root = Path(base_dir).resolve() if base_dir else WORKSPACES_ROOT
    ttl = WORKSPACE_TTL_HOURS if ttl_hours is None else float(ttl_hours)
    if not root.exists() or ttl <= 0:
        return []

    cutoff = time.time() - ttl * 3600.0
    evicted: List[str] = []
    for child in root.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        files = [f for f in child.rglob("*") if f.is_file()]
        latest_mtime = max((f.stat().st_mtime for f in files), default=child.stat().st_mtime)
        if latest_mtime < cutoff:
            _rmtree_readonly_safe(child)
            evicted.append(child.name)
            logger.info("Evicted stale workspace '%s' (TTL=%sh).", child.name, ttl)
    return evicted


def sanitize_thread_id(thread_id: str) -> str:
    """Convert arbitrary thread_id into a safe single directory name."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", str(thread_id or "default"))
    return cleaned[:80] or "default"


def truncate_stdout(text: str, max_chars: int = 2200, max_lines: int = 45) -> str:
    """Bound stdout so giant DataFrame prints never blow up LLM context windows."""
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) > max_lines:
        head = lines[: max_lines - 10]
        tail = lines[-10:]
        text = "\n".join(head + [f"... [{len(lines) - max_lines} lines omitted] ..."] + tail)
    if len(text) > max_chars:
        half = max_chars - 300
        text = text[:half] + f"\n... [{len(text) - max_chars} chars omitted] ...\n" + text[-250:]
    return text


def truncate_stderr(text: str, max_lines: int = 18) -> str:
    """Keep traceback header and root-cause tail while trimming deep library frames."""
    if not text:
        return ""
    lines = text.strip().splitlines()
    if len(lines) <= max_lines:
        return text.strip()
    return "\n".join(lines[:3] + [f"... [{len(lines) - max_lines} traceback lines omitted] ..."] + lines[-(max_lines - 3) :])


class SessionSandbox:
    """Persistent stateful Python execution sandbox isolated to a single session workspace."""

    def __init__(self, thread_id: str, base_dir: Optional[Path] = None, timeout: int = 120):
        self.thread_id = sanitize_thread_id(thread_id)
        root = Path(base_dir).resolve() if base_dir else WORKSPACES_ROOT
        self.workspace_dir = root / self.thread_id
        self.raw_dir = self.workspace_dir / "raw"
        self.data_dir = self.workspace_dir / "data"
        self.models_dir = self.workspace_dir / "models"
        self.plots_dir = self.workspace_dir / "plots"
        self.reports_dir = self.workspace_dir / "reports"
        self.timeout = timeout

        for d in (self.workspace_dir, self.raw_dir, self.data_dir, self.models_dir, self.plots_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self.variables: Dict[str, str] = {}
        self.use_docker = SANDBOX_DOCKER and self._docker_ready()

    @staticmethod
    def _docker_ready() -> bool:
        try:
            r = subprocess.run(["docker", "info"], capture_output=True, timeout=4)
            return r.returncode == 0
        except Exception:
            return False

    def storage_mb(self) -> float:
        """Compute total disk footprint of this session workspace in megabytes."""
        if not self.workspace_dir.exists():
            return 0.0
        total = sum(f.stat().st_size for f in self.workspace_dir.rglob("*") if f.is_file())
        return round(total / 1_048_576.0, 4)

    def check_quota(self, max_mb: Optional[float] = None) -> float:
        """Verify workspace usage is within quota; raise QuotaExceededError otherwise."""
        limit = MAX_WORKSPACE_MB if max_mb is None else float(max_mb)
        total_bytes = sum(f.stat().st_size for f in self.workspace_dir.rglob("*") if f.is_file()) if self.workspace_dir.exists() else 0
        exact_mb = total_bytes / 1_048_576.0
        if exact_mb > limit:
            raise QuotaExceededError(
                f"Workspace quota exceeded ({exact_mb:.3f} MB / {limit:g} MB). Reset session or remove large files."
            )
        return round(exact_mb, 4)

    def register_raw_file(self, src_path: str | Path, dest_name: Optional[str] = None) -> Path:
        """Copy an uploaded file into the read-only raw/ directory of this session."""
        self.check_quota()
        src = Path(src_path)
        name = Path(dest_name or src.name).name
        dest = self.raw_dir / name
        if dest.exists():
            os.chmod(dest, stat.S_IRUSR | stat.S_IWUSR)
        shutil.copy2(src, dest)
        # Mark read-only so agent code can never mutate raw user data
        os.chmod(dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        self.check_quota()
        return dest

    def _build_sanitized_env(self) -> Dict[str, str]:
        """Strip all host secrets (.env keys, DB URLs, API tokens) from the sandbox subprocess."""
        mpl_cache = WORKSPACES_ROOT / ".mplcache"
        mpl_cache.mkdir(parents=True, exist_ok=True)
        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.workspace_dir),
            "TMPDIR": str(self.workspace_dir / ".tmp"),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl_cache),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "PYTHONNOUSERSITE": "1",
            "WORKSPACE_DIR": str(self.workspace_dir),
            "RAW_DIR": str(self.raw_dir),
            "DATA_DIR": str(self.data_dir),
            "MODELS_DIR": str(self.models_dir),
            "PLOTS_DIR": str(self.plots_dir),
            "REPORTS_DIR": str(self.reports_dir),
        }
        (self.workspace_dir / ".tmp").mkdir(exist_ok=True)
        return safe_env

    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        self._proc = subprocess.Popen(
            [sys.executable, "-u", str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.workspace_dir),
            env=self._build_sanitized_env(),
            text=True,
            bufsize=1,
        )
        return self._proc

    def _kill_worker(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=3)
            except Exception:
                pass
            self._proc = None

    def _snapshot_artifacts(self) -> Dict[str, Dict[str, float]]:
        def scan(directory: Path) -> Dict[str, float]:
            if not directory.exists():
                return {}
            out = {}
            for p in directory.iterdir():
                if p.is_file() and not p.name.startswith("."):
                    out[p.name] = p.stat().st_mtime
            return out

        return {
            "plots": scan(self.plots_dir),
            "data": scan(self.data_dir),
            "models": scan(self.models_dir),
        }

    def list_workspace_inventory(self) -> Dict[str, List[Dict[str, Any]]]:
        """Return compact file inventory (names + byte sizes) across all workspace folders."""
        inv: Dict[str, List[Dict[str, Any]]] = {}
        for label, d in (
            ("raw", self.raw_dir),
            ("data", self.data_dir),
            ("models", self.models_dir),
            ("plots", self.plots_dir),
        ):
            items = []
            if d.exists():
                for p in sorted(d.iterdir()):
                    if p.is_file() and not p.name.startswith("."):
                        items.append({"name": p.name, "bytes": p.stat().st_size})
            inv[label] = items
        return inv

    def _organize_root_artifacts(self) -> None:
        """If agent code saved datasets/models/plots in workspace root instead of subdirs, mirror/move cleanly."""
        ext_map = {
            ".parquet": self.data_dir,
            ".csv": self.data_dir,
            ".tsv": self.data_dir,
            ".xlsx": self.data_dir,
            ".joblib": self.models_dir,
            ".png": self.plots_dir,
            ".jpg": self.plots_dir,
        }
        for p in self.workspace_dir.iterdir():
            if not p.is_file() or p.name.startswith("."):
                continue
            target_dir = ext_map.get(p.suffix.lower())
            if target_dir is not None:
                dest = target_dir / p.name
                shutil.copy2(p, dest)

    def _run_docker_once(self, code: str, timeout: int) -> Dict[str, Any]:
        """Optional hardened container execution (`SANDBOX_DOCKER=true`): --network none,
        memory/CPU limits, and read-only raw/ mount."""
        t0 = time.monotonic()
        before = self._snapshot_artifacts()
        tmp_dir = self.workspace_dir / ".tmp"
        tmp_dir.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".py", dir=tmp_dir, delete=False, encoding="utf-8") as fh:
            preamble = (
                "import os\n"
                "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
                "RAW_DIR = '/workspace/raw'\n"
                "DATA_DIR = '/workspace/data'\n"
                "MODELS_DIR = '/workspace/models'\n"
                "PLOTS_DIR = '/workspace/plots'\n"
                "REPORTS_DIR = '/workspace/reports'\n"
            )
            fh.write(preamble + code)
            script_path = Path(fh.name)

        cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--memory", SANDBOX_MEM_LIMIT,
            "--cpus", "2",
            "-v", f"{self.workspace_dir}:/workspace",
            "-v", f"{self.raw_dir}:/workspace/raw:ro",
            "--workdir", "/workspace",
            SANDBOX_DOCKER_IMAGE,
            "python", f".tmp/{script_path.name}",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            ok = proc.returncode == 0
            out = truncate_stdout(proc.stdout or "")
            err = truncate_stderr(proc.stderr or "")
        except subprocess.TimeoutExpired:
            ok, out, err = False, "", f"Docker sandbox timed out after {timeout}s."
        except Exception as exc:
            ok, out, err = False, "", f"Docker sandbox error: {exc}"
        finally:
            script_path.unlink(missing_ok=True)

        self._organize_root_artifacts()
        after = self._snapshot_artifacts()
        return {
            "ok": ok,
            "output": out,
            "error": None if ok else (err or "Docker execution failed."),
            "stderr_warnings": err if ok and err else None,
            "variables": self.variables,
            "new_plots": sorted([f for f, mt in after["plots"].items() if before["plots"].get(f) != mt]),
            "new_datasets": sorted([f for f, mt in after["data"].items() if before["data"].get(f) != mt]),
            "new_models": sorted([f for f, mt in after["models"].items() if before["models"].get(f) != mt]),
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    def run(self, code: str, timeout: Optional[int] = None) -> Dict[str, Any]:
        """Execute Python code inside the persistent session worker (or Docker when enabled)."""
        eff_timeout = timeout or self.timeout
        with self._lock:
            if self.use_docker:
                return self._run_docker_once(code, eff_timeout)
            before = self._snapshot_artifacts()
            proc = self._ensure_worker()
            assert proc.stdin is not None and proc.stdout is not None

            try:
                proc.stdin.write(json.dumps({"code": code}) + "\n")
                proc.stdin.flush()
            except BrokenPipeError:
                self._kill_worker()
                proc = self._ensure_worker()
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps({"code": code}) + "\n")
                proc.stdin.flush()

            deadline = time.monotonic() + eff_timeout
            line = ""
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._kill_worker()
                    return {
                        "ok": False,
                        "output": "",
                        "error": f"Execution timed out after {eff_timeout}s. Worker was reset; optimize or subsample heavy operations.",
                        "variables": {},
                        "new_plots": [],
                        "new_datasets": [],
                        "new_models": [],
                        "duration_ms": eff_timeout * 1000,
                    }

                ready, _, _ = select.select([proc.stdout], [], [], min(remaining, 0.5))
                if ready:
                    line = proc.stdout.readline()
                    break
                if proc.poll() is not None:
                    err_tail = proc.stderr.read() if proc.stderr else "Worker exited unexpectedly."
                    self._kill_worker()
                    return {
                        "ok": False,
                        "output": "",
                        "error": truncate_stderr(f"Sandbox worker crashed: {err_tail}"),
                        "variables": {},
                        "new_plots": [],
                        "new_datasets": [],
                        "new_models": [],
                        "duration_ms": 0,
                    }

            if not line:
                err_tail = proc.stderr.read() if proc.stderr else "Empty worker response."
                self._kill_worker()
                return {
                    "ok": False,
                    "output": "",
                    "error": truncate_stderr(f"Sandbox worker terminated: {err_tail}"),
                    "variables": {},
                    "new_plots": [],
                    "new_datasets": [],
                    "new_models": [],
                    "duration_ms": 0,
                }

            payload = json.loads(line)
            self._organize_root_artifacts()
            after = self._snapshot_artifacts()

            new_plots = sorted([f for f, mt in after["plots"].items() if before["plots"].get(f) != mt])
            new_datasets = sorted([f for f, mt in after["data"].items() if before["data"].get(f) != mt])
            new_models = sorted([f for f, mt in after["models"].items() if before["models"].get(f) != mt])

            self.variables = payload.get("variables", {})
            ok = bool(payload.get("ok"))
            stdout_str = truncate_stdout(payload.get("stdout", ""))
            stderr_str = truncate_stderr(payload.get("stderr", ""))

            return {
                "ok": ok,
                "output": stdout_str,
                "error": None if ok else (stderr_str or "Execution failed with unknown error."),
                "stderr_warnings": stderr_str if ok and stderr_str else None,
                "variables": self.variables,
                "new_plots": new_plots,
                "new_datasets": new_datasets,
                "new_models": new_models,
                "duration_ms": payload.get("duration_ms", 0),
            }

    def close(self) -> None:
        with self._lock:
            self._kill_worker()

    def delete_workspace(self) -> None:
        """Close worker and wipe all files for this session cleanly."""
        with self._lock:
            self._kill_worker()
            _rmtree_readonly_safe(self.workspace_dir)


class SandboxManager:
    """Thread-safe registry managing per-session sandboxes with bounded concurrency for 8 GB RAM."""

    def __init__(self, max_sessions: int = 6):
        self._sessions: Dict[str, SessionSandbox] = {}
        self._last_used: Dict[str, float] = {}
        self._max_sessions = max_sessions
        self._lock = threading.Lock()

    def get(self, thread_id: str, base_dir: Optional[Path] = None) -> SessionSandbox:
        key = sanitize_thread_id(thread_id)
        with self._lock:
            if key in self._sessions:
                self._last_used[key] = time.monotonic()
                return self._sessions[key]

            # Evict oldest idle worker process (files on disk remain intact!)
            if len(self._sessions) >= self._max_sessions:
                oldest_key = min(self._last_used, key=self._last_used.get)
                self._sessions[oldest_key].close()
                del self._sessions[oldest_key]
                del self._last_used[oldest_key]

            sb = SessionSandbox(thread_id=key, base_dir=base_dir)
            self._sessions[key] = sb
            self._last_used[key] = time.monotonic()
            return sb

    def reset_session(self, thread_id: str, base_dir: Optional[Path] = None) -> None:
        """Terminate worker and wipe all disk artifacts for a session."""
        key = sanitize_thread_id(thread_id)
        with self._lock:
            sb = self._sessions.pop(key, None)
            self._last_used.pop(key, None)
        if sb is not None:
            sb.delete_workspace()
        else:
            root = Path(base_dir).resolve() if base_dir else WORKSPACES_ROOT
            _rmtree_readonly_safe(root / key)

    def close_all(self) -> None:
        with self._lock:
            for sb in self._sessions.values():
                sb.close()
            self._sessions.clear()
            self._last_used.clear()


sandbox_manager = SandboxManager()


# Backward-compatible lightweight wrapper so legacy imports don't break
class DockerREPL:
    """Backward-compatible wrapper around SessionSandbox."""

    def __init__(self, sandbox_dir: str = "workspaces", image_name: str = ""):
        self._sb = SessionSandbox(thread_id="default", base_dir=Path(sandbox_dir))

    def run(self, code: str) -> Dict[str, Any]:
        res = self._sb.run(code)
        return {"output": res["output"], "error": res["error"]}
