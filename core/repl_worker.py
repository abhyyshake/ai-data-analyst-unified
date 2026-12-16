# core/repl_worker.py
"""Persistent stateful Python REPL worker executed inside an isolated session workspace.

Communicates with the parent process over stdin/stdout using single-line JSON messages while
redirecting user-code stdout/stderr cleanly into in-memory buffers.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import json
import os
import sys
import time
import traceback
import uuid
import warnings
from pathlib import Path

# Ensure non-interactive plotting backend before matplotlib is ever imported
os.environ["MPLBACKEND"] = "Agg"
warnings.filterwarnings("ignore", category=FutureWarning)

WORKSPACE_DIR = Path(os.environ["WORKSPACE_DIR"]).resolve()
RAW_DIR = Path(os.environ["RAW_DIR"]).resolve()
DATA_DIR = Path(os.environ["DATA_DIR"]).resolve()
MODELS_DIR = Path(os.environ["MODELS_DIR"]).resolve()
PLOTS_DIR = Path(os.environ["PLOTS_DIR"]).resolve()
REPORTS_DIR = Path(os.environ["REPORTS_DIR"]).resolve()

# Expose repository root read-only on sys.path so optional `core.ml_toolkit as mlt` is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Capture true IPC channels before user code can touch sys.stdout/sys.stderr
_IPC_IN = sys.stdin
_IPC_OUT = sys.stdout

# Soft filesystem guard: block direct access to host .env secrets or writing outside workspace
_REAL_OPEN = builtins.open
_SENSITIVE_FILENAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _guarded_open(file, mode="r", *args, **kwargs):
    if isinstance(file, (str, os.PathLike)):
        p = Path(file)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        else:
            p = p.resolve()

        if p.name in _SENSITIVE_FILENAMES:
            raise PermissionError(f"Access denied to sensitive file: {p.name}")

        writing = any(flag in mode for flag in ("w", "a", "x", "+"))
        if writing:
            if _is_within(p, RAW_DIR):
                raise PermissionError("RAW_DIR is read-only. Save outputs into DATA_DIR, MODELS_DIR, or PLOTS_DIR.")
            tmp_root = Path(os.environ.get("TMPDIR", "/tmp")).resolve()
            mpl_root = Path(os.environ.get("MPLCONFIGDIR", str(tmp_root))).resolve()
            if not (_is_within(p, WORKSPACE_DIR) or _is_within(p, tmp_root) or _is_within(p, mpl_root)):
                raise PermissionError(f"Write outside session workspace denied: {p}")

    return _REAL_OPEN(file, mode, *args, **kwargs)


builtins.open = _guarded_open


def _summarize_namespace(ns: dict) -> dict:
    """Return a tiny summary of user-created variables currently live in REPL memory."""
    summary = {}
    skip = {
        "__builtins__",
        "__name__",
        "WORKSPACE_DIR",
        "RAW_DIR",
        "DATA_DIR",
        "MODELS_DIR",
        "PLOTS_DIR",
        "REPORTS_DIR",
        "pd",
        "np",
        "mlt",
        "plt",
        "sns",
        "duckdb",
        "os",
        "json",
        "Path",
    }
    for k, v in ns.items():
        if k.startswith("_") or k in skip:
            continue
        tname = type(v).__name__
        if tname == "module" or callable(v) and tname == "function":
            continue
        try:
            if tname == "DataFrame":
                summary[k] = f"DataFrame{tuple(v.shape)}"
            elif tname == "Series":
                summary[k] = f"Series({len(v)}, {v.dtype})"
            elif tname == "ndarray":
                summary[k] = f"ndarray{tuple(v.shape)}"
            elif tname in ("Pipeline", "ColumnTransformer"):
                summary[k] = tname
            elif isinstance(v, (dict, list, tuple, set)):
                summary[k] = f"{tname}(len={len(v)})"
            elif isinstance(v, (int, float, bool)):
                summary[k] = f"{tname}={v}"
            elif isinstance(v, str):
                short = v if len(v) <= 40 else v[:37] + "..."
                summary[k] = f"str({short!r})"
            else:
                summary[k] = tname
        except Exception:
            summary[k] = tname
    # Cap number of tracked variables to keep prompt tiny
    if len(summary) > 20:
        keys = list(summary.keys())[-20:]
        summary = {k: summary[k] for k in keys}
    return summary


def _auto_save_open_figures() -> list[str]:
    """If user code created matplotlib figures without calling savefig(), save them automatically."""
    saved = []
    if "matplotlib.pyplot" in sys.modules:
        plt = sys.modules["matplotlib.pyplot"]
        fignums = plt.get_fignums()
        for num in fignums:
            fig = plt.figure(num)
            out_path = PLOTS_DIR / f"plot_{uuid.uuid4().hex[:8]}.png"
            fig.savefig(out_path, bbox_inches="tight", dpi=130)
            saved.append(str(out_path))
        if fignums:
            plt.close("all")
    return saved


def _exec_with_last_expr(code: str, ns: dict) -> None:
    """Execute Python code, Jupyter-style: print the final expression value if non-None."""
    tree = ast.parse(code, mode="exec")
    if not tree.body:
        return
    last = tree.body[-1]
    if isinstance(last, ast.Expr):
        body_without_last = ast.Module(body=tree.body[:-1], type_ignores=[])
        if body_without_last.body:
            exec(compile(body_without_last, "<agent_cell>", "exec"), ns, ns)
        expr = ast.Expression(body=last.value)
        val = eval(compile(expr, "<agent_cell>", "eval"), ns, ns)
        if val is not None:
            print(repr(val))
    else:
        exec(compile(tree, "<agent_cell>", "exec"), ns, ns)


def main() -> None:
    os.chdir(WORKSPACE_DIR)

    # Pre-populate workspace path constants & common lightweight imports
    namespace = {
        "__name__": "__main__",
        "WORKSPACE_DIR": str(WORKSPACE_DIR),
        "RAW_DIR": str(RAW_DIR),
        "DATA_DIR": str(DATA_DIR),
        "MODELS_DIR": str(MODELS_DIR),
        "PLOTS_DIR": str(PLOTS_DIR),
        "REPORTS_DIR": str(REPORTS_DIR),
        "os": os,
        "json": json,
        "Path": Path,
    }
    try:
        import numpy as np
        import pandas as pd

        pd.set_option("display.max_columns", 30)
        pd.set_option("display.width", 140)
        pd.set_option("display.max_rows", 30)
        namespace["pd"] = pd
        namespace["np"] = np
    except Exception:
        pass
    import types

    class _LazyMLToolkit(types.ModuleType):
        """Lazy module proxy for core.ml_toolkit supporting both `mlt.fn()` and `import mlt`."""

        def __init__(self):
            super().__init__("mlt")
            self._mod = None

        def _load(self):
            if self._mod is None:
                import core.ml_toolkit as _m

                self._mod = _m
            return self._mod

        def __getattr__(self, item):
            return getattr(self._load(), item)

        def __dir__(self):
            return dir(self._load())

    _mlt_proxy = _LazyMLToolkit()
    sys.modules["mlt"] = _mlt_proxy
    namespace["mlt"] = _mlt_proxy

    for raw_line in _IPC_IN:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as e:
            resp = {"ok": False, "stdout": "", "stderr": f"Invalid IPC request: {e}", "variables": {}, "auto_plots": [], "duration_ms": 0}
            _IPC_OUT.write(json.dumps(resp) + "\n")
            _IPC_OUT.flush()
            continue

        if req.get("cmd") == "ping":
            _IPC_OUT.write(json.dumps({"ok": True, "pong": True}) + "\n")
            _IPC_OUT.flush()
            continue

        code = req.get("code", "")
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        ok = True
        auto_plots = []
        t0 = time.monotonic()

        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                _exec_with_last_expr(code, namespace)
                auto_plots = _auto_save_open_figures()
        except BaseException:
            ok = False
            traceback.print_exc(file=stderr_buf)
            # Clean up any half-drawn figures on failure
            if "matplotlib.pyplot" in sys.modules:
                try:
                    sys.modules["matplotlib.pyplot"].close("all")
                except Exception:
                    pass

        duration_ms = int((time.monotonic() - t0) * 1000)
        resp = {
            "ok": ok,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "variables": _summarize_namespace(namespace),
            "auto_plots": auto_plots,
            "duration_ms": duration_ms,
        }
        _IPC_OUT.write(json.dumps(resp) + "\n")
        _IPC_OUT.flush()


if __name__ == "__main__":
    main()
