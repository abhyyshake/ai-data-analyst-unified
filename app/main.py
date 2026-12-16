# app/main.py
"""FastAPI backend for the Autonomous AI Data Analyst & ML Agent.

Key upgrades:
  - Per-session isolated workspaces (`workspaces/{thread_id}/`) with read-only raw storage
  - Seamless Postgres -> local SQLite -> Memory checkpointer (runs locally without Docker!)
  - Local Ollama (Mac M1) + Groq cloud provider support via `core/llm.py`
  - Turn-scoped chart delivery (fixes stale chart re-rendering)
  - Full artifact API for cleaned datasets, plots, trained ML pipelines, and reproducible scripts
  - Non-blocking, auto-invalidating HTML EDA report generation
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command

from core.checkpointer import open_checkpointer
from core.eda_report import generate_html_eda_report, load_tabular_file, pick_primary_dataset
from core.llm import get_llm_info
from core.sandbox import WORKSPACES_ROOT, sandbox_manager, sanitize_thread_id
from core.skills import delete_learned_skill, list_skills_metadata, load_skill_body
from core.super_agent import build_super_graph

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

WORKSPACES_ROOT.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _init_optional_callbacks() -> list:
    """Attach Langfuse callback only if keys are explicitly configured."""
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse.langchain import CallbackHandler

            handler = CallbackHandler()
            logger.info("Langfuse telemetry active.")
            return [handler]
        except Exception as e:
            logger.warning("Langfuse unavailable (%s); continuing without telemetry.", e)
    return []


CALLBACKS = _init_optional_callbacks()
super_graph = build_super_graph()


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_checkpointer(WORKSPACES_ROOT) as (checkpointer, backend_name):
        app.state.checkpointer = checkpointer
        app.state.checkpointer_backend = backend_name
        app.state.compiled_graph = super_graph.compile(checkpointer=checkpointer)
        logger.info("Agent ready | checkpointer=%s | llm=%s", backend_name, get_llm_info())
        yield

    sandbox_manager.close_all()
    for cb in CALLBACKS:
        if hasattr(cb, "flush"):
            try:
                cb.flush()
            except Exception:
                pass


app = FastAPI(title="Autonomous AI Data Analyst & ML Agent", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _extract_interrupt_payload(state_snapshot) -> tuple[Any, Dict[str, Any]]:
    """Extract structured interrupt payload and merged state values from a LangGraph snapshot."""
    payload = None
    values = dict(getattr(state_snapshot, "values", {}) or {})

    tasks = getattr(state_snapshot, "tasks", None) or []
    for task in tasks:
        if getattr(task, "state", None):
            sub_payload, sub_values = _extract_interrupt_payload(task.state)
            values.update(sub_values)
            if sub_payload is not None:
                payload = sub_payload
        interrupts = getattr(task, "interrupts", None) or []
        if payload is None and interrupts:
            payload = interrupts[0].value

    return payload, values


def _build_run_config(thread_id: str) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {"configurable": {"thread_id": sanitize_thread_id(thread_id)}}
    if CALLBACKS:
        cfg["callbacks"] = CALLBACKS
    return cfg


def _format_graph_result(
    thread_id: str,
    state_snapshot,
    output: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    sb = sandbox_manager.get(thread_id)
    inv = sb.list_workspace_inventory()

    if state_snapshot.next:
        payload, values = _extract_interrupt_payload(state_snapshot)
        clarification = payload if isinstance(payload, dict) else {
            "type": "clarification",
            "question": str(payload or "Please clarify how you would like to proceed."),
            "evidence": "",
            "options": [],
            "recommended_default": "",
        }
        return {
            "status": "paused",
            "thread_id": sb.thread_id,
            "clarification": clarification,
            "interrupt_msg": clarification.get("question", ""),
            "loaded_skills": values.get("loaded_skills", []),
            "notebook": values.get("notebook", {}),
            "artifacts": inv,
            "token_usage": values.get("token_usage", {}),
        }

    out = output or getattr(state_snapshot, "values", {}) or {}
    msgs = out.get("messages") or []
    last_msg = out.get("final_response") or (msgs[-1].content if msgs else "Task complete.")
    new_charts = out.get("new_charts") or []
    trace = [
        {
            "step": i + 1,
            "purpose": s.get("purpose", ""),
            "code": s.get("code", ""),
            "ok": s.get("ok", True),
            "output": s.get("output", ""),
            "error": s.get("error"),
            "duration_ms": s.get("duration_ms", 0),
            "new_datasets": s.get("new_datasets", []),
            "new_models": s.get("new_models", []),
            "new_plots": s.get("new_plots", []),
        }
        for i, s in enumerate(out.get("step_history") or [])
    ]

    return {
        "status": "success",
        "thread_id": sb.thread_id,
        "response": last_msg,
        "plot_url": f"/{new_charts[-1]}" if new_charts else None,
        "new_charts": [f"/{p}" for p in new_charts],
        "loaded_skills": out.get("loaded_skills", []),
        "artifacts": inv,
        "notebook": out.get("notebook", {}),
        "execution_trace": trace,
        "steps_executed": out.get("step_count", 0),
        "verification_passed": bool(out.get("verification_passed", True)),
        "token_usage": out.get("token_usage", {}),
    }


def _clean_json_val(obj: Any) -> Any:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.api.types.is_scalar(obj) and pd.isna(obj):
        return None
    if isinstance(obj, (pd.Timestamp, pd.Series, pd.Index)):
        return str(obj)
    return obj


def _deep_clean_json(d: Any) -> Any:
    if isinstance(d, dict):
        return {str(k): _deep_clean_json(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_deep_clean_json(v) for v in d]
    return _clean_json_val(d)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "llm": get_llm_info(),
        "checkpointer": getattr(app.state, "checkpointer_backend", "unknown"),
        "skills_count": len(list_skills_metadata()),
    }


@app.get("/skills")
async def get_skills():
    """Return all dynamically discovered Agent Skills (`skills/*/SKILL.md` + `skills/learned/*`)."""
    return {"skills": list_skills_metadata()}


@app.get("/skills/{skill_name}")
async def get_skill_detail(skill_name: str):
    """Inspect the full Markdown playbook of any installed or self-learned skill."""
    body = load_skill_body(skill_name)
    if body is None:
        return JSONResponse(status_code=404, content={"error": f"Skill '{skill_name}' not found."})
    return {"name": skill_name, "content": body}


@app.delete("/skills/learned/{skill_name}")
async def remove_learned_skill(skill_name: str):
    """Delete a self-learned skill (built-in skills are protected)."""
    removed = delete_learned_skill(skill_name)
    if not removed:
        return JSONResponse(status_code=404, content={"error": f"Learned skill '{skill_name}' not found."})
    return {"status": "deleted", "name": skill_name}


async def _sse_graph_stream(thread_id: str, payload: Any, config: Dict[str, Any]):
    """Stream live glass-box agent step events over Server-Sent Events (SSE)."""
    try:
        async for event in app.state.compiled_graph.astream(payload, config, stream_mode="updates"):
            for node_name, upd in event.items():
                if node_name == "__interrupt__":
                    continue
                if not isinstance(upd, dict):
                    continue
                evt: Dict[str, Any] = {"event": "step", "node": node_name}
                if node_name == "analyst":
                    act = upd.get("pending_action") or {}
                    args = act.get("args") or {}
                    evt["tool"] = act.get("tool")
                    evt["purpose"] = args.get("purpose") or args.get("question") or args.get("skill_names") or ""
                    if act.get("tool") == "run_python":
                        evt["code"] = args.get("code", "")
                elif node_name == "tool_executor":
                    hist = upd.get("step_history") or []
                    if hist:
                        last = hist[-1]
                        evt.update(
                            {
                                "ok": last.get("ok"),
                                "purpose": last.get("purpose", ""),
                                "duration_ms": last.get("duration_ms", 0),
                                "output": last.get("output", ""),
                                "error": last.get("error"),
                                "new_datasets": last.get("new_datasets", []),
                                "new_models": last.get("new_models", []),
                                "new_plots": last.get("new_plots", []),
                            }
                        )
                    if upd.get("loaded_skills"):
                        evt["loaded_skills"] = upd["loaded_skills"]
                elif node_name == "verifier":
                    evt["verification_passed"] = upd.get("verification_passed")
                    evt["verification_feedback"] = upd.get("verification_feedback")
                yield f"data: {json.dumps(_deep_clean_json(evt))}\n\n"

        snapshot = await app.state.compiled_graph.aget_state(config, subgraphs=True)
        final_payload = _format_graph_result(thread_id, snapshot, None)
        yield f"data: {json.dumps(_deep_clean_json({'event': 'final', 'data': final_payload}))}\n\n"
    except Exception as e:
        logger.error("SSE stream error: %s", e, exc_info=True)
        yield f"data: {json.dumps({'event': 'error', 'error': str(e)})}\n\n"


@app.post("/upload/stream")
async def upload_files_stream(
    thread_id: str = Form(...),
    user_input: str = Form("Explore the uploaded data, diagnose data quality and missingness, clean it safely, and recommend ideal next steps."),
    autonomy_mode: str = Form("balanced"),
    files: List[UploadFile] = File(...),
):
    safe_tid = sanitize_thread_id(thread_id)
    sb = sandbox_manager.get(safe_tid)
    registered_paths: List[str] = []
    for uf in files:
        safe_name = Path(uf.filename or "upload.dat").name
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            shutil.copyfileobj(uf.file, tmp)
            tmp_path = Path(tmp.name)
        try:
            registered_paths.append(str(sb.register_raw_file(tmp_path, dest_name=safe_name)))
        finally:
            tmp_path.unlink(missing_ok=True)
    goal = user_input.strip() or "Explore the uploaded data, clean any issues, and summarize key findings."
    mode = autonomy_mode.strip().lower() if autonomy_mode.strip().lower() in ("autonomous", "balanced", "collaborative") else "balanced"
    config = _build_run_config(safe_tid)
    inputs = {
        "thread_id": safe_tid,
        "raw_files": registered_paths,
        "user_goal": goal,
        "autonomy_mode": mode,
        "messages": [("user", f"[Uploaded {len(registered_paths)} file(s)] {goal}")],
    }
    return StreamingResponse(_sse_graph_stream(safe_tid, inputs, config), media_type="text/event-stream")


@app.post("/chat/stream")
async def chat_stream(
    message: str = Form(...),
    thread_id: str = Form(...),
    autonomy_mode: str = Form("balanced"),
):
    safe_tid = sanitize_thread_id(thread_id)
    config = _build_run_config(safe_tid)
    mode = autonomy_mode.strip().lower() if autonomy_mode.strip().lower() in ("autonomous", "balanced", "collaborative") else "balanced"
    inputs = {
        "thread_id": safe_tid,
        "user_goal": message.strip(),
        "autonomy_mode": mode,
        "messages": [("user", message.strip())],
    }
    return StreamingResponse(_sse_graph_stream(safe_tid, inputs, config), media_type="text/event-stream")


@app.post("/resume/stream")
async def resume_stream(
    thread_id: str = Form(...),
    user_feedback: str = Form(""),
):
    safe_tid = sanitize_thread_id(thread_id)
    config = _build_run_config(safe_tid)
    return StreamingResponse(_sse_graph_stream(safe_tid, Command(resume=user_feedback), config), media_type="text/event-stream")


@app.post("/upload")
async def upload_files(
    thread_id: str = Form(...),
    user_input: str = Form("Explore the uploaded data, diagnose data quality and missingness, clean it safely, and recommend ideal next steps."),
    autonomy_mode: str = Form("balanced"),
    files: List[UploadFile] = File(...),
):
    """Upload one or more datasets into a session-isolated read-only raw/ workspace and start the agent."""
    try:
        safe_tid = sanitize_thread_id(thread_id)
        sb = sandbox_manager.get(safe_tid)
        registered_paths: List[str] = []

        for uf in files:
            safe_name = Path(uf.filename or "upload.dat").name
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                shutil.copyfileobj(uf.file, tmp)
                tmp_path = Path(tmp.name)
            try:
                dest = sb.register_raw_file(tmp_path, dest_name=safe_name)
                registered_paths.append(str(dest))
            finally:
                tmp_path.unlink(missing_ok=True)

        goal = user_input.strip() or "Explore the uploaded data, clean any issues, and summarize key findings."
        mode = autonomy_mode.strip().lower()
        if mode not in ("autonomous", "balanced", "collaborative"):
            mode = "balanced"
        config = _build_run_config(safe_tid)
        inputs = {
            "thread_id": safe_tid,
            "raw_files": registered_paths,
            "user_goal": goal,
            "autonomy_mode": mode,
            "messages": [("user", f"[Uploaded {len(registered_paths)} file(s)] {goal}")],
        }

        output = await app.state.compiled_graph.ainvoke(inputs, config)
        snapshot = await app.state.compiled_graph.aget_state(config, subgraphs=True)
        return _format_graph_result(safe_tid, snapshot, output)

    except Exception as e:
        logger.error("Upload error: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/resume")
async def resume_pipeline(
    thread_id: str = Form(...),
    user_feedback: str = Form(""),
):
    """Resume a paused agent after a human clarification response."""
    try:
        safe_tid = sanitize_thread_id(thread_id)
        config = _build_run_config(safe_tid)

        snapshot = await app.state.compiled_graph.aget_state(config, subgraphs=True)
        if not snapshot.next:
            raise HTTPException(status_code=400, detail="Session is not currently waiting for clarification.")

        output = await app.state.compiled_graph.ainvoke(Command(resume=user_feedback), config)
        new_snapshot = await app.state.compiled_graph.aget_state(config, subgraphs=True)
        return _format_graph_result(safe_tid, new_snapshot, output)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Resume error: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/chat")
async def chat(
    message: str = Form(...),
    thread_id: str = Form(...),
    autonomy_mode: str = Form("balanced"),
):
    """Run any follow-up analytics, cleaning, visualization, or ML modeling task in the session."""
    try:
        safe_tid = sanitize_thread_id(thread_id)
        config = _build_run_config(safe_tid)
        mode = autonomy_mode.strip().lower()
        if mode not in ("autonomous", "balanced", "collaborative"):
            mode = "balanced"

        inputs = {
            "thread_id": safe_tid,
            "user_goal": message.strip(),
            "autonomy_mode": mode,
            "messages": [("user", message.strip())],
        }
        output = await app.state.compiled_graph.ainvoke(inputs, config)
        snapshot = await app.state.compiled_graph.aget_state(config, subgraphs=True)
        return _format_graph_result(safe_tid, snapshot, output)

    except Exception as e:
        logger.error("Chat error: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/predict")
async def predict_with_trained_model(
    thread_id: str = Form(...),
    model_name: Optional[str] = Form(None),
    records_json: Optional[str] = Form(None),
    threshold: Optional[float] = Form(None),
    cost_matrix_json: Optional[str] = Form(None),
    profit_matrix_json: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """Run live inference on JSON records or uploaded file using a trained session Pipeline.

    Supports instant zero-retrain decision threshold overrides via `threshold`, `cost_matrix_json`
    (`{"tp":0,"fp":1,"tn":0,"fn":10}`), or `profit_matrix_json` (`{"tp":150,"fp":-50,"tn":0,"fn":0}`).
    """
    safe_tid = sanitize_thread_id(thread_id)
    sb = sandbox_manager.get(safe_tid)

    model_files = sorted(sb.models_dir.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not model_files:
        return JSONResponse(status_code=404, content={"error": "No trained .joblib model found in this session."})

    target_model = (sb.models_dir / Path(model_name).name) if model_name else model_files[0]
    if not target_model.exists():
        return JSONResponse(status_code=404, content={"error": f"Model '{model_name}' not found."})

    try:
        if file is not None:
            with tempfile.NamedTemporaryFile(suffix=Path(file.filename or ".csv").suffix, delete=False) as tmp:
                shutil.copyfileobj(file.file, tmp)
                tmp_path = Path(tmp.name)
            try:
                df = await asyncio.to_thread(load_tabular_file, tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
        elif records_json:
            parsed = json.loads(records_json)
            df = pd.DataFrame([parsed] if isinstance(parsed, dict) else parsed)
        else:
            return JSONResponse(status_code=400, content={"error": "Provide either `records_json` or an uploaded `file`."})

        model = await asyncio.to_thread(joblib.load, target_model)

        # Compute effective runtime threshold override if caller provided new business costs/profits!
        from core.ml_toolkit import compute_bayes_threshold

        eff_threshold: Optional[float] = None
        if threshold is not None:
            eff_threshold = float(threshold)
        elif cost_matrix_json:
            cm = json.loads(cost_matrix_json)
            eff_threshold = compute_bayes_threshold(
                cost_tp=cm.get("tp", 0.0),
                cost_fp=cm.get("fp", 1.0),
                cost_tn=cm.get("tn", 0.0),
                cost_fn=cm.get("fn", 1.0),
            )["threshold"]
        elif profit_matrix_json:
            pm = json.loads(profit_matrix_json)
            eff_threshold = compute_bayes_threshold(profit_matrix=pm)["threshold"]

        probs_out = None
        if hasattr(model, "predict_proba"):
            try:
                probs = await asyncio.to_thread(model.predict_proba, df)
                probs_out = [[round(float(v), 4) for v in row] for row in probs]
            except Exception:
                probs = None
        else:
            probs = None

        if eff_threshold is not None and probs is not None and probs.shape[1] == 2:
            classes = getattr(model, "classes_", [0, 1])
            preds = np.where(probs[:, 1] >= eff_threshold, classes[1], classes[0])
        else:
            preds = await asyncio.to_thread(model.predict, df)

        resp: Dict[str, Any] = {
            "model_used": target_model.name,
            "num_records": len(df),
            "predictions": [_clean_json_val(x) for x in preds],
        }
        if probs_out is not None:
            resp["probabilities"] = probs_out
        if eff_threshold is not None:
            resp["decision_threshold"] = round(float(eff_threshold), 4)
            resp["threshold_source"] = "runtime_override"
        elif hasattr(model, "threshold"):
            resp["decision_threshold"] = round(float(model.threshold), 4)
            resp["threshold_source"] = "trained_model"
        return Response(content=json.dumps(_deep_clean_json(resp)), media_type="application/json")
    except Exception as e:
        logger.error("Predict error: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"error": f"Prediction failed: {e}"})


@app.get("/statistics")
async def get_data_statistics(thread_id: str = Query("default")):
    """Return live statistics and preview for the active dataset inside THIS session's workspace."""
    safe_tid = sanitize_thread_id(thread_id)
    sb = sandbox_manager.get(safe_tid)
    dataset_path = pick_primary_dataset(sb.workspace_dir)

    if dataset_path is None:
        return JSONResponse(status_code=404, content={"error": "No tabular dataset found in this session workspace."})

    try:
        df = await asyncio.to_thread(load_tabular_file, dataset_path)
        stats_dict = df.describe(include="all").to_dict()
        columns_info: Dict[str, Any] = {}

        for col in df.columns:
            s = df[col]
            col_entry: Dict[str, Any] = {
                "dtype": str(s.dtype),
                "missing_values": int(s.isna().sum()),
                "unique_values": int(s.nunique(dropna=True)),
                "is_numeric": bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)),
            }
            if col in stats_dict:
                col_entry.update(stats_dict[col])
            columns_info[str(col)] = col_entry

        payload = {
            "source_file": f"{dataset_path.parent.name}/{dataset_path.name}",
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": columns_info,
            "sample_data": df.head(10).to_dict(orient="records"),
            "artifacts": sb.list_workspace_inventory(),
        }
        return Response(content=json.dumps(_deep_clean_json(payload)), media_type="application/json")
    except Exception as e:
        logger.error("Stats error: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/artifacts/{thread_id}/{category}/{filename}")
async def get_artifact(thread_id: str, category: str, filename: str):
    """Safely serve plots, trained models, scripts, or datasets for a specific session."""
    if category not in ("raw", "data", "models", "plots", "reports"):
        raise HTTPException(status_code=400, detail="Invalid artifact category.")

    safe_tid = sanitize_thread_id(thread_id)
    safe_file = Path(filename).name
    sb = sandbox_manager.get(safe_tid)
    target = (sb.workspace_dir / category / safe_file).resolve()

    if not target.exists() or not target.is_file():
        return JSONResponse(status_code=404, content={"error": "Artifact not found."})

    return FileResponse(target, filename=safe_file)


@app.get("/download")
async def download_cleaned_data(
    thread_id: str = Query("default"),
    filename: Optional[str] = Query(None),
):
    """Download a session's cleaned dataset (auto-exporting Parquet to CSV if needed)."""
    safe_tid = sanitize_thread_id(thread_id)
    sb = sandbox_manager.get(safe_tid)

    if filename:
        target = sb.data_dir / Path(filename).name
        if not target.exists():
            target = sb.raw_dir / Path(filename).name
    else:
        target = pick_primary_dataset(sb.workspace_dir)

    if target is None or not target.exists():
        return JSONResponse(status_code=404, content={"error": "No dataset found in this session."})

    try:
        if target.suffix.lower() == ".csv":
            return FileResponse(path=target, filename=target.name, media_type="text/csv")
        df = await asyncio.to_thread(load_tabular_file, target)
        export_path = sb.reports_dir / f"{target.stem}_export.csv"
        await asyncio.to_thread(df.to_csv, export_path, index=False)
        return FileResponse(path=export_path, filename=f"{target.stem}.csv", media_type="text/csv")
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Failed to export dataset: {e}"})


@app.get("/generate-eda")
async def generate_eda_report(thread_id: str = Query("default")):
    """Generate (or serve fresh cached) session-scoped HTML EDA report without blocking async loop."""
    safe_tid = sanitize_thread_id(thread_id)
    sb = sandbox_manager.get(safe_tid)
    dataset_path = pick_primary_dataset(sb.workspace_dir)

    if dataset_path is None:
        return JSONResponse(status_code=404, content={"error": "No tabular dataset available to profile."})

    report_path = sb.reports_dir / "eda_report.html"
    try:
        generated = await asyncio.to_thread(generate_html_eda_report, dataset_path, report_path)
        return FileResponse(generated, media_type="text/html")
    except Exception as e:
        logger.error("EDA error: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"error": f"Failed to generate EDA: {e}"})


# Mount frontend cleanly at /ui so users can open http://localhost:8000/ui directly
if FRONTEND_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
