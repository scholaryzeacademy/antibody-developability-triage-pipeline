"""Local web frontend: paste a sequence or upload a CSV, get a Stage 6 report.

Run with:
    uvicorn src.webapp.app:app --reload

Intentionally local-only (BUILD_PLAN.md §1.2: "not building a web SaaS
product in v1") -- no auth, no rate limiting, jobs run one at a time in
this process. See src/webapp/pipeline_runner.py for why Stage 5
(GDPa1/Jain benchmarking) is out of scope here and no GDPa1 data is
touched at all.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .jobs import JobManager

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
JOBS_ROOT = Path(os.environ.get("WEBAPP_JOBS_DIR", tempfile.gettempdir())) / "adtp_webapp_jobs"

app = FastAPI(title="Antibody Developability Triage — Local Report Generator")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
job_manager = JobManager(JOBS_ROOT, aggrescan_bin=os.environ.get("AGGRESCAN3D_BIN"))

REQUIRED_BATCH_COLUMNS = {"antibody_id", "heavy_seq", "light_seq"}


@app.get("/")
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"error": None})


@app.post("/jobs/single")
def submit_single(antibody_id: str = Form(...), heavy_seq: str = Form(...), light_seq: str = Form(...)):
    df = pd.DataFrame([{"antibody_id": antibody_id, "heavy_seq": heavy_seq, "light_seq": light_seq}])
    job_id = job_manager.submit(df)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.post("/jobs/batch")
async def submit_batch(request: Request, file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str)
    except Exception as exc:
        return templates.TemplateResponse(
            request, "index.html", {"error": f"Could not parse CSV: {exc}"}, status_code=400
        )
    missing = REQUIRED_BATCH_COLUMNS - set(df.columns)
    if missing:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"error": f"CSV is missing required column(s): {', '.join(sorted(missing))}"},
            status_code=400,
        )
    if df.empty:
        return templates.TemplateResponse(
            request, "index.html", {"error": "Uploaded CSV has no rows."}, status_code=400
        )
    job_id = job_manager.submit(df[["antibody_id", "heavy_seq", "light_seq"]])
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.get("/jobs/{job_id}")
def job_status(request: Request, job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job id")
    return templates.TemplateResponse(request, "job_status.html", {"job": job})


@app.get("/jobs/{job_id}/report/{file_path:path}")
def job_report_file(job_id: str, file_path: str):
    job = job_manager.get(job_id)
    if job is None or job.status != "done" or job.result is None:
        raise HTTPException(404, "Report not available")

    report_dir = job.result.report_dir.resolve()
    target = (report_dir / file_path).resolve()
    if report_dir not in target.parents and target != report_dir:
        raise HTTPException(403, "Invalid path")
    if not target.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(target)
