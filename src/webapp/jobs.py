"""In-memory job store for the local web app.

One antibody set = one job, run in a single-worker background thread pool
so at most one pipeline run executes at a time — Stage 2's structure
prediction and Stage 3b's Aggrescan3D calls are already CPU/memory-heavy
per antibody (see src/stage2_structure/pipeline.py's docstring on the
memory this stage can consume), so serializing jobs avoids two concurrent
submissions competing for the same machine's resources. This is
intentionally in-memory only (jobs disappear on server restart) — this is
a local single-user convenience app, not a durable job queue.
"""

from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from .pipeline_runner import JobResult, run_pipeline_job

JobStatus = Literal["queued", "running", "done", "failed"]


@dataclass
class Job:
    job_id: str
    status: JobStatus = "queued"
    error: str | None = None
    result: JobResult | None = None


class JobManager:
    def __init__(self, jobs_root: Path, aggrescan_bin: str | None = None):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.jobs_root = Path(jobs_root)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._aggrescan_bin = aggrescan_bin

    def submit(self, input_df: pd.DataFrame) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = Job(job_id=job_id)
        self._executor.submit(self._run, job_id, input_df)
        return job_id

    def _run(self, job_id: str, input_df: pd.DataFrame) -> None:
        with self._lock:
            self._jobs[job_id].status = "running"
        try:
            result = run_pipeline_job(
                input_df, self.jobs_root / job_id, aggrescan_bin=self._aggrescan_bin
            )
        except Exception:  # surfaced to the user on the status page, not swallowed
            with self._lock:
                job = self._jobs[job_id]
                job.status = "failed"
                job.error = traceback.format_exc()
            return
        with self._lock:
            job = self._jobs[job_id]
            job.status = "done"
            job.result = result

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)
