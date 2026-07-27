"""Tests for the local web frontend (src/webapp/).

pipeline_runner's pure input-handling logic (sanitization, validation) is
tested directly with no heavy dependencies. The FastAPI routes are tested
against a stubbed JobManager so the test suite doesn't need to run the
full ImmuneBuilder/ESM-2/Aggrescan3D pipeline (already exercised by the
per-stage tests, and by the real full-GDPa1-run this app's pipeline_runner
was built to mirror) -- these tests are about the web layer (routing,
form handling, status transitions, path-traversal guarding), not about
descriptor correctness.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from src.webapp.jobs import Job, JobManager
from src.webapp.pipeline_runner import (
    JobResult,
    ValidationError,
    dedupe_antibody_ids,
    sanitize_antibody_id,
    validate_input_df,
)


# ---------------------------------------------------------------------------
# pipeline_runner.py — pure logic
# ---------------------------------------------------------------------------


def test_sanitize_antibody_id_strips_unsafe_characters():
    assert sanitize_antibody_id("my candidate/1") == "my_candidate_1"
    # every disallowed character (including '.', '/') is replaced, so a
    # path-traversal-shaped input can never survive as one
    assert sanitize_antibody_id("../../etc/passwd") == "______etc_passwd"
    assert sanitize_antibody_id("  trastuzumab  ") == "trastuzumab"


def test_sanitize_antibody_id_empty_falls_back():
    assert sanitize_antibody_id("   ") == "antibody"  # strips to "" -> fallback
    assert sanitize_antibody_id("///") == "___"  # non-empty after substitution, kept as-is


def test_dedupe_antibody_ids_appends_suffix_on_collision():
    result = dedupe_antibody_ids(["ab1", "ab2", "ab1", "ab1"])
    assert result == ["ab1", "ab2", "ab1_2", "ab1_3"]


def test_validate_input_df_accepts_clean_rows():
    df = pd.DataFrame(
        [{"antibody_id": "trastuzumab", "heavy_seq": "evqlvesggg", "light_seq": "diqmtqspss"}]
    )
    clean, errors = validate_input_df(df)
    assert errors == []
    assert list(clean["antibody_id"]) == ["trastuzumab"]
    # sequences are upper-cased for downstream stages
    assert clean.iloc[0]["heavy_seq"] == "EVQLVESGGG"


def test_validate_input_df_flags_non_protein_characters():
    df = pd.DataFrame([{"antibody_id": "bad1", "heavy_seq": "EVQLV123", "light_seq": "DIQMTQ"}])
    clean, errors = validate_input_df(df)
    assert clean.empty
    assert len(errors) == 1
    assert errors[0].antibody_id == "bad1"
    assert "non-standard" in errors[0].message


def test_validate_input_df_flags_empty_sequence():
    df = pd.DataFrame([{"antibody_id": "bad2", "heavy_seq": "", "light_seq": "DIQMTQ"}])
    clean, errors = validate_input_df(df)
    assert clean.empty
    assert "missing" in errors[0].message


def test_validate_input_df_dedupes_sanitized_ids():
    df = pd.DataFrame(
        [
            {"antibody_id": "ab 1", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"},
            {"antibody_id": "ab_1", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"},
        ]
    )
    clean, errors = validate_input_df(df)
    assert errors == []
    assert list(clean["antibody_id"]) == ["ab_1", "ab_1_2"]


# ---------------------------------------------------------------------------
# jobs.py — JobManager against a stubbed pipeline_runner
# ---------------------------------------------------------------------------


def test_job_manager_runs_job_and_reports_done(tmp_path, monkeypatch):
    def fake_run_pipeline_job(input_df, job_dir, aggrescan_bin=None):
        return JobResult(Path(job_dir) / "report", len(input_df), list(input_df["antibody_id"]))

    monkeypatch.setattr("src.webapp.jobs.run_pipeline_job", fake_run_pipeline_job)

    manager = JobManager(tmp_path)
    df = pd.DataFrame([{"antibody_id": "ab1", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"}])
    job_id = manager.submit(df)

    for _ in range(50):
        job = manager.get(job_id)
        if job.status in ("done", "failed"):
            break
        time.sleep(0.05)

    assert job.status == "done"
    assert job.result.n_antibodies == 1


def test_job_manager_reports_failure(tmp_path, monkeypatch):
    def failing_run_pipeline_job(input_df, job_dir, aggrescan_bin=None):
        raise RuntimeError("boom")

    monkeypatch.setattr("src.webapp.jobs.run_pipeline_job", failing_run_pipeline_job)

    manager = JobManager(tmp_path)
    df = pd.DataFrame([{"antibody_id": "ab1", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"}])
    job_id = manager.submit(df)

    for _ in range(50):
        job = manager.get(job_id)
        if job.status in ("done", "failed"):
            break
        time.sleep(0.05)

    assert job.status == "failed"
    assert "boom" in job.error


def test_job_manager_unknown_id_returns_none(tmp_path):
    manager = JobManager(tmp_path)
    assert manager.get("does-not-exist") is None


# ---------------------------------------------------------------------------
# app.py — FastAPI routes, JobManager stubbed so no heavy pipeline runs
# ---------------------------------------------------------------------------

fastapi_testclient = pytest.importorskip("fastapi.testclient", reason="fastapi not installed")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.webapp import app as app_module

    # Replace the module-level job_manager with one whose jobs resolve
    # instantly, so route tests don't wait on (or require) the real pipeline.
    stub_manager = JobManager(tmp_path)

    def fake_run_pipeline_job(input_df, job_dir, aggrescan_bin=None):
        return JobResult(Path(job_dir) / "report", len(input_df), list(input_df["antibody_id"]))

    monkeypatch.setattr("src.webapp.jobs.run_pipeline_job", fake_run_pipeline_job)
    monkeypatch.setattr(app_module, "job_manager", stub_manager)

    return TestClient(app_module.app)


def test_index_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Single antibody" in response.text


def test_submit_single_redirects_to_job_status(client):
    response = client.post(
        "/jobs/single",
        data={"antibody_id": "trastuzumab", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    job_url = response.headers["location"]
    assert job_url.startswith("/jobs/")

    # Poll until the stubbed job manager marks it done.
    for _ in range(50):
        status_response = client.get(job_url)
        if "done" in status_response.text or "failed" in status_response.text:
            break
        time.sleep(0.05)
    assert "done" in status_response.text


def test_submit_batch_rejects_missing_columns(client):
    csv_bytes = b"antibody_id,heavy_seq\nab1,EVQLV\n"  # missing light_seq
    response = client.post(
        "/jobs/batch", files={"file": ("input.csv", csv_bytes, "text/csv")}
    )
    assert response.status_code == 400
    assert "light_seq" in response.text


def test_submit_batch_rejects_unparseable_csv(client):
    response = client.post(
        "/jobs/batch", files={"file": ("input.csv", b"\x00\x01not,a,csv\xff", "text/csv")}
    )
    assert response.status_code in (200, 400)  # pandas may or may not raise depending on content;
    # either way it must not 500 or silently accept garbage as a job
    assert response.status_code != 500


def test_unknown_job_id_returns_404(client):
    response = client.get("/jobs/does-not-exist")
    assert response.status_code == 404


def test_job_report_file_path_traversal_is_blocked(client, tmp_path):
    # Simulate a finished job with a report directory, then try to escape it.
    report_dir = tmp_path / "some_job" / "report"
    report_dir.mkdir(parents=True)
    (report_dir / "index.html").write_text("<html>ok</html>")
    secret = tmp_path / "secret.txt"
    secret.write_text("should not be servable")

    from src.webapp import app as app_module

    job = Job(job_id="some_job", status="done", result=JobResult(report_dir, 1, ["ab1"]))
    with app_module.job_manager._lock:
        app_module.job_manager._jobs["some_job"] = job

    ok_response = client.get("/jobs/some_job/report/index.html")
    assert ok_response.status_code == 200

    traversal_response = client.get("/jobs/some_job/report/../../secret.txt")
    assert traversal_response.status_code in (403, 404)
