"""G4 rehearsal guard: the validation path of src/run_test.py never touches test_access.log or test rows."""
import hashlib, json, re
from pathlib import Path
import pandas as pd
import pytest
from src import run_test as rt
from src.reasons import is_banned


def _state(p):
    return (p.exists(), hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None,
            p.stat().st_mtime_ns if p.exists() else None)


def test_no_fit_in_run_test():
    src = Path(rt.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\.fit(_transform)?\(", src)


def test_validation_subset_never_writes_access_log(tmp_path):
    before = _state(rt.ACCESS_LOG)
    s = rt.run("validation", tmp_path, subset_n=600)
    assert _state(rt.ACCESS_LOG) == before
    assert s["test_access_log_written"] is False and "test_access_log_line" not in s
    for o in rt.OUTPUTS:
        assert (tmp_path / o).exists(), o
    sp = pd.read_csv(rt.SPLIT)
    val = set(sp.loc[sp["split"] == "validation", "ID"])
    summ = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summ["ids_read_count"] == 600 and summ["ids_read_all_in_split"] and summ["ids_read_in_other_splits"] == 0
    fc = [f"reason_{k}_feature" for k in (1, 2, 3)]
    for f in ["reasons_declined.csv", "example_decisions.csv"]:
        d = pd.read_csv(tmp_path / f)
        assert set(d["ID"]) <= val
        assert not d[fc].map(is_banned).to_numpy().any()
    # refuses to overwrite its own outputs (one pass per folder)
    with pytest.raises(AssertionError, match="refusing to overwrite"):
        rt.run("validation", tmp_path, subset_n=600)
    assert _state(rt.ACCESS_LOG) == before


def test_subset_forbidden_for_test_split(tmp_path):
    sp = pd.read_csv(rt.SPLIT)
    with pytest.raises(AssertionError, match="subset only for validation"):
        rt.load_rows(sp, "test", subset_n=10)  # asserts before any parquet read


# ---- preconditions (user-approved hardening): exercised in isolation, no data row is ever read
def _fake_git(status=""):
    import subprocess as sp

    def fake(cmd, **kw):
        out = status if cmd[:2] == ["git", "status"] else "0" * 40
        return sp.CompletedProcess(cmd, 0, stdout=out, stderr="")
    return fake


def _no_reads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("data read during precondition checks")
    monkeypatch.setattr(rt.pd, "read_parquet", boom)
    monkeypatch.setattr(rt.pd, "read_csv", boom)


def test_test_split_refuses_nonempty_access_log(tmp_path, monkeypatch):
    _no_reads(monkeypatch)
    monkeypatch.setattr(rt.subprocess, "run", _fake_git(""))
    log = tmp_path / "test_access.log"; log.write_text("2026-12-18T16:00:00\tgit=abc\n", encoding="utf-8")
    before = log.read_bytes()
    with pytest.raises(SystemExit, match="already has an entry"):
        rt.preconditions("test", access_log=log)
    assert log.read_bytes() == before


def test_override_flag_writes_a_line(tmp_path, monkeypatch):
    _no_reads(monkeypatch)
    monkeypatch.setattr(rt.subprocess, "run", _fake_git(""))
    log = tmp_path / "test_access.log"; log.write_text("first\n", encoding="utf-8")
    info = rt.preconditions("test", allow_second_test_run=True, access_log=log)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and "SECOND_TEST_RUN_OVERRIDE" in lines[1] and info["override_line"]


def test_override_flag_rejected_for_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(rt.subprocess, "run", _fake_git(""))
    with pytest.raises(SystemExit, match="only meaningful"):
        rt.preconditions("validation", allow_second_test_run=True, access_log=tmp_path / "x.log")


def test_test_split_refuses_dirty_src_or_models(tmp_path, monkeypatch):
    _no_reads(monkeypatch)
    monkeypatch.setattr(rt.subprocess, "run", _fake_git("?? src/run_test.py"))
    log = tmp_path / "test_access.log"  # absent -> first run
    with pytest.raises(SystemExit, match="uncommitted changes"):
        rt.preconditions("test", access_log=log)
    assert not log.exists()


def test_validation_allows_dirty_tree_and_records_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(rt.subprocess, "run", _fake_git("?? src/run_test.py"))
    log = tmp_path / "test_access.log"; log.write_text("x\n", encoding="utf-8")
    info = rt.preconditions("validation", access_log=log)
    assert info["git_status_src_models"] == ["?? src/run_test.py"]
    assert info["run_test_py_sha256"] == hashlib.sha256(Path(rt.__file__).read_bytes()).hexdigest()
    assert len(info["reasons_py_sha256"]) == 64 and log.read_text(encoding="utf-8") == "x\n"


def test_clean_first_test_run_passes_preconditions(tmp_path, monkeypatch):
    _no_reads(monkeypatch)
    monkeypatch.setattr(rt.subprocess, "run", _fake_git(""))
    info = rt.preconditions("test", access_log=tmp_path / "test_access.log")
    assert info["git_status_src_models"] == [] and not (tmp_path / "test_access.log").exists()
