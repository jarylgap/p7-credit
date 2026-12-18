import hashlib, pandas as pd, pytest
from src import data

def _df():
    return pd.read_parquet(data.CLEAN / "credit.parquet")

def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def test_refuses_different_seed_and_leaves_copy_untouched(tmp_path):
    copy = tmp_path / "split.csv"; copy.write_bytes((data.CLEAN / "split.csv").read_bytes())
    before, mt = _sha(copy), copy.stat().st_mtime_ns
    bad = data.split(_df(), seed=7)
    with pytest.raises(RuntimeError, match="mismatch"):
        data.guard_split(bad, copy)
    assert _sha(copy) == before and copy.stat().st_mtime_ns == mt

def test_matching_split_not_rewritten(tmp_path):
    copy = tmp_path / "split.csv"; copy.write_bytes((data.CLEAN / "split.csv").read_bytes())
    mt = copy.stat().st_mtime_ns
    assert data.guard_split(data.split(_df()), copy) == "frozen_ok"
    assert copy.stat().st_mtime_ns == mt and _sha(copy) == data.SPLIT_SHA

def test_writes_only_when_missing(tmp_path):
    p = tmp_path / "split.csv"
    assert data.guard_split(data.split(_df()), p) == "written" and _sha(p) == data.SPLIT_SHA
    with pytest.raises(RuntimeError):
        data.guard_split(data.split(_df(), seed=7), tmp_path / "new.csv")
    assert not (tmp_path / "new.csv").exists()
