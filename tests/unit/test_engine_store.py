import json

import numpy as np
import pytest

from src.engine import JobRecord, JobStore, LiveState, LiveUpdate


def test_store_round_trip_update_list_delete(tmp_path):
    store = JobStore(tmp_path / "db" / "jobs.sqlite")
    a = JobRecord("a", "case-a", created=1.0)
    b = JobRecord("b", "case-b", created=2.0)
    store.add(a)
    store.add(b)
    with pytest.raises(ValueError, match="exists"):
        store.add(a)
    assert store.get("a") == a
    rec = store.update(
        "a", status="running", step=10, converged=True, coefficients={"x": [1.0, 2.0]}
    )
    assert (
        rec.status == "running"
        and rec.converged
        and rec.coefficients == {"x": [1.0, 2.0]}
    )
    assert [r.id for r in store.list()] == ["b", "a"]
    assert [r.id for r in store.list(status="running")] == ["a"]
    assert [r.id for r in store.list(limit=1)] == ["b"]
    with pytest.raises(ValueError):
        store.update("a", status="exploded")
    with pytest.raises(ValueError):
        store.update("a", colour="red")
    with pytest.raises(KeyError):
        store.update("zzz", step=1)
    store.delete("b")
    with pytest.raises(KeyError):
        store.get("b")
    json.dumps(store.get("a").to_dict())


def test_mark_interrupted_and_reopen(tmp_path):
    path = tmp_path / "jobs.sqlite"
    store = JobStore(path)
    for job_id, status in [("q", "queued"), ("r", "running"), ("d", "done")]:
        store.add(JobRecord(job_id, "c", status=status))
    store.close()
    store = JobStore(path)
    assert sorted(store.mark_interrupted()) == ["q", "r"]
    assert store.get("r").status == "interrupted" and store.get("r").terminal
    assert store.get("d").status == "done"


def test_live_state_history_field_and_persistence(tmp_path):
    state = LiveState("j")
    state.apply(LiveUpdate("j", "running"))
    assert state.steps == [] and state.latest.status == "running"
    u = np.ones((2, 4, 3), dtype=np.float32)
    state.apply(
        LiveUpdate("j", "running", "spin_up", 100, 0, False, {"a": (1.0, 0.1)}, u)
    )
    state.apply(
        LiveUpdate("j", "running", "averaging", 200, 1, True, {"a": (2.0, 0.2)})
    )
    assert state.steps == [100, 200] and state.phases == ["spin_up", "averaging"]
    assert state.coefficients == {"a": {"cd": [1.0, 2.0], "cl": [0.1, 0.2]}}
    assert state.field_step == 100 and state.u is u
    state.save(tmp_path)
    loaded = LiveState.load(tmp_path, "j")
    assert loaded.to_dict() == state.to_dict()
    np.testing.assert_array_equal(loaded.u, u)
    assert loaded.latest.coefficients == {"a": (2.0, 0.2)}
    assert LiveState.load(tmp_path / "missing", "x").latest is None
    assert not list(tmp_path.glob(".*tmp*"))
