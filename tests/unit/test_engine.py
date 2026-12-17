"""Engine tests with real (tiny) case runs in worker processes."""

import asyncio
import copy

import pytest

from src.engine import Engine, JobRecord, JobStore
from src.physics.case import CaseSpec

CASE = {
    "name": "tiny",
    "domain": {"length": 0.08, "height": 0.04},
    "fluid": "water",
    "inflow": {"velocity": 0.002},
    "bodies": [
        {
            "name": "pin",
            "geometry": {"type": "Cylinder", "diameter": 0.01},
            "position": [0.025, 0.02],
            "structure": {
                "material": {"name": "pla"},
                "supports": [{"type": "ClampCircle", "radius": 0.002}],
            },
        }
    ],
    "numerics": {
        "cells_per_length": 10,
        "run": {
            "max_steps": 300,
            "chunk": 50,
            "window": 100,
            "average_steps": 100,
            "sample_every": 10,
            "snapshot_every": 20,
        },
    },
}


def _case(**run):
    data = copy.deepcopy(CASE)
    data["numerics"]["run"].update(run)
    return data


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, 120))


def test_submit_subscribe_and_result(tmp_path):
    async def main():
        async with Engine(tmp_path, field_every=5) as engine:
            job = await engine.submit(CaseSpec.from_dict(_case()))
            assert job.status == "running" and job.name == "tiny"
            updates = [u async for u in engine.subscribe(job.id)]
            record = await engine.wait(job.id)
            return engine, job, updates, record

    engine, job, updates, record = _run(main())
    phases = [u.phase for u in updates if u.index >= 0]
    assert phases[0] == "spin_up" and phases[-2:] == ["structure", "done"]
    order = {"spin_up": 0, "averaging": 1, "structure": 2, "done": 3}
    assert [order[p] for p in phases] == sorted(order[p] for p in phases)
    fields = [u for u in updates if u.u is not None]
    assert fields and all(u.u.shape == (2, 80, 40) for u in fields)
    assert str(fields[0].u.dtype) == "float32"
    assert set(updates[-2].coefficients) == {"pin"}
    assert updates[-1].terminal and updates[-1].status == "done"
    assert record.status == "done" and record.step == updates[-1].step
    assert record.started <= record.finished
    # a new engine (after close) still finds everything on disk
    engine = Engine(tmp_path)
    assert engine.interrupted == []
    result = engine.result(job.id)
    assert result.bodies[0].von_mises.max() > 0
    snap = engine.snapshot(job.id)
    assert snap.steps == [u.step for u in updates if u.index >= 0]
    assert snap.u is not None and snap.latest.status == "done"
    late = _run(_collect(engine, job.id))
    assert len(late) == 1 and late[0].status == "done" and late[0].u is not None
    assert engine.case(job.id).name == "tiny"
    assert [r.id for r in engine.list()] == [job.id]
    engine.delete(job.id)
    assert not engine.job_dir(job.id).exists() and engine.list() == []


async def _collect(engine, job_id):
    return [u async for u in engine.subscribe(job_id)]


def test_queue_respects_max_workers_and_cancel(tmp_path):
    async def main():
        async with Engine(tmp_path, max_workers=1) as engine:
            long = await engine.submit(_case(max_steps=10**6, rtol=1e-12))
            short = await engine.submit(_case())
            assert engine.get(short.id).status == "queued"
            stream = engine.subscribe(long.id)
            first = await anext(stream)  # current state
            progress = await anext(stream)
            while progress.index < 0:
                progress = await anext(stream)
            assert progress.phase == "spin_up"
            cancelled = await engine.cancel(long.id)
            rest = [u async for u in stream]
            await engine.wait(short.id)
            return engine, first, cancelled, rest, short

    _, first, cancelled, rest, short = _run(main())
    engine = Engine(tmp_path)
    assert first.status == "running"
    assert cancelled.status == "cancelled"
    assert rest[-1].status == "cancelled" and rest[-1].terminal
    assert engine.get(short.id).status == "done"


def test_cancel_queued_job_and_resubmit(tmp_path):
    async def main():
        async with Engine(tmp_path, max_workers=1) as engine:
            a = await engine.submit(_case())
            b = await engine.submit(_case())
            await engine.cancel(b.id)
            assert (await engine.cancel(b.id)).status == "cancelled"  # idempotent
            await engine.wait(a.id)
            c = await engine.resubmit(b.id)
            await engine.wait(c.id, timeout=60)
            return engine, b, c

    _, b, c = _run(main())
    engine = Engine(tmp_path)
    assert engine.get(b.id).status == "cancelled" and engine.get(b.id).started is None
    assert engine.get(c.id).status == "done" and c.id != b.id


def test_worker_failure_is_reported(tmp_path):
    data = _case()
    data["bodies"].append(copy.deepcopy(data["bodies"][0]))
    data["bodies"][1]["name"] = "pin2"
    data["bodies"][1]["position"] = [0.028, 0.02]  # overlaps: fails in the worker

    async def main():
        async with Engine(tmp_path) as engine:
            job = await engine.submit(data)
            return engine, await engine.wait(job.id)

    _, record = _run(main())
    engine = Engine(tmp_path)
    assert record.status == "failed" and "pin2" in record.error
    assert "Traceback" in (engine.job_dir(record.id) / "error.txt").read_text()
    with pytest.raises(ValueError, match="failed"):
        engine.result(record.id)


def test_submit_validation_lock_and_recovery(tmp_path):
    async def main():
        async with Engine(tmp_path) as engine:
            bad = _case()
            bad["numerics"]["cells_per_length"] = -1
            with pytest.raises(ValueError):
                await engine.submit(bad)
            flow_only = _case()
            flow_only["bodies"][0]["structure"] = None
            with pytest.raises(ValueError, match="structure"):
                await engine.submit(flow_only)
            with pytest.raises(RuntimeError, match="another engine"):
                Engine(tmp_path)
            with pytest.raises(KeyError):
                engine.get("nope")
            job = await engine.submit(_case(max_steps=10**6, rtol=1e-12))
            with pytest.raises(ValueError, match="cancel"):
                engine.delete(job.id)
            with pytest.raises(TimeoutError):
                await engine.wait(job.id, timeout=0.05)
            return job
        # closing interrupts the running job

    job = _run(main())
    engine = Engine(tmp_path)
    assert engine.get(job.id).status == "interrupted"
    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(_closed_submit(engine))


async def _closed_submit(engine):
    await engine.close()
    await engine.submit(_case())


def test_stale_jobs_become_interrupted(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite")
    store.add(JobRecord("old", "x", status="running"))
    store.close()
    engine = Engine(tmp_path)
    assert engine.interrupted == ["old"]
    assert engine.get("old").error.startswith("engine stopped")


def test_killed_worker_fails_and_frees_the_slot(tmp_path):
    import os
    import signal

    async def main():
        async with Engine(tmp_path, max_workers=1) as engine:
            victim = await engine.submit(_case(max_steps=10**6, rtol=1e-12))
            nxt = await engine.submit(_case())
            stream = engine.subscribe(victim.id)
            async for update in stream:
                if update.index >= 0:
                    break
            os.kill(engine._active[victim.id].process.pid, signal.SIGKILL)
            last = [u async for u in stream][-1]
            await engine.wait(nxt.id)
            return last, engine.store.get(victim.id), engine.store.get(nxt.id)

    last, victim, nxt = _run(main())
    assert last.status == "failed" and victim.status == "failed"
    assert "exited with code -9" in victim.error
    assert nxt.status == "done"


def test_concurrent_cancels_and_close_end_a_job_once(tmp_path):
    async def main():
        async with Engine(tmp_path, max_workers=1) as engine:
            job = await engine.submit(_case(max_steps=10**6, rtol=1e-12))
            queued = await engine.submit(_case())
            stream = engine.subscribe(job.id)
            await anext(stream)
            results = await asyncio.gather(
                engine.cancel(job.id), engine.cancel(job.id), engine.close()
            )
            rest = [u async for u in stream]
            return results, rest, queued

    results, rest, queued = _run(main())
    assert sum(u.terminal for u in rest) == 1 and rest[-1].status == "cancelled"
    engine = Engine(tmp_path)
    assert engine.get(queued.id).status == "interrupted"
    assert engine.get(rest[-1].job_id).status == "cancelled"


def test_start_failure_fails_the_job_and_continues(tmp_path, monkeypatch):
    async def main():
        async with Engine(tmp_path, max_workers=1) as engine:
            real = engine._ctx.Process
            calls = []

            def flaky(*args, **kwargs):
                calls.append(1)
                if len(calls) == 1:
                    raise OSError("no processes left")
                return real(*args, **kwargs)

            monkeypatch.setattr(engine._ctx, "Process", flaky)
            bad = await engine.submit(_case())
            good = await engine.submit(_case())
            return await engine.wait(bad.id), await engine.wait(good.id)

    bad, good = _run(main())
    assert bad.status == "failed" and "no processes left" in bad.error
    assert good.status == "done"
