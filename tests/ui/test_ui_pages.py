"""Simulated-user tests of the editor, jobs and job pages."""

import asyncio
import json
from pathlib import Path

import pytest
import pytest_asyncio
from nicegui import ui
from nicegui.testing import User, user_simulation

from src.ui.state import CaseDraft

pytestmark = pytest.mark.asyncio

MAIN = Path(__file__).with_name("main.py")
TINY_RUN = {
    "max_steps": 600,
    "chunk": 50,
    "window": 200,
    "rtol": 0.5,
    "average_steps": 200,
    "sample_every": 10,
    "snapshot_every": 100,
}


@pytest.fixture
def tiny_case(tmp_path: Path) -> Path:
    draft = CaseDraft.example()
    draft.data["name"] = "tiny"
    draft.data["numerics"]["cells_per_length"] = 8
    draft.data["numerics"]["run"] = TINY_RUN
    path = tmp_path / "tiny.json"
    path.write_text(draft.to_json())
    return path


@pytest_asyncio.fixture
async def user(tmp_path, tiny_case, monkeypatch):
    monkeypatch.setenv("FSI_UI_ROOT", str(tmp_path / "jobs"))
    monkeypatch.setenv("FSI_UI_CASE", str(tiny_case))
    async with user_simulation(main_file=MAIN) as user:
        yield user


def _one(user: User, marker: str):
    (element,) = user.find(marker=marker).elements
    return element


async def _eventually(check, timeout: float = 60.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while True:
        try:
            if check():
                return
        except AssertionError, ValueError:  # element not there (yet)
            pass
        if loop.time() > end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.1)


async def test_editor_shows_summary_and_preview(user: User):
    await user.open("/")
    await user.should_see("Lattice")
    await user.should_see("176 × 33 (5,808 cells)")
    await _eventually(lambda: _one(user, "preview").source.startswith("data:image/png"))
    assert _one(user, "run").enabled


async def test_editing_updates_summary(user: User):
    await user.open("/")
    _one(user, "domain-length").value = 0.11
    await user.should_see("88 × 33 (2,904 cells)", retries=20)


async def test_invalid_value_disables_run(user: User):
    await user.open("/")
    _one(user, "domain-length").value = 0.01
    await user.should_see(marker="error", retries=20)
    assert not _one(user, "run").enabled
    _one(user, "domain-length").value = 0.22
    await user.should_not_see(marker="error", retries=20)
    assert _one(user, "run").enabled


async def test_re_override_shows_badge(user: User):
    await user.open("/")
    await user.should_see("About Re override")
    await user.should_not_see(marker="re-override")
    _one(user, "numerics-re_override").value = 50
    await user.should_see(marker="re-override", retries=20)


async def test_add_body_adds_card(user: User):
    await user.open("/")
    user.find(marker="add-Ellipse").click()
    await user.should_see(marker="body-1")
    assert _one(user, "body-1-name").value == "ellipse"


async def test_run_live_and_results(user: User, tmp_path: Path):
    await user.open("/")
    user.find(marker="run").click()
    await _eventually(lambda: user.find(marker="job-info").elements)
    await user.should_see(marker="chart")
    await _eventually(lambda: user.find(marker="overview").elements)
    await _eventually(lambda: _one(user, "overview").source.startswith("data:"))
    await user.should_see(marker="status-done")
    assert len(_one(user, "chart").options["series"]) == 2
    # following a job must not change the engine's own live history
    (live_file,) = (tmp_path / "jobs").glob("*/live.json")
    live = json.loads(live_file.read_text())
    events = list(zip(live["steps"], live["phases"], strict=True))
    assert len(events) == len(set(events))

    await user.open("/jobs")
    await user.should_see("tiny")
    await user.should_see(marker="status-done")
    links = user.find(ui.link).elements
    links = [e for e in links if e.props["href"].startswith("/jobs/")]
    assert len(links) == 1
