"""Browser smoke test: the real server, driven by headless Chromium.

Skipped when Playwright has no browser. Point ``CHROMIUM_EXECUTABLE`` at a
Chromium binary to use one that ``playwright install`` did not download.
Screenshots of each step go to ``FSI_UI_SCREENSHOTS`` if it is set.
"""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from src.ui.state import CaseDraft

sync_api = pytest.importorskip("playwright.sync_api")

TINY_RUN = {
    "max_steps": 600,
    "chunk": 50,
    "window": 200,
    "rtol": 0.5,
    "average_steps": 200,
    "sample_every": 10,
    "snapshot_every": 100,
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path):
    port = _free_port()
    env = {  # NiceGUI switches to its test mode when it sees pytest
        k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "NICEGUI"))
    }
    log = (tmp_path / "server.log").open("w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "src.ui", "--port", str(port)]
        + ["--root", str(tmp_path / "jobs")],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(url + "/jobs", timeout=1)
                break
            except OSError:
                if proc.poll() is not None:
                    pytest.fail((tmp_path / "server.log").read_text())
                time.sleep(0.1)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


@pytest.fixture
def page():
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(
                executable_path=os.environ.get("CHROMIUM_EXECUTABLE") or None
            )
        except sync_api.Error as exc:
            pytest.skip(f"no Chromium for Playwright: {exc.message.splitlines()[0]}")
        page = browser.new_page(viewport={"width": 1500, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        yield page
        browser.close()
        assert not errors


def _shot(page, name: str) -> None:
    folder = os.environ.get("FSI_UI_SCREENSHOTS")
    if folder:
        page.screenshot(path=str(Path(folder) / f"{name}.png"), full_page=True)


def test_edit_run_and_results(server, page, tmp_path):
    draft = CaseDraft.example()
    draft.data["name"] = "tiny"
    draft.data["numerics"]["cells_per_length"] = 8
    draft.data["numerics"]["run"] = TINY_RUN
    case = tmp_path / "tiny.json"
    case.write_text(draft.to_json())

    page.goto(server)
    page.set_input_files("input[type=file]", str(case))
    page.get_by_text("176 × 33 (5,808 cells)").wait_for(timeout=15_000)
    page.wait_for_function(
        "[...document.images].some(i => i.src.startsWith('data:image/png'))"
    )
    _shot(page, "1_editor")

    page.get_by_role("button", name="Run").click()
    page.wait_for_url("**/jobs/*", timeout=30_000)
    page.locator("canvas").first.wait_for(timeout=15_000)
    page.get_by_role("tab", name="Overview").wait_for(timeout=120_000)
    page.get_by_text("done", exact=True).first.wait_for()
    _shot(page, "2_done")
    page.get_by_role("tab", name="Structure").click()
    page.wait_for_timeout(1500)
    _shot(page, "3_structure")

    page.goto(server + "/jobs")
    page.get_by_text("tiny").wait_for()
    _shot(page, "4_jobs")
