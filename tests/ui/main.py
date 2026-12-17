"""NiceGUI main file for the simulated-user tests.

Reads the job root from ``FSI_UI_ROOT`` and, optionally, the case to start the
editor with from ``FSI_UI_CASE``.
"""

import os
from pathlib import Path

from nicegui import ui

from src.ui import create_app
from src.ui.state import CaseDraft

state = create_app(os.environ["FSI_UI_ROOT"])
if os.environ.get("FSI_UI_CASE"):
    state.draft = CaseDraft.load(Path(os.environ["FSI_UI_CASE"]))
ui.run(reload=False, show=False)
