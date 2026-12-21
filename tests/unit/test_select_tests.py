import subprocess

import pytest

from scripts import select_tests as st
from scripts.select_tests import DOCS_TEST, FAST_DIRS, MAX_FILES, select

SLOW = ("tests/physics", "tests/benchmarks", "tests/ui")


def _slow(targets: list[str]) -> list[str]:
    return [t for t in targets if t.startswith(SLOW)]


@pytest.mark.parametrize(
    "paths",
    [
        [".claude/skills/finish-feature/SKILL.md"],
        [".claude/hooks/preflight.sh", ".claude/settings.json", ".gitignore"],
        ["scripts/select_tests.py"],  # covered by this file through the import graph
    ],
)
def test_tooling_only_runs_no_solver_or_ui_suites(paths):
    sel = select(paths)
    assert not sel.full
    assert not _slow(sel.targets)


def test_claude_only_runs_nothing():
    assert select([".claude/agents/pr-reviewer.md"]).targets == []


def test_script_change_selects_its_unit_test():
    assert (
        "tests/unit/test_select_tests.py" in select(["scripts/select_tests.py"]).targets
    )


@pytest.mark.parametrize("doc", ["README.md", "CLAUDE.md"])
def test_docs_run_only_the_docs_test(doc):
    assert select([doc]).targets == [DOCS_TEST]


@pytest.mark.parametrize(
    "path",
    [
        "src/physics/lbm/kernels.py",
        "src/geometry/__init__.py",
        "src/physics/case/examples/new_case.json",
        "pyproject.toml",
        "poetry.lock",
        "tests/conftest.py",
        ".github/workflows/ci.yml",
        "some/unknown/file.txt",
    ],
)
def test_core_and_config_changes_run_full_suite(path):
    sel = select(["README.md", path])
    assert sel.full and sel.targets == ["tests"]
    assert select([path], fast=True).targets == list(FAST_DIRS)


def test_many_changes_fall_back_to_full_suite():
    paths = [f"src/ui/f{i}.py" for i in range(MAX_FILES + 1)]
    assert select(paths).full


def test_engine_change_runs_engine_and_downstream_ui_tests():
    targets = select(["src/engine/store.py"]).targets
    assert "tests/unit/test_engine_store.py" in targets
    assert "tests/ui" in targets  # ui imports engine
    assert DOCS_TEST in targets
    assert "tests/physics" not in targets
    assert not any(t.startswith("tests/benchmarks") for t in targets)
    assert "tests/unit/test_geometry.py" not in targets


def test_ui_change_does_not_run_upstream_tests():
    targets = select(["src/ui/preview.py"]).targets
    assert "tests/unit/test_ui_preview.py" in targets
    assert "tests/ui" in targets
    assert "tests/unit/test_engine_store.py" not in targets


def test_fast_drops_slow_tiers():
    sel = select(["src/ui/preview.py"], fast=True)
    assert "tests/unit/test_ui_preview.py" in sel.targets
    assert not _slow(sel.targets)


def test_cli_entry_point_strings_count_as_imports():
    # test_ui_browser starts `python -m src.ui`, which runs src/ui/__main__.py
    assert "tests/ui/test_ui_browser.py" in select(["src/ui/__main__.py"]).targets


def test_changed_test_file_runs_itself():
    assert select(["tests/unit/test_geometry.py"]).targets == [
        "tests/unit/test_geometry.py"
    ]


def test_deleted_test_file_runs_nothing():
    assert select(["tests/unit/test_gone.py"]).targets == []


def test_test_helper_selects_its_importers():
    assert select(["tests/unit/numpy_reference.py"]).targets == [
        "tests/unit/test_lbm_kernels.py"
    ]


def test_helper_without_importers_selects_its_directory():
    # tests/ui/main.py is loaded by path, not imported
    assert select(["tests/ui/main.py"]).targets == ["tests/ui"]


def test_deleted_src_file_seeds_its_directory():
    targets = select(["src/engine/gone.py"]).targets
    assert "tests/unit/test_engine_store.py" in targets


def test_benchmark_data_runs_benchmark_tests():
    assert select(["data/benchmarks/cylinder_re40.json"]).targets == [
        "tests/benchmarks"
    ]


def test_every_rule_gives_a_reason():
    sel = select([".gitignore", "README.md", "src/ui/preview.py"])
    assert len(sel.reasons) == 3


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def test_changed_paths_include_committed_staged_and_untracked(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "old.txt").write_text("a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "base")
    _git(tmp_path, "switch", "-qc", "feat/1-x")
    _git(tmp_path, "mv", "old.txt", "new.txt")
    _git(tmp_path, "commit", "-qm", "rename")
    (tmp_path / "staged.txt").write_text("b")
    _git(tmp_path, "add", "staged.txt")
    (tmp_path / "untracked.txt").write_text("c")
    paths = st.changed_paths("main", repo=tmp_path)
    assert paths == ["new.txt", "old.txt", "staged.txt", "untracked.txt"]


def test_main_prints_command(capsys):
    assert st.main(["README.md"]) == 0
    out = capsys.readouterr().out
    assert f"poetry run pytest {DOCS_TEST}" in out


def test_main_reports_no_tests(capsys):
    assert st.main([".claude/settings.json"]) == 0
    assert "no tests needed" in capsys.readouterr().out
