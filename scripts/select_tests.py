"""Pick the pytest targets a change needs, from the diff against the base branch.

Used by the ``/atomic-commit`` and ``/finish-feature`` skills so a change runs
only the tests it can affect. CI still runs the full suite.

Rules, first match per changed path:

* ``.claude/**``, ``.gitignore``: no tests.
* ``README.md``, ``CLAUDE.md``: ``tests/unit/test_docs.py``.
* ``src/geometry/**``, ``src/physics/**``, ``pyproject.toml``, ``poetry.lock``,
  any ``conftest.py``, ``.github/**``: the full suite.
* other ``src/**``, ``scripts/**``: every test file that imports the changed
  file, directly or through other modules (an ``ast`` import graph of ``src``,
  ``tests`` and ``scripts``; ``"src.x"`` strings in tests, as in
  ``python -m src.x``, count as imports); for ``src/**`` also
  ``tests/unit/test_docs.py``, which checks names the docs use.
* ``tests/**/test_*.py``: that file. Other files in ``tests/``: the test files
  importing them, or their whole directory if none does.
* ``data/benchmarks/**``: ``tests/benchmarks``.
* anything else, or more than ``MAX_FILES`` changed paths: the full suite.

``--fast`` keeps only the fast tiers (``tests/unit``, ``tests/physics``).

Usage::

    poetry run python -m scripts.select_tests [--base REF] [--fast] [--run] [PATH ...]
"""

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAX_FILES = 30
DOCS_TEST = "tests/unit/test_docs.py"
FAST_DIRS = ("tests/unit", "tests/physics")
FULL_FILES = {"pyproject.toml", "poetry.lock"}
FULL_PREFIXES = ("src/geometry/", "src/physics/", ".github/")
NO_TEST_FILES = {".gitignore"}
NO_TEST_PREFIXES = (".claude/",)
DOC_FILES = {"README.md", "CLAUDE.md"}
GRAPH_DIRS = ("src", "tests", "scripts")
MODULE_STRING = re.compile(r"[\"'](src(?:\.\w+)+)[\"']")


@dataclass
class Selection:
    """The tests a change needs.

    Attributes:
        targets: pytest path arguments, relative to the repo root. Empty when no
            tests are needed.
        reasons: one line per decision, for the user and the PR body.
        full: True when the whole suite (or, with ``fast``, the fast tiers) runs.
    """

    targets: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    full: bool = False


def _git(*args: str, repo: Path = REPO) -> str:
    """Runs git in ``repo`` and returns its stdout.

    Args:
        *args: git arguments.
        repo: repository root.

    Returns:
        The command's stdout.

    Raises:
        subprocess.CalledProcessError: If git fails.
    """
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout


def default_base(repo: Path = REPO) -> str:
    """Returns ``origin/develop`` if it exists, otherwise ``origin/main``.

    Args:
        repo: repository root.

    Returns:
        The base branch ref.
    """
    try:
        _git("rev-parse", "--verify", "--quiet", "origin/develop", repo=repo)
        return "origin/develop"
    except subprocess.CalledProcessError:
        return "origin/main"


def changed_paths(base: str, repo: Path = REPO) -> list[str]:
    """Lists paths changed since the merge base with ``base``.

    Includes committed, staged, unstaged and untracked changes; a rename lists
    both the old and the new path.

    Args:
        base: base branch ref, e.g. ``origin/main``.
        repo: repository root.

    Returns:
        Sorted repo-relative paths.
    """
    merge_base = _git("merge-base", "HEAD", base, repo=repo).strip()
    diff = _git("diff", "--name-only", "--no-renames", merge_base, repo=repo)
    untracked = _git("ls-files", "--others", "--exclude-standard", repo=repo)
    return sorted({p for p in (diff + untracked).splitlines() if p})


def _module_name(path: Path, repo: Path) -> str:
    """Returns the dotted module name of a ``.py`` file under ``repo``."""
    parts = path.relative_to(repo).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _module_files(module: str, repo: Path) -> set[Path]:
    """Returns the files that importing ``module`` runs.

    That is the module's own file plus the ``__init__.py`` of every parent
    package. Unknown modules give an empty set.
    """
    parts = module.split(".")
    files: set[Path] = set()
    for i in range(1, len(parts) + 1):
        base = repo.joinpath(*parts[:i])
        for candidate in (base / "__init__.py", base.with_suffix(".py")):
            if candidate.is_file():
                files.add(candidate)
    return files


def _imports(path: Path, repo: Path) -> set[Path]:
    """Returns the repo files that ``path`` imports, directly.

    Args:
        path: a ``.py`` file in one of ``GRAPH_DIRS``.
        repo: repository root.

    Returns:
        Files of imported modules under ``GRAPH_DIRS``. In test files,
        ``"src.x"`` string literals add ``src.x`` and its ``__main__.py``.
    """
    text = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    package = _module_name(path, repo)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join([*anchor, node.module] if node.module else anchor)
            else:
                base = node.module or ""
            modules.add(base)
            modules.update(f"{base}.{alias.name}" for alias in node.names)
    files: set[Path] = set()
    if path.relative_to(repo).parts[0] == "tests":
        for module in MODULE_STRING.findall(text):
            modules.add(module)
            main = repo.joinpath(*module.split("."), "__main__.py")
            if main.is_file():
                files.add(main)
    for module in modules:
        if module.split(".")[0] in GRAPH_DIRS:
            files |= _module_files(module, repo)
    files.discard(path)
    return files


def _importers(repo: Path) -> dict[Path, set[Path]]:
    """Builds the reverse import graph of ``src``, ``tests`` and ``scripts``.

    Args:
        repo: repository root.

    Returns:
        For each file, the files that import it directly.
    """
    reverse: dict[Path, set[Path]] = {}
    for top in GRAPH_DIRS:
        for path in (repo / top).rglob("*.py"):
            for imported in _imports(path, repo):
                reverse.setdefault(imported, set()).add(path)
    return reverse


def _dependents(seeds: set[Path], reverse: dict[Path, set[Path]]) -> set[Path]:
    """Returns ``seeds`` plus every file that imports one of them, transitively."""
    seen, todo = set(seeds), list(seeds)
    while todo:
        for importer in reverse.get(todo.pop(), ()):
            if importer not in seen:
                seen.add(importer)
                todo.append(importer)
    return seen


def _seed_files(rel: str, repo: Path) -> set[Path]:
    """Returns the ``.py`` files whose dependents a changed path affects.

    An existing ``.py`` file is its own seed. A deleted file or a data file
    seeds the ``.py`` files of its directory, or of the nearest parent that has
    any.
    """
    path = repo / rel
    if path.suffix == ".py" and path.is_file():
        return {path}
    directory = path.parent
    while directory != repo:
        seeds = set(directory.glob("*.py"))
        if seeds:
            return seeds
        directory = directory.parent
    return set()


def _is_test_file(path: Path) -> bool:
    """Returns True for pytest test modules (``test_*.py``)."""
    return path.name.startswith("test_") and path.suffix == ".py"


def _collapse(targets: set[str], repo: Path) -> list[str]:
    """Replaces a directory's test files by the directory once all are selected."""
    out = set(targets)
    for directory in {str(Path(t).parent) for t in targets if t.endswith(".py")}:
        tests = {str(p.relative_to(repo)) for p in (repo / directory).glob("test_*.py")}
        if tests and tests <= out:
            out = (out - tests) | {directory}
    return sorted(out)


def _full(fast: bool, reason: str) -> Selection:
    """Returns the full-suite selection (fast tiers only with ``fast``)."""
    targets = list(FAST_DIRS) if fast else ["tests"]
    return Selection(targets=targets, reasons=[reason], full=True)


def select(paths: list[str], fast: bool = False, repo: Path = REPO) -> Selection:
    """Picks the pytest targets for a set of changed paths.

    Args:
        paths: changed repo-relative paths.
        fast: keep only the fast tiers (``tests/unit``, ``tests/physics``).
        repo: repository root.

    Returns:
        The selection, with a reason per decision.
    """
    if len(paths) > MAX_FILES:
        return _full(fast, f"{len(paths)} paths changed (> {MAX_FILES}): full suite")
    reverse: dict[Path, set[Path]] | None = None
    targets: set[str] = set()
    reasons: list[str] = []
    for rel in paths:
        name = Path(rel).name
        if rel in FULL_FILES or name == "conftest.py" or rel.startswith(FULL_PREFIXES):
            return _full(fast, f"{rel}: affects every test, full suite")
        if rel in NO_TEST_FILES or rel.startswith(NO_TEST_PREFIXES):
            reasons.append(f"{rel}: no tests")
        elif rel in DOC_FILES:
            targets.add(DOCS_TEST)
            reasons.append(f"{rel}: {DOCS_TEST}")
        elif rel.startswith("data/benchmarks/"):
            targets.add("tests/benchmarks")
            reasons.append(f"{rel}: tests/benchmarks")
        elif rel.startswith("tests/") and _is_test_file(Path(rel)):
            if (repo / rel).is_file():
                targets.add(rel)
            reasons.append(f"{rel}: itself")
        elif rel.startswith(tuple(f"{d}/" for d in GRAPH_DIRS)):
            if reverse is None:
                reverse = _importers(repo)
            seeds = _seed_files(rel, repo)
            tests = {
                str(p.relative_to(repo))
                for p in _dependents(seeds, reverse)
                if _is_test_file(p) and p.relative_to(repo).parts[0] == "tests"
            }
            if rel.startswith("src/"):
                tests.add(DOCS_TEST)
            elif not tests and rel.startswith("tests/"):
                tests = {str(Path(rel).parent)}
            targets |= tests
            reasons.append(f"{rel}: {len(tests)} dependent test target(s)")
        else:
            return _full(fast, f"{rel}: unknown path, full suite")
    if fast:
        kept = {t for t in targets if t.startswith(FAST_DIRS)}
        if kept != targets:
            reasons.append("--fast: dropped targets outside tests/unit, tests/physics")
        targets = kept
    return Selection(targets=_collapse(targets, repo), reasons=reasons)


def main(argv: list[str] | None = None) -> int:
    """Prints (or runs) the pytest targets for the current change.

    Args:
        argv: command-line arguments; ``sys.argv[1:]`` when None.

    Returns:
        0, or pytest's exit code with ``--run``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="changed paths (default: git diff)")
    parser.add_argument("--base", help="base ref (default: origin/develop or main)")
    parser.add_argument("--fast", action="store_true", help="unit and physics only")
    parser.add_argument("--run", action="store_true", help="run pytest on them")
    args = parser.parse_args(argv)

    base = args.base or default_base()
    paths = args.paths or changed_paths(base)
    selection = select(paths, fast=args.fast)
    print(
        f"# {len(paths)} changed path(s) vs {base}"
        + (", fast tiers" if args.fast else "")
    )
    for reason in selection.reasons:
        print(f"#   {reason}")
    if not selection.targets:
        print("# no tests needed")
        return 0
    print("poetry run pytest " + " ".join(selection.targets))
    if not args.run:
        return 0
    sys.stdout.flush()
    return subprocess.run(
        [sys.executable, "-m", "pytest", *selection.targets], cwd=REPO
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
