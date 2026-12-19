"""Keeps README.md and CLAUDE.md in step with the code.

The docs are short on purpose; these tests check the facts they do state:
CLI commands and flags, the example case JSON, schema versions, and every
path, module and symbol they name. A rename that forgets the docs fails here.
"""

import importlib
import importlib.util
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from src.physics.case import CASE_SCHEMA_VERSION, CaseSpec
from src.physics.coupling.result import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[2]
DOCS = {name: (ROOT / name).read_text() for name in ("README.md", "CLAUDE.md")}
SRC_TEXT = "\n".join(p.read_text() for p in (ROOT / "src").rglob("*.py"))
HELP_TIMEOUT_S = 120

# `python -m src.x.y <args>` up to the end of the code span, a comment or the line
COMMAND = re.compile(r"python -m (src(?:\.\w+)+)([^`#\n]*)")
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z-]*")
SUBCOMMANDS = re.compile(r"^\s*([a-z]+(?:\|[a-z]+)*)(?=\s|$)")


def _commands() -> list[tuple[str, list[str], list[str]]]:
    """Collects (module, subcommands, flags) for each README command."""
    found = []
    for module, args in COMMAND.findall(DOCS["README.md"]):
        sub = SUBCOMMANDS.match(args)
        found.append(
            (module, sub.group(1).split("|") if sub else [], FLAG.findall(args))
        )
    return found


def _code_spans() -> list[tuple[str, str, str]]:
    """Returns every inline code span of both docs as (doc, line, span)."""
    return [
        (name, line, span)
        for name, text in DOCS.items()
        for line in text.splitlines()
        for span in re.findall(r"(?<!`)`([^`\n]+)`(?!`)", line)
    ]


COMMANDS = _commands()
SPANS = _code_spans()


def _entry_point(module: str) -> Path | None:
    """Returns the file ``python -m module`` runs, or None if there is none."""
    spec = importlib.util.find_spec(module)
    if spec is None or spec.origin is None:
        return None
    origin = Path(spec.origin)
    if origin.name == "__init__.py":
        origin = origin.with_name("__main__.py")
    return origin if origin.is_file() else None


def _has_argparse(module: str) -> bool:
    """Tells whether ``--help`` is safe: the entry point builds and parses args."""
    text = _entry_point(module).read_text()
    return "ArgumentParser(" in text and "parse_args" in text


def _help(argv: tuple[str, ...]) -> subprocess.CompletedProcess:
    """Runs ``python -m <argv> --help`` from the repo root, with a timeout."""
    cmd = [sys.executable, "-m", *argv, "--help"]
    try:
        return subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, timeout=HELP_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            cmd, -1, "", f"timed out after {HELP_TIMEOUT_S} s"
        )


@pytest.fixture(scope="module")
def helps() -> dict[tuple[str, ...], subprocess.CompletedProcess]:
    """``--help`` output of every README command, run in parallel (imports are slow)."""
    argvs = {
        (module, *([sub] if sub else []))
        for module, subs, _ in COMMANDS
        if _entry_point(module) and _has_argparse(module)
        for sub in subs or [None]
    }
    with ThreadPoolExecutor() as pool:
        return dict(zip(argvs, pool.map(_help, argvs), strict=True))


@pytest.mark.parametrize(
    ("module", "subcommands", "flags"),
    COMMANDS,
    ids=[" ".join([m, "|".join(s), *f]) for m, s, f in COMMANDS],
)
def test_readme_command_and_flags_exist(helps, module, subcommands, flags):
    assert _entry_point(module), f"README runs {module}, which has no entry point"
    if not _has_argparse(module):
        assert not flags, f"{module} takes no arguments but README passes {flags}"
        return
    texts = []
    for sub in subcommands or [None]:
        argv = (module, *([sub] if sub else []))
        out = helps[argv]
        assert out.returncode == 0, f"{' '.join(argv)} --help failed:\n{out.stderr}"
        texts.append(out.stdout)
    for flag in flags:
        exact = rf"(?<![\w-]){re.escape(flag)}(?![\w-])"
        assert any(re.search(exact, t) for t in texts), f"{module}: unknown {flag}"


def _excerpt_mismatches(part: object, whole: object, at: str = "") -> list[str]:
    """Lists where ``part`` (a trimmed copy) differs from ``whole``."""
    if isinstance(part, dict) and isinstance(whole, dict):
        return [
            m
            for k, v in part.items()
            for m in (
                _excerpt_mismatches(v, whole[k], f"{at}.{k}")
                if k in whole
                else [f"{at}.{k} missing in example"]
            )
        ]
    if isinstance(part, list) and isinstance(whole, list) and len(part) == len(whole):
        return [
            m
            for i, (p, w) in enumerate(zip(part, whole, strict=True))
            for m in _excerpt_mismatches(p, w, f"{at}[{i}]")
        ]
    return [] if part == whole else [f"{at}: README {part!r} != example {whole!r}"]


def test_readme_case_json_is_an_excerpt_of_an_example():
    match = re.search(r"```json\n(.*?)```", DOCS["README.md"], re.S)
    assert match, "README has no ```json case example"
    CaseSpec.from_json(match.group(1))  # valid on its own
    shown = json.loads(match.group(1))
    example = ROOT / "src/physics/case/examples" / f"{shown['name']}.json"
    assert example.is_file(), f"README case {shown['name']!r} has no example file"
    assert not _excerpt_mismatches(shown, json.loads(example.read_text()))


@pytest.mark.parametrize(
    ("pattern", "version"),
    [
        (r"Case file \(schema v(\d+)", CASE_SCHEMA_VERSION),
        (r"`CouplingResult` \(schema v(\d+)\)", SCHEMA_VERSION),
    ],
)
def test_readme_schema_versions(pattern, version):
    match = re.search(pattern, DOCS["README.md"])
    assert match, f"README no longer states a version matching {pattern!r}"
    assert int(match.group(1)) == version


def _is_path(line: str, span: str) -> bool:
    return (
        # bare names like `summary.json` are result files, not repo paths
        ("/" in span or span.endswith((".py", ".md")))
        and " " not in span
        and not re.search(r"[<>{}|:=]", span)
        and not span.startswith(("http", "-", "/"))  # `/skill` commands
        and not re.fullmatch(r"\.\w+", span)  # bare extensions like `.py`
        # runtime output lives in git-ignored data/jobs and data/cases
        and not re.search(r"data/(jobs|cases)", line)
    )


@pytest.mark.parametrize(
    ("doc", "span"),
    sorted({(d, s) for d, line, s in SPANS if _is_path(line, s)}),
    ids=str,
)
def test_named_paths_exist(doc, span):
    if (ROOT / span.rstrip("/")).exists() or list(ROOT.glob(span)):
        return
    # CLAUDE.md uses paths relative to src/, e.g. `physics/fem/units.py`, `fem/`
    tail = "/" + span.rstrip("/")
    hits = [p for p in (ROOT / "src").rglob("*") if p.as_posix().endswith(tail)]
    assert hits, f"{doc} names {span!r}, which does not exist"


def _resolve(dotted: str) -> object:
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ModuleNotFoundError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ModuleNotFoundError(dotted)


@pytest.mark.parametrize(
    ("doc", "span"),
    sorted({(d, s) for d, _, s in SPANS if re.fullmatch(r"src(\.\w+)+", s)}),
    ids=str,
)
def test_named_modules_import(doc, span):
    _resolve(span)


# CamelCase classes, NACA4-style names, CONSTANTS and `function()` calls
SYMBOL = re.compile(
    r"[A-Z][a-z]+[A-Za-z0-9]*|[A-Z]{2,}[0-9]+|[A-Z][A-Z0-9]*_[A-Z0-9_]+|\w+\(\)"
)


@pytest.mark.parametrize(
    ("doc", "span"),
    sorted({(d, s) for d, _, s in SPANS if SYMBOL.fullmatch(s)}),
    ids=str,
)
def test_named_symbols_are_defined(doc, span):
    name = span.removesuffix("()")
    defined = rf"^\s*(class|def)\s+{name}\b|^{name}\s*[:=]"
    assert re.search(defined, SRC_TEXT, re.M), f"{doc} names undefined {span}"
