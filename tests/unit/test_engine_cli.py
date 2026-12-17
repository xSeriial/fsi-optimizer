import json

from test_engine import CASE

from src.engine.__main__ import main


def test_cli_run_list_show_delete(tmp_path, capsys):
    case = tmp_path / "case.json"
    case.write_text(json.dumps(CASE))
    root = tmp_path / "jobs"
    live = tmp_path / "live.png"
    assert main(["--root", str(root), "run", str(case), "--live", str(live)]) == 0
    out = capsys.readouterr().out
    assert "[running] spin_up" in out and "[done]" in out and live.exists()
    job_id = out.split()[1]
    assert main(["--root", str(root), "list"]) == 0
    assert job_id in capsys.readouterr().out
    assert main(["--root", str(root), "show", job_id]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "done"
    assert main(["--root", str(root), "show", "nope"]) == 2
    assert main(["--root", str(root), "delete", job_id]) == 0
    assert main(["--root", str(root), "delete", job_id]) == 2


def test_cli_rejects_invalid_case(tmp_path, capsys):
    bad = dict(CASE, numerics={"cells_per_length": -1})
    case = tmp_path / "case.json"
    case.write_text(json.dumps(bad))
    assert main(["--root", str(tmp_path / "jobs"), "run", str(case)]) == 2
    assert "invalid case" in capsys.readouterr().err
