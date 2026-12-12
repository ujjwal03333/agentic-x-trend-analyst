import json

from tests.conftest import SAMPLE
from x_trend_analyst.cli import main


def test_plan_command_prints_every_step(capsys):
    assert main(["plan"]) == 0
    out = capsys.readouterr().out
    assert "filter_spam" in out and "write_report" in out


def test_run_command_offline_writes_outputs(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    code = main(["run", "--input", str(SAMPLE), "--max-posts", "3000", "--out", str(tmp_path)])
    assert code == 0
    assert "offline mock" in capsys.readouterr().out
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["llm_is_mock"] is True and report["run"]["loaded"] == 3000


def test_run_with_x_api_but_no_token_fails_cleanly(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    assert main(["run", "--source", "x-api", "--out", str(tmp_path)]) == 2
    assert "X_BEARER_TOKEN" in capsys.readouterr().err


def test_eval_sentiment_command(tmp_path, capsys):
    out = tmp_path / "m.json"
    assert main(["eval-sentiment", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["n"] > 2000
