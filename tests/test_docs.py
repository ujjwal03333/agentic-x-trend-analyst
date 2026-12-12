"""Keep the README honest: the headline numbers must match the committed run."""

import json

from tests.conftest import ROOT


def test_readme_numbers_match_committed_report():
    report = json.loads((ROOT / "reports" / "report.json").read_text())
    validation = json.loads((ROOT / "reports" / "sentiment_validation.json").read_text())
    readme = (ROOT / "README.md").read_text()
    run = report["run"]
    expected = [
        f"{run['loaded']:,}",
        f"{run['kept']:,}",
        f"{run['kept_pct']}%",
        f"{report['spikes'][0]['posts']}",
        f"{report['spikes'][0]['baseline_median']}",
        f"{report['sentiment']['overall']['bullish']['pct']}%",
        f"{report['sentiment']['overall']['bearish']['pct']}%",
        f"{report['accounts']['top10_share_pct']}%",
        f"{validation['accuracy']}",
        f"{validation['macro_f1']}",
        *[f"{report['drops_by_tool'][t]:,}" for t in ("relevance", "spam", "bot", "duplicate")],
    ]
    missing = [e for e in expected if e not in readme]
    assert not missing, f"README is out of date; missing {missing}"


def test_study_guide_and_readme_reference_existing_files():
    for name in ("README.md", "STUDY_GUIDE.md"):
        text = (ROOT / name).read_text()
        for path in ("reports/report.md", "reports/volume_sentiment.png", "data/README.md"):
            if path in text:
                assert (ROOT / path).exists(), path


def test_readme_labels_mock_output_and_states_data_license():
    readme = (ROOT / "README.md").read_text()
    assert "mock" in readme.lower() and "Apache-2.0" in readme and "MIT" in readme
    assert "I reviewed" not in readme
