"""provenance_writer: the sidecar starts with the code state and keeps the caller's key order."""

import json

from rec_forecasting_benchmark.benchmark.run import provenance_writer


def test_sidecar_starts_with_code_state_and_keeps_field_order(tmp_path):
    path = tmp_path / "evaluation_provenance.json"
    returned = provenance_writer.write_sidecar(path, argv=["--a"], zeta=1, alpha=None)
    text = path.read_text()
    assert text.endswith("}\n")
    assert list(json.loads(text)) == ["git_commit", "git_dirty", "argv", "zeta", "alpha"]
    assert json.loads(text) == returned
    assert text == json.dumps(returned, indent=2) + "\n"


def test_code_state_reports_commit_and_dirty_flag():
    state = provenance_writer.code_state()
    assert set(state) == {"git_commit", "git_dirty"}
    assert state["git_commit"] is None or len(state["git_commit"]) == 40
