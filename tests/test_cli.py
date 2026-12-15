"""CLI: old option names stay as aliases, ids from the new schema work."""

from typer.testing import CliRunner

from samesame.cli import app


def invoke(*args):
    return CliRunner().invoke(app, list(args))


def test_cli_day_alias(small_data):
    res = invoke("eval", "--day", "2", "--data", str(small_data), "--matchers", "exact")
    assert res.exit_code == 0, res.output
    assert "Batch 2" in res.output


def test_cli_batch_option(small_data):
    res = invoke("eval", "--batch", "5", "--data", str(small_data), "--matchers", "exact")
    assert res.exit_code == 0, res.output
    assert "Batch 5" in res.output


def test_generate_lists_batches_and_removes_old_files(tmp_path):
    (tmp_path / "master.jsonl").write_text("")
    (tmp_path / "day_02.jsonl").write_text("")
    res = invoke("generate", "--data", str(tmp_path), "--students", "40", "--days", "3")
    assert res.exit_code == 0, res.output
    assert "registry.jsonl" in res.output and "batch_02.jsonl" in res.output and "legacy_sis" in res.output
    assert not (tmp_path / "master.jsonl").exists() and not (tmp_path / "day_02.jsonl").exists()


def test_explain_incoming_and_registry_ids(small_data):
    res = invoke("explain", "b2-0001", "--data", str(small_data))
    assert res.exit_code == 0, res.output
    assert "program" in res.output
    res = invoke("explain", "r-0001", "--data", str(small_data))
    assert res.exit_code == 0, res.output


def test_explain_rejects_unknown_id(small_data):
    assert invoke("explain", "zz-1", "--data", str(small_data)).exit_code == 1


def _fs_decisions(small_data, batch):
    from samesame.generator import load_batch
    from samesame.matchers import make_matcher
    registry, rows = load_batch(small_data, batch)
    return make_matcher("fs", small_data).match(registry, rows)


def test_explain_fs_verdict_uses_the_margin(small_data):
    """A row fs sends to review because the runner-up is too close (twins) must not read 'link'."""
    for batch in (2, 5):
        close = [d for d in _fs_decisions(small_data, batch) if "too close to runner-up" in d.reason]
        if close:
            break
    assert close, "no too-close row in the small data"
    res = invoke("explain", close[0].record_id, "--data", str(small_data))
    assert res.exit_code == 0, res.output
    assert "Fellegi-Sunter alone would say: review" in res.output


def test_explain_says_why_a_score_is_capped(small_data):
    capped = [d for d in _fs_decisions(small_data, 5) if "generation guard" in d.reason]
    assert capped, "no guard-capped row in batch 5"
    res = invoke("explain", capped[0].record_id, "--data", str(small_data))
    assert res.exit_code == 0, res.output
    assert "generation guard" in res.output.split("5. gray zone")[0]
