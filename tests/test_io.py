import json

from ts_ptq.io import read_jsonl, write_jsonl


def test_write_jsonl_converts_nonfinite_float(tmp_path):
    path = tmp_path / "records.jsonl"
    write_jsonl(path, [{"value": float("nan")}, {"value": float("inf")}])
    rows = list(read_jsonl(path))
    assert rows == [{"value": None}, {"value": None}]


def test_read_jsonl_reports_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"ok": true}\nnot-json\n', encoding="utf-8")
    try:
        list(read_jsonl(path))
    except ValueError as exc:
        assert "bad.jsonl:2" in str(exc)
    else:
        raise AssertionError("expected invalid JSONL to raise")


def test_read_jsonl_can_skip_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"ok": true}\nnot-json\n{"ok": false}\n', encoding="utf-8")
    rows = list(read_jsonl(path, skip_bad_lines=True))
    assert rows == [{"ok": True}, {"ok": False}]
