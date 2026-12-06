"""The robot archive's CSVs are valid CSV (2026-12-06).

Before this, `_write_csv` joined fields with bare commas, so a text field holding a
comma, a double quote or a line break (an event with free text, e.g. a language
model's answer or a stop reason) shifted every later column of its row. The JSONL
files were never affected; only the derived CSVs were.

Run:  python -m pytest tests/test_robot_ingest_csv.py     (or) python tests/test_robot_ingest_csv.py
"""
import csv
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from weed_optimizer_framework.tools import robot_ingest as ri  # noqa: E402

TRICKY = [
    "plain",
    "with, comma",
    'with "quotes", and comma',
    "two\nlines",
    "carriage\rreturn",
    "",
]


def _read(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def test_write_csv_round_trips_text_fields():
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "t.csv"
        rows = [[1796174969.428, t, 3, True, None] for t in TRICKY]
        ri._write_csv(p, ["timestamp", "text", "n", "flag", "missing"], rows)
        got = _read(p)
        assert got[0] == ["timestamp", "text", "n", "flag", "missing"]
        assert len(got) == 1 + len(TRICKY)
        for row, t in zip(got[1:], TRICKY):
            assert row == ["1796174969.428", t, "3", "True", ""], row


def test_plain_rows_unchanged():
    # numbers and plain words are written exactly as before the fix
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "t.csv"
        ri._write_csv(p, ["timestamp", "x", "mode"], [[1786829160.35, 0.1, "walk"]])
        assert p.read_text() == "timestamp,x,mode\n1786829160.35,0.1,walk\n"


def test_generic_source_keeps_columns_aligned():
    # an events source with free text, a nested field (JSONL only) and a new column
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        events = [
            {"ts": 1.0, "data": {"event": "gemma_answer", "text": "turn left, then stop", "mode": "auto"}},
            {"ts": 2.0, "data": {"event": "follow_stopped", "reason": 'gap > 2.5 m, "lost"', "source": "follow",
                                 "detail": {"nested": [1, 2]}}},
            {"ts": 3.0, "data": {"event": "deadman", "source": "manual"}},
        ]
        with open(d / "events.jsonl", "w") as f:
            for r in events:
                f.write(json.dumps(r) + "\n")
        ri._materialize({"dir": str(d), "counts": {"events": 3}})
        got = _read(d / "events.csv")
        header = got[0]
        assert header == ["timestamp", "event", "mode", "reason", "source", "text"]
        assert "detail" not in header                      # nested values stay in the JSONL
        rows = [dict(zip(header, r)) for r in got[1:]]
        assert all(len(r) == len(header) for r in got[1:])
        assert rows[0]["text"] == "turn left, then stop" and rows[0]["mode"] == "auto"
        assert rows[1]["reason"] == 'gap > 2.5 m, "lost"' and rows[1]["source"] == "follow"
        assert rows[2]["source"] == "manual" and rows[2]["reason"] == ""


if __name__ == "__main__":
    test_write_csv_round_trips_text_fields()
    test_plain_rows_unchanged()
    test_generic_source_keeps_columns_aligned()
    print("ok: 3 tests")
