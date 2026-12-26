import json
import tempfile
import unittest
from pathlib import Path

import load


def record(index=0, text="hello", **labels):
    annotation = dict.fromkeys(load.FAILURE_MODES, 0)
    annotation.update({code.replace("_", ".")[1:]: v for code, v in labels.items()})
    return {
        "trace_id": index,
        "trace": {"key": "ChatDev", "index": index, "trajectory": text},
        "mast_annotation": annotation,
    }


def unannotated(index):
    rec = record(index)
    rec["mast_annotation"] = dict.fromkeys(load.FAILURE_MODES)
    return rec


class ConvertTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = self.dir / "traces.jsonl"

    def convert(self, records):
        source = self.dir / "source.json"
        source.write_text(json.dumps(records), encoding="utf-8")
        return load.convert(source, self.out)

    def rows(self):
        return [json.loads(x) for x in self.out.read_text(encoding="utf-8").split("\n") if x]

    def assert_rejected(self, records, message):
        self.out.write_text("previous", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, message):
            self.convert(records)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "previous")

    def test_writes_id_text_and_positive_labels(self):
        self.convert([record(0, "línea\n\u2028x", _1_3=1, _3_2=1), record(1)])
        self.assertEqual(
            self.rows(),
            [
                {"id": "ChatDev:0", "text": "línea\n\u2028x", "labels": ["1.3", "3.2"]},
                {"id": "ChatDev:1", "text": "hello", "labels": []},
            ],
        )

    def test_skips_and_returns_unannotated_ids(self):
        skipped = self.convert([record(0), unannotated(1), record(2)])
        self.assertEqual(skipped, ["ChatDev:1"])
        self.assertEqual([r["id"] for r in self.rows()], ["ChatDev:0", "ChatDev:2"])

    def test_rejects_partially_null_annotation(self):
        self.assert_rejected([record(0, _1_1=None)], "ChatDev:0.*annotation")

    def test_rejects_non_binary_label(self):
        for bad in (2, "1", True):
            with self.subTest(bad=bad):
                self.assert_rejected([record(0, _1_1=bad)], "ChatDev:0.*annotation")

    def test_rejects_unknown_failure_mode(self):
        self.assert_rejected([record(0, _9_9=1)], "ChatDev:0.*modes")

    def test_rejects_missing_or_blank_text(self):
        for bad in (None, "  "):
            with self.subTest(bad=bad):
                self.assert_rejected([record(0, bad)], "ChatDev:0.*trajectory")

    def test_rejects_duplicate_id(self):
        self.assert_rejected([record(0), record(0)], "ChatDev:0.*duplicate")


if __name__ == "__main__":
    unittest.main()
