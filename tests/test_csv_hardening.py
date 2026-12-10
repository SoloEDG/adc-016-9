"""Hardening checks beyond the frozen acceptance suite.

The task places no 64 KiB ceiling on a CSV logical record; the 1 MiB figure is
the streaming resident budget for the 16,000 short-record workload.  These
tests lock the default reader/CLI behaviour for a legitimately long quoted
field and the opt-in bounded ceiling plus explicit-boundary recovery.
"""
import io
import json
import os
import subprocess
import sys
import unittest

from feedback.csv_events import CSVEventReader, read_csv_events
from feedback.events import CSVSpan

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HEADER = b"id,entity,time,seen,cohort,group,score\n"
REORDERED = b"score,seen,entity,group,cohort,time,id\r\n"


class LongRecordTests(unittest.TestCase):
    def test_default_reader_accepts_long_quoted_field(self):
        field = "长" * 23333  # 69,999 UTF-8 bytes inside the quoted entity
        raw = HEADER + b'big,"' + field.encode("utf-8") + b'",10,10,east,g,0.5\n'
        errors = []
        reader = CSVEventReader(on_error=errors.append)
        events = list(reader.feed(raw))
        events.extend(reader.finish_batch())
        self.assertEqual(errors, [])
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["id"], "big")
        self.assertEqual(len(event["entity"].encode("utf-8")), 69999)
        self.assertEqual(event.source, CSVSpan(len(HEADER), len(raw)))

    def test_cli_long_first_batch_then_recovery_at_explicit_boundary(self):
        long_entity = b"x" * 70000
        first = HEADER + b'big,"' + long_entity + b'",10,10,east,g,0.5\n'
        second = REORDERED + b"0.9,11,after,g2,west,11,after\n"
        wire = first + second
        result = subprocess.run(
            [sys.executable, "-m", "feedback", "replay", "--input-format", "csv",
             "--chunk", "4096",
             "--csv-batch-bytes", str(len(first)),
             "--csv-batch-bytes", str(len(second))],
            input=wire, cwd=PROJECT_ROOT, capture_output=True, check=True)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([row["sample"] for row in rows], ["big", "after"])
        self.assertEqual(len(rows[0]["entity"]), 70000)
        self.assertEqual(rows[0]["source"],
                         {"start": len(HEADER), "end": len(first)})
        self.assertEqual(rows[1]["source"],
                         {"start": len(first) + len(REORDERED), "end": len(wire)})
        self.assertEqual(result.stderr, b"")

    def test_opt_in_small_limit_still_recovers_at_next_boundary(self):
        first = HEADER + b'big,"' + b"x" * 70000 + b'",10,10,east,g,0.5\n'
        second = REORDERED + b"0.9,11,after,g2,west,11,after\n"
        errors = []
        events = list(read_csv_events(
            io.BytesIO(first + second), 4096,
            batch_sizes=[len(first), len(second)], on_error=errors.append,
            record_limit=65536))
        self.assertEqual([event["id"] for event in events], ["after"])
        self.assertEqual(len(errors), 1)
        self.assertIn("record too long", errors[0])


if __name__ == "__main__":
    unittest.main()
