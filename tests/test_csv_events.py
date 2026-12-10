import csv
import io
from itertools import chain
import json
import random
import subprocess
import sys
import tempfile
import tracemalloc
import unittest

from feedback.csv_events import CSVEventReader, read_csv_events
from feedback.events import CSVSpan
from feedback.replay import Replay
from feedback.training import Model, train_step
from feedback.workload import example


HEADER = b"id,entity,time,seen,cohort,group,score\n"
REORDERED = b"score,seen,entity,group,cohort,time,id\r\n"


def parse_batches(batches, split):
    errors = []
    reader = CSVEventReader(on_error=errors.append)
    events = []
    for batch in batches:
        for chunk in split(batch):
            events.extend(reader.feed(chunk))
        events.extend(reader.finish_batch())
    return [(dict(event), event.source) for event in events], errors


class CSVReaderTests(unittest.TestCase):
    def test_all_single_cuts_and_byte_chunks_match_bulk_csv(self):
        batches = [
            [HEADER, 'a,"上海\r\n二号",1,2,,"g,""甲""",0.5\r\n'.encode(),
             b'b,,2,3,c,raw"quote,0.75\r', b'c,plain,3,4,c,,0.25\n'],
            [REORDERED, '0.8,5,"首\n尾",,"新",4,d\r\n'.encode(), b'1,6,last,g,c,6,e'],
        ]
        expected = []
        offset = 0
        for header, *records in batches:
            bulk = csv.DictReader(io.StringIO(b"".join([header, *records]).decode(), newline=""),
                                  strict=True)
            offset += len(header)
            for fields, raw in zip(bulk, records):
                fields.update(type="impression", time=int(fields["time"]), seen=int(fields["seen"]),
                              score=float(fields["score"]))
                expected.append((fields, CSVSpan(offset, offset + len(raw))))
                offset += len(raw)
        self.assertEqual(len(expected), 5)
        wire = [b"".join(batch) for batch in batches]
        for cut in range(max(map(len, wire)) + 1):
            with self.subTest(cut=cut):
                self.assertEqual(parse_batches(wire, lambda data: (data[:cut], b"", data[cut:])),
                                 (expected, []))
        self.assertEqual(parse_batches(wire, lambda data: (bytes([byte]) for byte in data)),
                         (expected, []))
        rng = random.Random(16)

        def random_chunks(data):
            cuts = sorted([0, len(data)] + rng.choices(range(len(data)), k=20))
            return (data[start:end] for start, end in zip(cuts, cuts[1:]))

        for _ in range(30):
            self.assertEqual(parse_batches(wire, random_chunks), (expected, []))

    def test_resync_only_at_explicit_boundary(self):
        first_row = b'good,"line\nbreak",1,1,c,g,0.3\n'
        first = HEADER + first_row
        next_row = b"0.5,2,recovered,g,c,2,next"
        last = REORDERED + next_row
        errors_by_row = [
            (b'bad,"unclosed\n', "unterminated quoted field"),
            (b"bad,short,2,2,missing\n", "expected 7 columns, got 5"),
            (b'bad,"quoted"tail,2,2,c,g,0.5\n', "expected delimiter"),
            (b"bad,\xff,2,2,c,g,0.5\n", "utf-8"),
            (b"bad,name,3,2,c,g,0.5\n", "publication predates event"),
        ]
        fake = HEADER + b"fake,name,2,2,c,g,0.5\n"
        for bad_row, message in errors_by_row:
            broken = first + bad_row + fake
            for chunk_size in (1, 7, len(broken) + len(last)):
                with self.subTest(bad_row=bad_row, chunk_size=chunk_size):
                    errors = []
                    source = io.BytesIO(broken + last)
                    replay = Replay(read_csv_events(source, chunk_size, batch_sizes=iter([len(broken), len(last)]),
                                                    on_error=errors.append))
                    good, recovered = replay.rows(10)
                    self.assertEqual((good.sample, recovered.sample), ("good", "next"))
                    self.assertEqual(good.source, CSVSpan(len(HEADER), len(first)))
                    self.assertEqual(recovered.source,
                                     CSVSpan(len(broken) + len(REORDERED), len(broken) + len(last)))
                    self.assertEqual(len(errors), 1)
                    self.assertIn(f"byte {len(first)}:", errors[0])
                    self.assertIn(message, errors[0])
            self.assertEqual([event["id"] for event in read_csv_events(io.BytesIO(broken + last))], ["good"])

    def test_bad_header_and_limit_do_not_poison_next_batch(self):
        missing_header = b"id,entity,time,seen,cohort,other,score\n" + HEADER
        duplicate_header = HEADER.rstrip(b"\n") + b",group\n"
        overlong = HEADER + b'bad,"' + b"\n" * 1000
        valid = HEADER + b"a,entity,1,1,c,g,0.5\n"
        errors = []
        reader = CSVEventReader(limit=64, on_error=errors.append)
        events = []
        for batch in (missing_header, duplicate_header, overlong, valid):
            events.extend(reader.feed(batch))
            events.extend(reader.finish_batch())
        self.assertEqual([event["id"] for event in events], ["a"])
        self.assertEqual(events[0].source.start, len(missing_header + duplicate_header + overlong + HEADER))
        self.assertEqual(len(errors), 3)
        self.assertIn("missing columns: group", errors[0])
        self.assertIn("duplicate column", errors[1])
        self.assertIn("record too long", errors[2])

    def test_stream_length_mismatch_does_not_create_a_new_batch(self):
        complete = HEADER + b"good,entity,1,1,c,g,0.5\n"
        partial = complete + b"partial,entity,2,2,c,g,0.5"
        for size, wire, diagnostic in [(len(partial) + 5, partial, "5 bytes missing"),
                                       (len(complete), partial, "unexpected data")]:
            errors = []
            events = read_csv_events(io.BytesIO(wire), batch_sizes=[size], on_error=errors.append)
            self.assertEqual([event["id"] for event in events], ["good"])
            self.assertEqual(len(errors), 1)
            self.assertIn(diagnostic, errors[0])

    def test_joins_and_trains_with_existing_event_types(self):
        line = 'a,上海,10,10,east,,0.75\n'.encode()
        csv_events = read_csv_events(io.BytesIO(HEADER + line + line), chunk_size=1)
        replay = Replay(chain((event for event in example() if event["type"] != "impression"), csv_events))
        row, = replay.rows(20)
        self.assertEqual((row.feature.event, row.label, row.group), ("p0", 1, ""))
        self.assertEqual(row.source, CSVSpan(len(HEADER), len(HEADER) + len(line)))
        self.assertEqual(train_step(Model(), [row])["samples"], ["a"])

    def test_cli_replay_keeps_rows_before_and_after_a_bad_batch(self):
        first = HEADER + b'a,"one\ntwo",1,1,c,g,0.5\nb,"broken\n'
        second = REORDERED + b'0.5,2,second,"\n",c,2,b\r\n'
        result = subprocess.run([sys.executable, "-m", "feedback", "replay", "--input-format", "csv",
                                 "--chunk", "1", "--csv-batch-bytes", str(len(first)),
                                 "--csv-batch-bytes", str(len(second))], input=first + second,
                                capture_output=True, check=True)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([row["sample"] for row in rows], ["a", "b"])
        self.assertEqual(rows[0]["entity"], "one\ntwo")
        self.assertEqual(rows[1]["group"], "\n")
        self.assertEqual(rows[1]["source"], {"start": len(first) + len(REORDERED),
                                             "end": len(first) + len(second)})
        self.assertIn(b"unterminated quoted field", result.stderr)


def memory_sample():
    count = 16000
    peak_by_chunk = {}
    with tempfile.TemporaryFile() as stream:
        stream.write(HEADER)
        for index in range(count):
            entity = '"实体名-part-1\n实体名-part-2"' if index % 2 else '实体名-single-line'
            stream.write(f'{index},{entity},{index},{index},cohort-world-000,"group-""literal""",0.5\r\n'.encode())
        size = stream.tell()
        for chunk_size in (1, 1 << 20):
            stream.seek(0)
            seen = 0
            checksum = 0
            multiline = 0
            end = len(HEADER)
            tracemalloc.start()
            try:
                for event in read_csv_events(stream, chunk_size, batch_sizes=(size,)):
                    if event.source.start != end:
                        raise AssertionError("source span is not contiguous")
                    end = event.source.end
                    seen += 1
                    checksum += event["time"]
                    multiline += "\n" in event["entity"]
                _, peak_by_chunk[chunk_size] = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            if (seen, checksum, multiline, end) != (count, count * (count - 1) // 2, count // 2, size):
                raise AssertionError("streaming consumption did not match the workload")
    return size, peak_by_chunk


class CSVMemoryTests(unittest.TestCase):
    def test_streaming_event_memory_budget(self):
        size, peaks = memory_sample()
        self.assertGreater(size, 1 << 20)
        for chunk_size, peak in peaks.items():
            with self.subTest(chunk_size=chunk_size):
                self.assertLess(peak, 1 << 20)
