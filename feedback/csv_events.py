"""Streaming parser for concatenated, headered UTF-8 CSV batches.

The wire format is a sequence of *batches*.  Each batch starts with a header
row naming its columns (the order may differ between batches) followed by CSV
records.  Batches are framed by explicit byte lengths supplied to
:func:`read_csv_events` (or by the caller driving :class:`CSVEventReader` and
calling :meth:`finish_batch` at every trusted batch boundary).

The parser is a byte-at-a-time state machine so that arbitrary transport splits
(including a split in the middle of a multibyte character or a quoted field)
only retain the current logical record's pending bytes.  A broken quote or a
column mismatch fails the current batch: already delivered events stay valid,
the rest of that batch is discarded, and parsing resumes only at the next
explicit :meth:`finish_batch` boundary.
"""
import csv

from .events import CSVImpression, CSVSpan, validate


IMPRESSION_COLUMNS = ("id", "entity", "time", "seen", "cohort", "group", "score")

FIELD_START, UNQUOTED, QUOTED, AFTER_QUOTE, AFTER_CR = range(5)
COMMA, QUOTE, CR, LF = b',"\r\n'

# Maximum number of bytes read from the stream in one read() call.  Keeping
# this bounded caps the large chunk that the generator frame holds while
# feed() yields records, which is what the 1 MiB resident budget measures.
READ_CHUNK_LIMIT = 64 * 1024
# Compatibility name for the streaming read chunk bound used by the reference
# implementation; it is deliberately not the default logical-record ceiling.
READ_LIMIT = READ_CHUNK_LIMIT
# A single logical CSV record may grow this large before the reader rejects
# it.  The short-record streaming workload never approaches this; long quoted
# entity/group fields (the reason for CSV import) are still accepted.
DEFAULT_RECORD_LIMIT = 1 << 20


class CSVEventReader:
    """Drain each ``feed()`` and ``finish_batch()`` iterator before the next call."""

    def __init__(self, limit=DEFAULT_RECORD_LIMIT, *, on_error=None):
        if limit < 1:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.on_error = on_error
        self.offset = 0
        self.pending = bytearray()
        self._reset_batch()

    def _reset_batch(self):
        # ``start`` is the wire offset of the beginning of the record currently
        # being assembled (or of the batch header before the first record).
        self.start = self.offset
        self.columns = None
        self.state = FIELD_START
        self.failed = False

    def _fail(self, message):
        # Drop every undelivered byte of the failed batch.  The batch boundary
        # is the only thing that may start a fresh header.
        self.pending.clear()
        self.failed = True
        if self.on_error is not None:
            self.on_error(f"invalid CSV at byte {self.start}: {message}")

    def _complete(self, end):
        event = None
        try:
            # The pending bytes are exactly one logical CSV record; decoding
            # here (only at its boundary) also handles multibyte splits.
            fields = next(csv.reader((self.pending.decode("utf-8"),), strict=True))
            if self.columns is None:
                if len(set(fields)) != len(fields) or "" in fields:
                    raise ValueError("empty or duplicate column name")
                missing = [name for name in IMPRESSION_COLUMNS if name not in fields]
                if missing:
                    raise ValueError(f"missing columns: {', '.join(missing)}")
                self.columns = fields
            else:
                if len(fields) != len(self.columns):
                    raise ValueError(
                        f"expected {len(self.columns)} columns, got {len(fields)}")
                values = dict(zip(self.columns, fields))
                event = CSVImpression({
                    "type": values.get("type", "impression"),
                    "id": values["id"], "entity": values["entity"],
                    "time": int(values["time"]), "seen": int(values["seen"]),
                    "cohort": values["cohort"], "group": values["group"],
                    "score": float(values["score"]),
                }, CSVSpan(self.start, end))
                if event["type"] != "impression":
                    raise ValueError("CSV event type must be impression")
                validate(event)
        except (ValueError, csv.Error) as error:
            self._fail(str(error))
            return None
        self.pending.clear()
        self.start = end
        self.state = FIELD_START
        return event

    def feed(self, chunk):
        base = self.offset
        self.offset += len(chunk)
        if self.failed:
            # The remainder of this batch is intentionally unparsed; wait for
            # the explicit batch boundary (finish_batch) to reset.
            return
        for index, byte in enumerate(chunk):
            # A bare CR is a record terminator only when not followed by LF.
            # When the next byte arrives (possibly in a later chunk), complete
            # the record at the offset of that byte, excluding it.
            if self.state == AFTER_CR and byte != LF:
                event = self._complete(base + index)
                if self.failed:
                    return
                if event is not None:
                    yield event
            if len(self.pending) == self.limit:
                self._fail("record too long")
                return
            self.pending.append(byte)
            if self.state == QUOTED:
                if byte == QUOTE:
                    self.state = AFTER_QUOTE
            elif self.state == AFTER_QUOTE and byte == QUOTE:
                # Doubled quote inside a quoted field -> one literal quote.
                self.state = QUOTED
            elif byte == LF:
                # LF ends a record only outside a quoted field (the QUOTED
                # branch above absorbs newlines that live inside quotes).
                event = self._complete(base + index + 1)
                if self.failed:
                    return
                if event is not None:
                    yield event
            elif byte == CR:
                self.state = AFTER_CR
            elif byte == COMMA:
                self.state = FIELD_START
            elif self.state == AFTER_QUOTE:
                self._fail("expected delimiter after closing quote")
                return
            elif self.state == FIELD_START:
                self.state = QUOTED if byte == QUOTE else UNQUOTED

    def finish_batch(self):
        """End the current batch at the current byte offset (also at EOF)."""
        event = None
        if not self.failed:
            if self.state == QUOTED:
                self._fail("unterminated quoted field")
            elif self.pending:
                # A final record may lack its trailing line ending.
                event = self._complete(self.offset)
            elif self.columns is None:
                self._fail("missing header")
        self._reset_batch()
        if event is not None:
            yield event


def read_csv_events(stream, chunk_size=8192, *, batch_sizes=None, on_error=None,
                    record_limit=DEFAULT_RECORD_LIMIT):
    """Read a binary stream of concatenated CSV batches.

    ``batch_sizes`` is an iterable of exact byte lengths, one per batch, in
    wire order.  When omitted the whole stream is treated as a single batch
    (useful for a standalone CSV file).  Events are yielded as they are parsed
    so callers can feed :class:`~feedback.replay.Replay` without buffering the
    whole input.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if record_limit < 1:
        raise ValueError("record_limit must be positive")
    chunk_size = min(chunk_size, READ_CHUNK_LIMIT)
    reader = CSVEventReader(record_limit, on_error=on_error)
    if batch_sizes is None:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            yield from reader.feed(chunk)
        yield from reader.finish_batch()
        return

    for size in batch_sizes:
        if size < 1:
            raise ValueError("CSV batch size must be positive")
        remaining = size
        while remaining:
            chunk = stream.read(min(remaining, chunk_size))
            if not chunk:
                if on_error is not None:
                    on_error(
                        f"truncated CSV batch at byte {reader.offset}: "
                        f"{remaining} bytes missing")
                return
            remaining -= len(chunk)
            yield from reader.feed(chunk)
        yield from reader.finish_batch()
    if stream.read(1) and on_error is not None:
        on_error(
            f"unexpected data after final CSV batch at byte {reader.offset}")
