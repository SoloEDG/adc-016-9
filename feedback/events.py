"""Strict, bounded NDJSON reader with original wire offsets."""
from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class CSVSpan:
    """Half-open byte interval [start, end) of one CSV record in the wire stream."""

    start: int
    end: int


class CSVImpression(dict):
    """An impression payload with wire provenance kept out of the event fields."""

    __slots__ = ("source",)

    def __init__(self, event, source):
        super().__init__(event)
        self.source = source


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("number outside finite float range")
    return value


def finite_constant(token):
    raise ValueError(f"non-finite JSON constant {token}")


class EventReader:
    def __init__(self, limit=1 << 20):
        if limit < 1:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.pending = bytearray()
        self.offset = 0
        self.closed = False

    def feed(self, chunk):
        if self.closed:
            raise ValueError("reader is closed")
        start = 0
        while start < len(chunk):
            newline = chunk.find(b"\n", start)
            end = len(chunk) if newline < 0 else newline
            if len(self.pending) + end - start > self.limit:
                raise ValueError(f"record too long at byte {self.offset}")
            self.pending.extend(chunk[start:end])
            if newline < 0:
                break
            offset = self.offset
            self.offset += len(self.pending) + 1
            raw = bytes(self.pending)
            self.pending.clear()
            start = newline + 1
            if not raw.strip(b" \t\r"):
                continue
            try:
                event = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys,
                                   parse_constant=finite_constant, parse_float=finite_float)
                validate(event)
            except (ValueError, RecursionError) as error:
                raise ValueError(f"invalid event at byte {offset}: {error}") from error
            yield event

    def finish(self):
        self.closed = True
        if self.pending:
            raise ValueError(f"truncated record at byte {self.offset}")


def validate(event):
    if not isinstance(event, dict):
        raise ValueError("record must be an object")
    kind = event.get("type")
    required = {
        "feature": ("id", "entity", "effective", "seen", "value"),
        "impression": ("id", "entity", "time", "seen", "cohort", "group", "score"),
        "label": ("id", "sample", "time", "seen", "label"),
    }
    if not isinstance(kind, str) or kind not in required:
        raise ValueError("unknown event type")
    for field in required[kind]:
        value = event.get(field)
        if field in {"effective", "seen", "time", "label"}:
            valid = type(value) is int and 0 <= value < 2 ** 63
        elif field in {"value", "score"}:
            valid = type(value) in (int, float) and abs(value) <= 1e100 and math.isfinite(value)
        else:
            # CSV text columns are allowed to be empty fields; the NDJSON path
            # keeps requiring non-empty strings.
            empty_csv_text = (kind == "impression" and isinstance(event, CSVImpression)
                              and field in ("entity", "cohort", "group"))
            valid = isinstance(value, str) and (bool(value) or empty_csv_text)
            if valid:
                value.encode("utf-8")
        if not valid:
            raise ValueError(f"invalid {field}")
    if kind == "label" and event["label"] not in (0,1):
        raise ValueError("label must be binary")
    if kind == "impression" and not 0 <= event["score"] <= 1:
        raise ValueError("score must be a probability")
    key = "effective" if kind == "feature" else "time"
    if event["seen"] < event[key]:
        raise ValueError("publication predates event")


def encode(events):
    return b"".join((json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    for record in events)
