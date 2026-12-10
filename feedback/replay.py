"""Visible sample membership, chronological lookup, and label assembly."""
from bisect import bisect_right
from collections import defaultdict
import json
from dataclasses import dataclass
from typing import Optional

from .events import CSVImpression, CSVSpan, validate


@dataclass(frozen=True)
class Feature:
    event: str
    effective: int
    seen: int
    value: float


@dataclass(frozen=True)
class Row:
    sample: str
    entity: str
    time: int
    group: str
    cohort: str
    score: float
    feature: Optional[Feature]
    label: Optional[int]
    label_time: Optional[int]
    source: Optional[CSVSpan] = None


class Replay:
    def __init__(self, events):
        known = {}
        self.features = defaultdict(list)
        self.impressions = []
        self.labels = defaultdict(list)
        for event in events:
            validate(event)
            event_id = event["id"]
            signature = json.dumps(event, sort_keys=True, allow_nan=False)
            if event_id in known:
                if signature != known[event_id]:
                    raise ValueError(f"conflicting event id {event_id!r}")
                continue
            event = (CSVImpression(event, event.source) if isinstance(event, CSVImpression)
                     else dict(event))
            known[event_id] = signature
            kind = event["type"]
            if kind == "feature":
                self.features[event["entity"]].append(event)
            elif kind == "impression":
                self.impressions.append(event)
            else:
                self.labels[event["sample"]].append(event)
        self.impressions.sort(key=lambda e: (e["time"], e["id"]))
        for series in self.features.values():
            series.sort(key=lambda e: (e["effective"], e["seen"], e["id"]))
        for series in self.labels.values():
            series.sort(key=lambda e: (e["seen"], e["id"]))

    def rows(self, cutoff):
        return list(self.iter_rows(cutoff))

    def iter_rows(self, cutoff):
        features = {}
        for entity, history in self.features.items():
            visible = [event for event in history if event["seen"] <= cutoff]
            features[entity] = ([event["effective"] for event in visible], visible)
        for item in self.impressions:
            if item["seen"] > cutoff:
                continue
            times, history = features.get(item["entity"], ((), ()))
            index = bisect_right(times, item["time"]) - 1
            feature = None
            if index >= 0:
                event = history[index]
                feature = Feature(event["id"], event["effective"], event["seen"], event["value"])
            label = next((event for event in reversed(self.labels.get(item["id"], ()))
                          if event["seen"] <= cutoff and event["time"] >= item["time"]), None)
            yield Row(item["id"], item["entity"], item["time"], item["group"], item["cohort"],
                      item["score"], feature, label["label"] if label else None,
                      label["time"] if label else None, getattr(item, "source", None))
