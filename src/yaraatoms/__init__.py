"""Ranked atom set sized from the catalog."""

from __future__ import annotations

import struct

_MAGIC = b"S19U"
_MIN_KEEP = 40


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    counts = {}
    for item in samples:
        label = 1 if int(item["y"]) else 0
        for raw in item["hits"]:
            rule = int(raw)
            cell = counts.get(rule)
            if cell is None:
                cell = [0, 0]
                counts[rule] = cell
            cell[0 if label else 1] += 1
    total = max(counts) + 1 if counts else 0
    keep = total // 2
    if keep < _MIN_KEEP:
        keep = _MIN_KEEP
    ranked = sorted(counts, key=lambda rule: (-counts[rule][0], counts[rule][1], rule))
    return {"rules": sorted(ranked[:keep])}


def score(model, queries):
    rules = set(model["rules"])
    labels = []
    for query in queries:
        triggered = False
        for raw in query["hits"]:
            if int(raw) in rules:
                triggered = True
                break
        labels.append(1 if triggered else 0)
    return labels


def serialize(model):
    rules = model["rules"]
    chunks = [_MAGIC, struct.pack("<BH", 0, len(rules))]
    for rule in rules:
        chunks.append(struct.pack("<H", rule))
    return b"".join(chunks)


def deserialize(data):
    if len(data) < 7 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    _, count = struct.unpack("<BH", data[4:7])
    if len(data) != 7 + count * 2:
        raise ValueError("bad payload length")
    rules = list(struct.unpack("<" + "H" * count, data[7:])) if count else []
    return {"rules": list(rules)}
