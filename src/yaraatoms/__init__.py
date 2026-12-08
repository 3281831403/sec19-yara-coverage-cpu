"""Ranked atom set sized from the catalog.

The atom table is a hot-path structure: every extra byte costs scan throughput
and every weak atom either misses malware or raises false alarms.  ``fit`` keeps
the table discriminative and small by ranking every atom that appears in a
positive sample on the Wilson lower bound of its precision, dropping only atoms
whose negative evidence repeats and dominates.  ``serialize`` picks the smaller
of two encodings (sorted id list vs. rule-space bitmap) so the payload stays
inside the 160-byte budget even when the catalog holds hundreds of informative
atoms.
"""

from __future__ import annotations

import math
import struct

_MAGIC = b"S19U"
_SIZE_MAX = 160
_HEADER = 7          # magic(4) + flags(1) + count/width(2)
# Wilson 95% normal quantile, used for the precision lower bound.
_Z = 1.96
# An atom is rejected only when it has this many repeated negative hits while
# negatives dominate.  A single contamination hit must never disqualify an
# informative atom whose only other evidence is a clean backfill positive.
_REPEATED_NEG = 3
# Encoding ids stored in the flags byte.
_FLAG_LIST = 0
_FLAG_BITMAP = 1


def _wilson_lower(pos, total, z=_Z):
    """Lower bound of the Wilson score interval for a binomial proportion."""
    if total == 0:
        return 0.0
    phat = pos / total
    denom = 1.0 + z * z / total
    center = phat + z * z / (2.0 * total)
    spread = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * total)) / total)
    return (center - spread) / denom


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    # Per-atom accounting: [positive hits, negative hits].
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

    candidates = []
    for rule, (pos, neg) in counts.items():
        if pos < 1:
            # Never seen in a positive sample: pure false-alarm fuel.
            continue
        if neg >= _REPEATED_NEG and pos < neg:
            # Repeated, dominant negative evidence marks a noise atom.  Atoms
            # with weak/balanced evidence stay eligible because a rare
            # informative atom may only have its single backfill positive.
            continue
        candidates.append((rule, pos, neg))

    # Rank by the precision lower bound (penalises uncertain high-count atoms
    # so noise cannot buy its way in with volume), then margin, positives, and
    # finally rule id for a fully deterministic ordering.
    ranked = sorted(
        candidates,
        key=lambda item: (
            -_wilson_lower(item[1], item[1] + item[2]),
            -(item[1] - item[2]),
            -item[1],
            item[0],
        ),
    )
    ordered = [rule for rule, _pos, _neg in ranked]
    return {"rules": sorted(_shrink_to_budget(ordered))}


def _shrink_to_budget(ordered):
    """Trim a ranked id list so its smallest valid encoding fits the budget."""
    for count in range(len(ordered), 0, -1):
        chosen = ordered[:count]
        if _list_size(count) <= _SIZE_MAX or _bitmap_size(chosen) <= _SIZE_MAX:
            return chosen
    return []


def _list_size(count):
    return _HEADER + 2 * count


def _bitmap_size(rules):
    if not rules:
        return _HEADER
    # The width field in the header already sizes the bit field, so no extra
    # length byte is needed; bits cover rule ids 0..max(rules).
    return _HEADER + (max(rules) // 8 + 1)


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
    list_payload = b"".join(
        [_MAGIC, struct.pack("<BH", _FLAG_LIST, len(rules))]
        + [struct.pack("<H", rule) for rule in rules]
    )
    bitmap_payload = _serialize_bitmap(rules)
    # Prefer the list when tied: membership is a direct table lookup and the
    # decoder needs no bit expansion on the hot path.
    if len(list_payload) <= len(bitmap_payload) and len(list_payload) <= _SIZE_MAX:
        return list_payload
    if len(bitmap_payload) <= _SIZE_MAX:
        return bitmap_payload
    # Caller is expected to have shrunk via fit(); guard regardless.
    raise ValueError("atom table exceeds the %d-byte budget" % _SIZE_MAX)


def _serialize_bitmap(rules):
    if rules:
        width = max(rules) // 8 + 1
    else:
        width = 0
    bits = bytearray(width)
    for rule in rules:
        bits[rule >> 3] |= 1 << (rule & 7)
    return b"".join([_MAGIC, struct.pack("<BH", _FLAG_BITMAP, width), bytes(bits)])


def deserialize(data):
    if len(data) < _HEADER or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    flag, size_field = struct.unpack("<BH", data[4:_HEADER])
    if flag == _FLAG_LIST:
        count = size_field
        if len(data) != _HEADER + count * 2:
            raise ValueError("bad payload length")
        rules = list(struct.unpack("<" + "H" * count, data[_HEADER:])) if count else []
    elif flag == _FLAG_BITMAP:
        width = size_field
        if len(data) != _HEADER + width:
            raise ValueError("bad payload length")
        field = data[_HEADER:]
        rules = []
        for index, byte in enumerate(field):
            while byte:
                low = byte & -byte
                bit = low.bit_length() - 1
                rules.append(index * 8 + bit)
                byte ^= low
        rules.sort()
    else:
        raise ValueError("unknown payload encoding")
    return {"rules": rules}
