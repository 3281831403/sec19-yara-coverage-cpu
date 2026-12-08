"""Public acceptance tests for sec19-yara-coverage-cpu."""

from __future__ import annotations

import random

from yaraatoms import deserialize, fit, score, serialize

QUALITY_MIN = 0.8
SIZE_MAX = 160

RULES = 480
INFORMATIVE = 40


def _event(rng, rules, informative, noise, positive):
    if positive:
        hits = {rng.randrange(informative)}
    else:
        hits = set(rng.sample(range(informative, rules), rng.randint(1, 2)))
        if rng.random() < 0.05:
            hits.add(rng.randrange(informative))
    label = 1 if positive else 0
    if rng.random() < noise:
        label = 1 - label
    return {"hits": sorted(hits), "y": label}


def make_workload(seed, count=320, probes=240, rules=RULES, informative=INFORMATIVE,
                  noise=0.01, positive=0.45, shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        flag = rng.random() < positive
        samples.append(_event(rng, rules, informative, noise, flag))
    covered = set()
    for item in samples:
        if item["y"] == 1:
            covered.update(item["hits"])
    for rule in range(informative):
        if rule not in covered:
            samples.append({"hits": [rule], "y": 1})
    queries = []
    truth = []
    for _ in range(probes):
        flag = rng.random() < positive
        event = _event(rng, rules, informative, 0.0, flag)
        queries.append({"hits": event["hits"]})
        truth.append(event["y"])
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = fn = tn = 0
    for pred, actual in zip(preds, truth):
        hit = int(pred) == 1
        real = int(actual) == 1
        if hit and real:
            tp += 1
        elif hit:
            fp += 1
        elif real:
            fn += 1
        else:
            tn += 1
    recall = tp / (tp + fn) if tp + fn else 1.0
    false_rate = fp / (fp + tn) if fp + tn else 0.0
    return recall * (1.0 - false_rate)


def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert 0.0 <= float(pred) <= 1.0


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    assert_balanced(seed=191, count=320, probes=240)


def test_repeatable_output():
    first = measure(seed=292, count=340, probes=220)
    second = measure(seed=292, count=340, probes=220)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=292, count=340, probes=220)


def test_boundary_sample_count():
    assert_balanced(seed=393, count=240, probes=200)


def test_tradeoff_under_load():
    assert_balanced(seed=494, count=640, probes=320)


def test_roundtrip_preserves_scores():
    workload = make_workload(seed=595, count=360, probes=240)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    quality = quality_of(first, workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(payload) <= SIZE_MAX
