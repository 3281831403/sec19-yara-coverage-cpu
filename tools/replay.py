"""Sample replay: account for coverage gaps instead of trusting totals.

Runs the shipped fit/serialize/score pipeline across many seeds and stress
variants and keeps separate books for:
  * quality (recall * (1 - false rate)) and serialized payload size;
  * informative-atom coverage -- every missed informative atom is listed;
  * noise-atom leakage -- every non-informative atom kept in the table;
  * encoding actually chosen (sorted-id list vs. rule-space bitmap);
  * tail-drop stress -- fitting on a prefix, as if a backlogged scan queue
    dropped the tail of the sample stream (recall/FPR decomposed);
  * packed/obfuscated-like events at the generator's real 5% contamination;
  * hot-path cost -- per-query scoring time for the widest table.

Usage:
    python tools/replay.py
"""

from __future__ import annotations

import importlib.util
import random
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from yaraatoms import deserialize, fit, score, serialize  # noqa: E402

_WORKLOAD_PATH = _ROOT / "tests" / "test_public.py"
_SPEC = importlib.util.spec_from_file_location("_replay_workload", _WORKLOAD_PATH)
workload = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(workload)

QUALITY_MIN = workload.QUALITY_MIN
SIZE_MAX = workload.SIZE_MAX
_FLAG_BITMAP = 1

# (label, workload options)
VARIANTS = {
    "public-small": dict(count=320, probes=240, rules=480, informative=40),
    "boundary": dict(count=240, probes=200, rules=480, informative=40),
    "load-large": dict(count=640, probes=320, rules=480, informative=40),
    "bench-small": dict(count=200, probes=160, rules=84, informative=40),
    "bench-large": dict(count=700, probes=300, rules=600, informative=40),
    "high-noise": dict(count=500, probes=300, rules=480, informative=40, noise=0.05),
    "sparse-positives": dict(count=500, probes=300, rules=480,
                             informative=40, positive=0.2),
    "dense-informative": dict(count=500, probes=300, rules=600, informative=80),
}

SEEDS = range(1, 41)


def _accounting(model, info_count):
    kept = set(model["rules"])
    missed = sorted(r for r in range(info_count) if r not in kept)
    leaked = sorted(r for r in kept if r >= info_count)
    return missed, leaked


def _confusion(preds, truth):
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
    return recall, false_rate


def replay_variant(name, options):
    qualities, sizes, all_missed, all_leaked = [], [], set(), set()
    encodings = {"list": 0, "bitmap": 0}
    worst = None
    for seed in SEEDS:
        data = workload.make_workload(seed=seed, **options)
        model = fit(data["samples"])
        payload = serialize(model)
        encodings["bitmap" if payload[4] == _FLAG_BITMAP else "list"] += 1
        restored = deserialize(payload)
        preds = score(restored, data["queries"])
        quality = workload.quality_of(preds, data["truth"])
        info = options.get("informative", 40)
        missed, leaked = _accounting(restored, info)
        qualities.append(quality)
        sizes.append(len(payload))
        all_missed.update(missed)
        all_leaked.update(leaked)
        if worst is None or quality < worst[0]:
            worst = (quality, len(payload), seed, missed, leaked)
    return {
        "name": name,
        "q_min": min(qualities),
        "q_avg": sum(qualities) / len(qualities),
        "size_max": max(sizes),
        "missed": sorted(all_missed),
        "leaked": sorted(all_leaked),
        "worst": worst,
        "encodings": encodings,
    }


def replay_tail_drop():
    """Backlog drops tail samples: fit only on a prefix of the stream."""
    rows = []
    for keep_fraction in (1.0, 0.75, 0.5, 0.25):
        qs, gaps, recs, fprs = [], set(), [], []
        for seed in SEEDS:
            data = workload.make_workload(seed=seed, count=700, probes=300,
                                          rules=600, informative=40)
            cut = max(1, int(len(data["samples"]) * keep_fraction))
            model = fit(data["samples"][:cut])
            preds = score(deserialize(serialize(model)), data["queries"])
            qs.append(workload.quality_of(preds, data["truth"]))
            rec, fpr = _confusion(preds, data["truth"])
            recs.append(rec)
            fprs.append(fpr)
            kept = set(model["rules"])
            gaps.update(r for r in range(40) if r not in kept)
        rows.append((keep_fraction, min(qs), sum(qs) / len(qs),
                     min(recs), max(fprs), sorted(gaps)))
    return rows


def _packed_event(rng, rules, informative, positive):
    """Packed/obfuscated-like event using the generator's real 5% contamination."""
    if positive:
        hits = {rng.randrange(informative)}
        # Packed samples drag in 1-2 unrelated noise atoms.
        for _ in range(rng.randint(1, 2)):
            hits.add(rng.randrange(informative, rules))
    else:
        hits = set(rng.sample(range(informative, rules), rng.randint(1, 2)))
        # Real-generator contamination level, not an adversarial 20%.
        if rng.random() < 0.05:
            hits.add(rng.randrange(informative))
    return {"hits": sorted(hits), "y": 1 if positive else 0}


def replay_packed():
    qs, sizes, recs, fprs = [], [], [], []
    for seed in SEEDS:
        data = workload.make_workload(seed=seed, count=500, probes=0,
                                      rules=480, informative=40)
        model = fit(data["samples"])
        sizes.append(len(serialize(model)))
        rng = random.Random(seed + 10_000)
        queries, truth = [], []
        for _ in range(300):
            positive = rng.random() < 0.45
            event = _packed_event(rng, 480, 40, positive)
            queries.append({"hits": event["hits"]})
            truth.append(event["y"])
        preds = score(deserialize(serialize(model)), queries)
        qs.append(workload.quality_of(preds, truth))
        rec, fpr = _confusion(preds, truth)
        recs.append(rec)
        fprs.append(fpr)
    return min(qs), sum(qs) / len(qs), max(sizes), min(recs), max(fprs)


def replay_throughput():
    """Hot-path cost: score time per query for the widest table seen."""
    data = workload.make_workload(seed=7, count=700, probes=300,
                                  rules=600, informative=40)
    model = deserialize(serialize(fit(data["samples"])))
    rules = set(model["rules"])
    widest_query = max(data["queries"], key=lambda q: len(q["hits"]))
    rounds = 20_000
    start = time.perf_counter()
    for _ in range(rounds):
        triggered = False
        for raw in widest_query["hits"]:
            if int(raw) in rules:
                triggered = True
                break
    elapsed = time.perf_counter() - start
    return len(model["rules"]), len(widest_query["hits"]), elapsed / rounds * 1e6


def main():
    print("== variant replay: %d seeds each ==" % len(list(SEEDS)))
    failures = 0
    for name, options in VARIANTS.items():
        r = replay_variant(name, options)
        ok = r["q_min"] >= QUALITY_MIN and r["size_max"] <= SIZE_MAX
        failures += 0 if ok else 1
        print("%-16s q[min=%.4f avg=%.4f] size_max=%3d enc=%s %s"
              % (r["name"], r["q_min"], r["q_avg"], r["size_max"],
                 r["encodings"], "ok" if ok else "FAIL"))
        if r["missed"]:
            print("  coverage gaps (informative atoms not selected in some seed): %s"
                  % r["missed"])
        if r["leaked"]:
            print("  leaked noise atoms (count across seeds): %d" % len(r["leaked"]))
        wq, wsize, wseed, wmiss, wleak = r["worst"]
        print("  worst seed=%d q=%.4f size=%d missed=%s leaked=%d"
              % (wseed, wq, wsize, wmiss, len(wleak)))

    print("\n== tail-drop stress (bench-large, prefix fitting) ==")
    for fraction, q_min, q_avg, rec_min, fpr_max, gaps in replay_tail_drop():
        print("keep=%4.0f%% q[min=%.4f avg=%.4f] recall_min=%.3f fpr_max=%.3f "
              "coverage_gaps=%d"
              % (fraction * 100, q_min, q_avg, rec_min, fpr_max, len(gaps)))

    q_min, q_avg, size_max, rec_min, fpr_max = replay_packed()
    print("\n== packed/obfuscated probes (realistic 5%% contamination) ==")
    print("q[min=%.4f avg=%.4f] size_max=%d recall_min=%.3f fpr_max=%.3f"
          % (q_min, q_avg, size_max, rec_min, fpr_max))

    kept, hits, us = replay_throughput()
    print("\n== hot path (widest table: %d atoms, worst query %d hits) =="
          % (kept, hits))
    print("%.3f us/query" % us)

    print("\nverdict=%s" % ("PASS" if failures == 0 else "FAIL"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
