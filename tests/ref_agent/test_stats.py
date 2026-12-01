"""Confidence intervals and paired tests, on synthetic per-episode records.

These tests never touch a trace or the corpus: `episode_records` is the slow,
already-tested half, and everything here consumes its output. That keeps the
statistical properties -- coverage, pairing, clustering -- testable in
milliseconds and independent of which sweeps happen to be on disk.
"""

from __future__ import annotations

import numpy as np
import pytest

from ref_agent.analyze import aggregate
from ref_agent.stats import cluster_bootstrap, paired, paired_test


def records(spec: list[tuple[str, int, int, float, float]]) -> list[dict]:
    return [{"lang": l, "n": n, "seed": s, "got": g, "best": b}
            for l, n, s, g, b in spec]


def synthetic(langs: int, per_lang: int, eta: float, seed: int = 0) -> list[dict]:
    """`langs` x `per_lang` episodes whose got/best ratio averages `eta`."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(langs):
        for j in range(per_lang):
            best = 10.0
            out.append({"lang": f"L{i}", "n": 5, "seed": j,
                        "got": float(np.clip(rng.normal(eta, 0.1), 0, 1) * best),
                        "best": best})
    return out


def test_point_estimate_lies_inside_its_own_interval():
    """The failure mode this whole module exists to avoid."""
    recs = synthetic(30, 3, eta=0.5)
    point = aggregate(recs)
    ci = cluster_bootstrap(recs, reps=500)
    assert ci["eta"][0] <= point["eta"] <= ci["eta"][1]
    assert ci["opr1"][0] <= point["opr1"] <= ci["opr1"][1]


def test_more_languages_narrows_the_interval():
    """Precision must come from languages, the unit the bootstrap resamples."""
    narrow = cluster_bootstrap(synthetic(60, 3, eta=0.5), reps=500)
    wide = cluster_bootstrap(synthetic(8, 3, eta=0.5), reps=500)
    width = lambda ci: ci["eta"][1] - ci["eta"][0]  # noqa: E731
    assert width(narrow) < width(wide)


def test_clustering_is_not_a_no_op():
    """Episodes within a language are correlated; ignoring that shrinks the CI.

    Here every episode in a language is identical, so the run holds 6 units of
    information, not 60. A cluster bootstrap must report a far wider interval
    than an episode-level one would -- if this ever collapses, the clustering
    has silently stopped happening and every interval in the paper is too
    narrow.
    """
    recs = []
    for i in range(6):
        value = 2.0 if i < 3 else 8.0
        recs += [{"lang": f"L{i}", "n": 5, "seed": j, "got": value, "best": 10.0}
                 for j in range(10)]
    clustered = cluster_bootstrap(recs, reps=1000)
    flat = [dict(e, lang=f"{e['lang']}-{e['seed']}") for e in recs]  # 60 clusters
    unclustered = cluster_bootstrap(flat, reps=1000)
    span = lambda ci: ci["eta"][1] - ci["eta"][0]  # noqa: E731
    assert span(clustered) > 2 * span(unclustered)


def test_single_language_declines_to_bootstrap():
    """One cluster is no sample. Report nothing rather than a fake interval."""
    assert cluster_bootstrap(synthetic(1, 20, eta=0.5)) == {}


def test_pairing_uses_the_intersection():
    """Coverage holes must shrink the comparison, not silently misalign it."""
    a = records([("de", 5, 0, 5.0, 10.0), ("fr", 5, 0, 6.0, 10.0),
                 ("es", 5, 0, 7.0, 10.0)])
    b = records([("de", 5, 0, 4.0, 10.0), ("es", 5, 0, 3.0, 10.0)])
    arr_a, arr_b, langs = paired(a, b)
    assert langs == ["de", "es"]
    # French is dropped from BOTH sides -- not padded, not zero-filled.
    assert arr_a[:, 0].tolist() == [5.0, 7.0]
    assert arr_b[:, 0].tolist() == [4.0, 3.0]


def test_pairing_matches_on_seed_not_just_cell():
    """Two seeds of one cell are different episodes and must not cross-pair."""
    a = records([("de", 5, 0, 1.0, 10.0), ("de", 5, 1, 9.0, 10.0)])
    b = records([("de", 5, 1, 8.0, 10.0)])
    arr_a, arr_b, _ = paired(a, b)
    assert arr_a[:, 0].tolist() == [9.0]  # seed 1, not seed 0
    assert arr_b[:, 0].tolist() == [8.0]


def test_identical_arms_are_not_significant():
    """A null comparison must produce a zero difference and p at the ceiling."""
    recs = synthetic(20, 3, eta=0.5)
    res = paired_test(recs, [dict(e) for e in recs], reps=500)
    assert res["eta"]["diff"] == pytest.approx(0.0)
    assert res["eta"]["p"] == pytest.approx(1.0)
    assert res["eta"]["ci"] == pytest.approx((0.0, 0.0))


def test_large_consistent_gap_is_significant():
    """A gap present in every language must survive the permutation null."""
    a = synthetic(40, 3, eta=0.80, seed=1)
    b = [dict(e, got=e["got"] * 0.5) for e in a]
    res = paired_test(a, b, reps=1000)
    assert res["eta"]["diff"] > 0.2
    assert res["eta"]["p"] < 0.01
    assert res["eta"]["ci"][0] > 0  # interval excludes zero


def test_gap_confined_to_one_language_is_not_significant():
    """The reason permutation flips language blocks rather than episodes.

    Arm A wins hugely, but only on Welsh. With 20 languages that is one
    cluster out of 20 -- it must not read as a reliable difference no matter
    how many episodes Welsh contributes.
    """
    a = synthetic(20, 3, eta=0.5, seed=2)
    b = [dict(e, got=e["got"] * (0.2 if e["lang"] == "L0" else 1.0)) for e in a]
    res = paired_test(a, b, reps=1000)
    assert res["eta"]["p"] > 0.05


def test_p_value_can_never_be_zero():
    """A permutation test licenses `p < 1/(reps+1)`, never `p = 0`."""
    a = synthetic(30, 3, eta=0.9, seed=3)
    b = [dict(e, got=0.0) for e in a]
    res = paired_test(a, b, reps=200)
    assert res["eta"]["p"] > 0
    assert res["eta"]["p"] == pytest.approx(1 / 201)


def test_too_few_shared_episodes_returns_none():
    a = records([("de", 5, 0, 5.0, 10.0)])
    b = records([("fr", 5, 0, 5.0, 10.0)])
    assert paired_test(a, b) is None


def test_aggregate_matches_manual_counts():
    """`aggregate` is the shared definition; pin it against hand arithmetic."""
    recs = records([
        ("de", 5, 0, 10.0, 10.0),  # regret 0    -> OPR@0 and OPR@1bit
        ("fr", 5, 0, 9.5, 10.0),   # regret 0.5  -> OPR@1bit only
        ("es", 5, 0, 8.0, 10.0),   # regret 2.0  -> neither
    ])
    m = aggregate(recs, excluded=1)
    assert m["eta"] == pytest.approx(27.5 / 30)
    assert m["opr1"] == pytest.approx(200 / 3)
    assert m["opr0"] == pytest.approx(100 / 3)
    assert m["coverage"] == pytest.approx(75.0)
