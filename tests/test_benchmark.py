"""Block 4 tests: benchmark harness + metrics aggregation.

Synthetic-only, fast, no models: GenerationResult/IterationStats are built by
hand (interfaces.py dataclasses), never via spec_decode.core.decoder (which
may not exist yet -- Block 2 is built in parallel against the same frozen
signatures). Nothing here imports spec_decode.core.decoder or touches real
model weights.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from interfaces import GenerationResult, IterationStats
from spec_decode.benchmark import metrics
from spec_decode.benchmark.prompts import load_prompts

# ---------------------------------------------------------------------------
# Frozen schema key sets (interfaces.py "Benchmark JSON schema" docstring) --
# hardcoded here deliberately: this is the contract, not something to derive
# from the implementation under test.
# ---------------------------------------------------------------------------
RUN_KEYS = {"run_id", "timestamp", "machine", "mode", "config", "per_prompt", "aggregate"}
PER_PROMPT_KEYS = {
    "prompt_idx", "gen_tokens", "wall_s", "ttft_s", "tokens_per_s",
    "drafted", "accepted", "iterations", "draft_s", "verify_s", "sampling_s",
}
AGGREGATE_KEYS = {
    "tokens_per_s_mean", "tokens_per_s_std", "ttft_mean_s", "acceptance_rate",
    "accept_by_position", "time_split", "peak_rss_bytes", "peak_vram_bytes",
}
TIME_SPLIT_KEYS = {"draft_s", "verify_s", "sampling_s", "other_s"}
MACHINE_KEYS = {"platform", "device"}
CONFIG_KEYS = set(metrics.REQUIRED_CONFIG_KEYS)


def _config(mode: str, K=None, config_name="test", n_prompts=1) -> dict:
    return {
        "draft": "draft-model" if mode == "speculative" else None,
        "target": "target-model",
        "backend": "FakeModel->FakeModel",
        "K": K,
        "temperature": 0.8,
        "max_tokens": 128,
        "seed": 0,
        "n_prompts": n_prompts,
        "config_name": config_name,
    }


def _result(gen_tokens: int, total_time_s: float, ttft_s: float = 0.01,
            iterations=None, prompt_idx=0) -> GenerationResult:
    iterations = iterations or []
    return GenerationResult(
        prompt=f"prompt {prompt_idx}",
        prompt_token_ids=[1, 2, 3],
        token_ids=list(range(gen_tokens)),
        token_sources=["accepted"] * gen_tokens,
        text="x" * gen_tokens,
        iterations=iterations,
        total_time_s=total_time_s,
        ttft_s=ttft_s,
        finish_reason="length",
    )


# ---------------------------------------------------------------------------
# tokens_per_s math
# ---------------------------------------------------------------------------
def test_tokens_per_second_property():
    r = _result(gen_tokens=40, total_time_s=2.0)
    assert r.tokens_per_second == 20.0


def test_tokens_per_second_zero_time_guarded():
    r = _result(gen_tokens=10, total_time_s=0.0)
    assert r.tokens_per_second == 0.0


def test_aggregate_run_tokens_per_s_mean_std():
    # Three prompts: 10, 20, 30 tokens/s exactly (time fixed at 1.0s each).
    results = [_result(gen_tokens=t, total_time_s=1.0, prompt_idx=i)
               for i, t in enumerate([10, 20, 30])]
    run = metrics.aggregate_run(results, mode="baseline", config=_config("baseline", n_prompts=3),
                                 run_id="r1")
    agg = run["aggregate"]
    assert agg["tokens_per_s_mean"] == pytest.approx(20.0)
    assert agg["tokens_per_s_std"] == pytest.approx(np.std([10.0, 20.0, 30.0], ddof=0))


# ---------------------------------------------------------------------------
# acceptance_rate
# ---------------------------------------------------------------------------
def test_acceptance_rate_speculative():
    it1 = [IterationStats(k=4, accepted=4, bonus=True, resampled=False),
           IterationStats(k=4, accepted=2, bonus=False, resampled=True)]
    it2 = [IterationStats(k=4, accepted=1, bonus=False, resampled=True)]
    results = [_result(gen_tokens=5, total_time_s=1.0, iterations=it1, prompt_idx=0),
               _result(gen_tokens=2, total_time_s=1.0, iterations=it2, prompt_idx=1)]
    # total drafted = 4+4+4 = 12, total accepted = 4+2+1 = 7
    run = metrics.aggregate_run(results, mode="speculative",
                                 config=_config("speculative", K=4, n_prompts=2), run_id="r2")
    assert run["aggregate"]["acceptance_rate"] == pytest.approx(7 / 12)


def test_acceptance_rate_null_for_baseline():
    results = [_result(gen_tokens=10, total_time_s=1.0, iterations=[])]
    run = metrics.aggregate_run(results, mode="baseline", config=_config("baseline"), run_id="r3")
    assert run["aggregate"]["acceptance_rate"] is None
    assert run["aggregate"]["accept_by_position"] is None


def test_acceptance_rate_null_when_nothing_drafted():
    # Degenerate: speculative mode but zero drafted tokens anywhere -> None, not ZeroDivisionError.
    results = [_result(gen_tokens=0, total_time_s=1.0, iterations=[])]
    run = metrics.aggregate_run(results, mode="speculative",
                                 config=_config("speculative", K=4), run_id="r4")
    assert run["aggregate"]["acceptance_rate"] is None


# ---------------------------------------------------------------------------
# accept_by_position -- hand-computed per the brief's own example
# ---------------------------------------------------------------------------
def test_accept_by_position_hand_computed():
    # K=4 rounds with accepted = 4, 2, 0.
    iterations = [
        IterationStats(k=4, accepted=4, bonus=True, resampled=False),
        IterationStats(k=4, accepted=2, bonus=False, resampled=True),
        IterationStats(k=4, accepted=0, bonus=False, resampled=True),
    ]
    # position1: all 3 iterations have k>=1; accepted>=1 for 2 of them (4,2) -> 2/3
    # position2: all 3 have k>=2; accepted>=2 for 2 of them (4,2) -> 2/3
    # position3: all 3 have k>=3; accepted>=3 for 1 of them (4) -> 1/3
    # position4: all 3 have k>=4; accepted>=4 for 1 of them (4) -> 1/3
    expected = [2 / 3, 2 / 3, 1 / 3, 1 / 3]
    got = metrics._accept_by_position(iterations)
    assert got == pytest.approx(expected)


def test_accept_by_position_pools_across_prompts_via_aggregate_run():
    # Same example, but split across two GenerationResults to prove aggregate_run
    # pools iterations across the whole run, not just within one prompt.
    r1 = _result(gen_tokens=5, total_time_s=1.0, prompt_idx=0,
                 iterations=[IterationStats(k=4, accepted=4, bonus=True, resampled=False),
                             IterationStats(k=4, accepted=2, bonus=False, resampled=True)])
    r2 = _result(gen_tokens=1, total_time_s=1.0, prompt_idx=1,
                 iterations=[IterationStats(k=4, accepted=0, bonus=False, resampled=True)])
    run = metrics.aggregate_run([r1, r2], mode="speculative",
                                 config=_config("speculative", K=4, n_prompts=2), run_id="r5")
    assert run["aggregate"]["accept_by_position"] == pytest.approx([2 / 3, 2 / 3, 1 / 3, 1 / 3])


def test_accept_by_position_length_matches_max_k_observed():
    # A trailing short round (k=2, e.g. near max_tokens) shouldn't lengthen the list
    # beyond the largest k actually seen, nor should it be silently dropped.
    iterations = [
        IterationStats(k=4, accepted=4, bonus=True, resampled=False),
        IterationStats(k=2, accepted=1, bonus=False, resampled=True),
    ]
    got = metrics._accept_by_position(iterations)
    assert len(got) == 4
    # position1: both iterations have k>=1; accepted>=1 for both -> 2/2 = 1.0
    assert got[0] == pytest.approx(1.0)
    # position3: only the k=4 iteration has k>=3; accepted(4)>=3 -> 1/1 = 1.0
    assert got[2] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# time_split
# ---------------------------------------------------------------------------
def test_time_split_adds_up_with_nonnegative_other():
    iterations = [
        IterationStats(k=4, accepted=4, bonus=True, resampled=False,
                        draft_time_s=0.1, verify_time_s=0.2, sampling_time_s=0.01),
        IterationStats(k=4, accepted=2, bonus=False, resampled=True,
                        draft_time_s=0.1, verify_time_s=0.2, sampling_time_s=0.01),
    ]
    r = _result(gen_tokens=6, total_time_s=1.0, iterations=iterations)
    run = metrics.aggregate_run([r], mode="speculative",
                                 config=_config("speculative", K=4), run_id="r6")
    ts = run["aggregate"]["time_split"]
    assert set(ts) == TIME_SPLIT_KEYS
    assert ts["draft_s"] == pytest.approx(0.2)
    assert ts["verify_s"] == pytest.approx(0.4)
    assert ts["sampling_s"] == pytest.approx(0.02)
    assert ts["other_s"] >= 0.0
    total_wall = sum(p["wall_s"] for p in run["per_prompt"])
    assert ts["draft_s"] + ts["verify_s"] + ts["sampling_s"] + ts["other_s"] == pytest.approx(total_wall)


def test_time_split_baseline_has_zero_draft_verify_sampling():
    r = _result(gen_tokens=10, total_time_s=1.5, iterations=[])
    run = metrics.aggregate_run([r], mode="baseline", config=_config("baseline"), run_id="r7")
    ts = run["aggregate"]["time_split"]
    assert ts["draft_s"] == 0.0 and ts["verify_s"] == 0.0 and ts["sampling_s"] == 0.0
    assert ts["other_s"] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Run dict validates against the frozen schema keys exactly
# ---------------------------------------------------------------------------
def test_run_dict_schema_keys_exact():
    it = [IterationStats(k=4, accepted=3, bonus=False, resampled=True,
                          draft_time_s=0.05, verify_time_s=0.1, sampling_time_s=0.01)]
    r = _result(gen_tokens=5, total_time_s=1.0, iterations=it)
    run = metrics.aggregate_run([r], mode="speculative",
                                 config=_config("speculative", K=4), run_id="r8")

    assert set(run.keys()) == RUN_KEYS
    assert set(run["machine"].keys()) == MACHINE_KEYS
    assert set(run["config"].keys()) == CONFIG_KEYS
    assert set(run["aggregate"].keys()) == AGGREGATE_KEYS
    assert set(run["aggregate"]["time_split"].keys()) == TIME_SPLIT_KEYS
    for entry in run["per_prompt"]:
        assert set(entry.keys()) == PER_PROMPT_KEYS
        for triple in entry["iterations"]:
            assert len(triple) == 3

    # Must be JSON-serializable as-is (that's the whole point of the schema).
    json.dumps(run)


def test_aggregate_run_rejects_bad_mode():
    with pytest.raises(ValueError):
        metrics.aggregate_run([], mode="bogus", config=_config("baseline"), run_id="x")


def test_aggregate_run_rejects_incomplete_config():
    with pytest.raises(ValueError):
        metrics.aggregate_run([], mode="baseline", config={"draft": None}, run_id="x")


# ---------------------------------------------------------------------------
# write_run_json / build_summary: speedup pairing + optimal-K selection
# ---------------------------------------------------------------------------
def _make_run(run_id, mode, config_name, K, tokens_per_s, temperature=0.8, max_tokens=128):
    r = _result(gen_tokens=tokens_per_s, total_time_s=1.0)  # tokens/s == gen_tokens here
    cfg = _config(mode, K=K, config_name=config_name, n_prompts=1)
    cfg["temperature"] = temperature
    cfg["max_tokens"] = max_tokens
    return metrics.aggregate_run([r], mode=mode, config=cfg, run_id=run_id)


def test_summary_speedup_pairs_with_matching_baseline_and_picks_optimal_k(tmp_path):
    runs = [
        _make_run("A_baseline", "baseline", "A", None, tokens_per_s=10),
        _make_run("A_spec_K1", "speculative", "A", 1, tokens_per_s=12),
        _make_run("A_spec_K2", "speculative", "A", 2, tokens_per_s=18),
        _make_run("A_spec_K4", "speculative", "A", 4, tokens_per_s=15),
        # A second, unrelated group (different config_name) must not cross-pollute.
        _make_run("B_baseline", "baseline", "B", None, tokens_per_s=100),
        _make_run("B_spec_K4", "speculative", "B", 4, tokens_per_s=50),
    ]
    for run in runs:
        metrics.write_run_json(tmp_path / f"{run['run_id']}.json", run)

    summary = metrics.build_summary(tmp_path)

    assert (tmp_path / "summary.json").exists()
    assert set(summary.keys()) == {"generated_at", "runs", "speedups", "optimal_k", "equivalence"}
    assert summary["equivalence"] is None  # no equivalence.json written in this test

    speedups_by_run = {e["speculative_run_id"]: e for e in summary["speedups"]}
    assert speedups_by_run["A_spec_K1"]["baseline_run_id"] == "A_baseline"
    assert speedups_by_run["A_spec_K1"]["speedup"] == pytest.approx(12 / 10)
    assert speedups_by_run["A_spec_K2"]["speedup"] == pytest.approx(18 / 10)
    assert speedups_by_run["A_spec_K4"]["speedup"] == pytest.approx(15 / 10)
    assert speedups_by_run["B_spec_K4"]["baseline_run_id"] == "B_baseline"
    assert speedups_by_run["B_spec_K4"]["speedup"] == pytest.approx(50 / 100)

    opt_by_group = {e["config_name"]: e for e in summary["optimal_k"]}
    assert opt_by_group["A"]["K"] == 2  # 18 tok/s beats K=1 (12) and K=4 (15)
    assert opt_by_group["A"]["tokens_per_s_mean"] == pytest.approx(18.0)
    assert "B" not in opt_by_group  # only one speculative run in group B -> no sweep to pick from


def test_build_summary_copies_equivalence_verdict(tmp_path):
    run = _make_run("only_baseline", "baseline", "C", None, tokens_per_s=5)
    metrics.write_run_json(tmp_path / f"{run['run_id']}.json", run)
    equivalence = {"pass": True, "p_value": 0.5}
    (tmp_path / "equivalence.json").write_text(json.dumps(equivalence))

    summary = metrics.build_summary(tmp_path)
    assert summary["equivalence"] == equivalence


# ---------------------------------------------------------------------------
# Chi-squared binning helper (factored into metrics.py so it's testable
# independently of scripts/run_gate.py)
# ---------------------------------------------------------------------------
def test_build_contingency_bins_lumps_tail_and_preserves_counts():
    counts_a = {0: 100, 1: 100, 2: 3, 3: 2, 4: 1}
    counts_b = {0: 90, 1: 110, 2: 4, 3: 1, 4: 0}
    table, labels = metrics.build_contingency_bins(counts_a, counts_b, min_expected=5.0)

    total_a, total_b = sum(counts_a.values()), sum(counts_b.values())
    assert table[0].sum() == total_a
    assert table[1].sum() == total_b
    assert None in labels  # the tail got lumped into one "OTHER" bin
    assert labels.count(None) == 1

    # Every kept bin's expected count (under independence, both rows) clears 5.0.
    grand_total = total_a + total_b
    row_totals = table.sum(axis=1)
    col_totals = table.sum(axis=0)
    expected = np.outer(row_totals, col_totals) / grand_total
    assert (expected >= 5.0 - 1e-9).all()


def test_build_contingency_bins_no_lumping_when_all_bins_already_large():
    counts_a = {0: 500, 1: 500}
    counts_b = {0: 500, 1: 500}
    table, labels = metrics.build_contingency_bins(counts_a, counts_b, min_expected=5.0)
    assert None not in labels
    assert table.shape == (2, 2)


def test_two_sample_chi_squared_identical_distributions_high_pvalue():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(40))
    a = rng.multinomial(8000, probs)
    b = rng.multinomial(8000, probs)
    counts_a = {i: int(c) for i, c in enumerate(a)}
    counts_b = {i: int(c) for i, c in enumerate(b)}

    result = metrics.two_sample_chi_squared(counts_a, counts_b, min_expected=5.0)
    assert 0.0 <= result["p_value"] <= 1.0
    assert result["p_value"] > 0.01  # same generating distribution -> not significant


def test_two_sample_chi_squared_grossly_different_tiny_pvalue():
    vocab = 40
    counts_a = {i: 4000 if i == 0 else 100 for i in range(vocab)}   # mass piled on token 0
    counts_b = {i: 4000 if i == vocab - 1 else 100 for i in range(vocab)}  # mass piled on last token
    result = metrics.two_sample_chi_squared(counts_a, counts_b, min_expected=5.0)
    assert result["p_value"] < 1e-6


def test_symmetric_kl_smoothed_zero_for_identical_counts():
    counts = {0: 10, 1: 20, 2: 5}
    assert metrics.symmetric_kl_smoothed(counts, dict(counts)) == pytest.approx(0.0, abs=1e-12)


def test_symmetric_kl_smoothed_positive_for_different_counts():
    counts_a = {0: 100, 1: 1}
    counts_b = {0: 1, 1: 100}
    assert metrics.symmetric_kl_smoothed(counts_a, counts_b) > 1.0


# ---------------------------------------------------------------------------
# load_prompts
# ---------------------------------------------------------------------------
def test_load_prompts_returns_100_unique_nonempty():
    prompts = load_prompts()
    assert len(prompts) == 100
    assert len(set(prompts)) == 100
    assert all(isinstance(p, str) and p.strip() for p in prompts)


def test_load_prompts_n_and_offset():
    first_10 = load_prompts(n=10)
    assert len(first_10) == 10
    next_5 = load_prompts(n=5, offset=10)
    assert len(next_5) == 5
    all_prompts = load_prompts()
    assert first_10 == all_prompts[:10]
    assert next_5 == all_prompts[10:15]


def test_load_prompts_offset_overflow_raises():
    with pytest.raises(ValueError):
        load_prompts(n=10, offset=95)
