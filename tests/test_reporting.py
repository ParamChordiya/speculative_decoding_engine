"""Block 5 tests: reporting (report.md builder + figure generation).

Everything here is driven by hand-built fixture JSON files that conform
exactly to the frozen ``results/*.json`` schema in ``interfaces.py``, plus the
``results/summary.json`` / ``results/equivalence.json`` shapes actually
produced by ``spec_decode.benchmark.metrics.build_summary`` (Block 4) --
mirrored here by hand rather than imported, so this test stays decoupled from
spec_decode.benchmark per the build's isolation rule. See
``spec_decode/reporting/report.py``'s module docstring for the exact shape.

Two independent (config_name, temperature, max_tokens) groups are fixtured,
matching how the real harness would produce them (a plain benchmark run and a
K-sweep run use distinct config_names, e.g. "primary" vs "primary_sweep"):
  - "primary" group: one baseline + one speculative (K=4) run -- a "headline"
    pair (exactly one speculative run -> NOT in optimal_k -> not a sweep).
  - "primary_sweep" group: one baseline + four speculative runs (K=1,2,4,8)
    -- a K-sweep (>= 2 speculative runs -> appears in optimal_k).

Expected numbers (computed by hand from the fixtures, asserted directly):
  - headline speedup:      25.0 / 10.0        = 2.50x
  - K=1 sweep speedup:     15.0 / 10.0        = 1.50x
  - K=8 sweep speedup:     23.0 / 10.0        = 2.30x
  - latency per-token:     time_split / 100 generated tokens
                           draft=0.020 verify=0.030 sampling=0.005 other=0.005
                           (total 0.06s/token; percentages 33.3/50.0/8.3/8.3)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless for the whole test session, before pyplot is touched

import pytest

from spec_decode.reporting import plots, report

MACHINE = {"platform": "Darwin-arm64", "device": "mps"}


# ---------------------------------------------------------------------------
# Fixture builders -- per-run JSON (frozen interfaces.py schema)
# ---------------------------------------------------------------------------
def _run(run_id, mode, config_name, K, tokens_per_s_mean, tokens_per_s_std, ttft_mean_s,
         acceptance_rate=None, accept_by_position=None, time_split=None,
         draft=None, target="target-model", backend="hf", temperature=0.8,
         max_tokens=128, seed=1234, n_prompts=2, gen_tokens_each=50):
    per_prompt = [
        {
            "prompt_idx": i, "gen_tokens": gen_tokens_each,
            "wall_s": gen_tokens_each / tokens_per_s_mean,
            "ttft_s": ttft_mean_s, "tokens_per_s": tokens_per_s_mean,
            "drafted": 0, "accepted": 0, "iterations": [],
            "draft_s": 0.0, "verify_s": 0.0, "sampling_s": 0.0,
        }
        for i in range(n_prompts)
    ]
    if time_split is None:
        time_split = {"draft_s": 0.0, "verify_s": 0.0, "sampling_s": 0.0, "other_s": 0.0}
    return {
        "run_id": run_id,
        "timestamp": "2026-07-06T10:00:00",
        "machine": MACHINE,
        "mode": mode,
        "config": {
            "draft": draft, "target": target, "backend": backend, "K": K,
            "temperature": temperature, "max_tokens": max_tokens, "seed": seed,
            "n_prompts": n_prompts, "config_name": config_name,
        },
        "per_prompt": per_prompt,
        "aggregate": {
            "tokens_per_s_mean": tokens_per_s_mean, "tokens_per_s_std": tokens_per_s_std,
            "ttft_mean_s": ttft_mean_s, "acceptance_rate": acceptance_rate,
            "accept_by_position": accept_by_position, "time_split": time_split,
            "peak_rss_bytes": 100_000, "peak_vram_bytes": None,
        },
    }


def _headline_baseline_run():
    return _run(
        "primary_baseline", mode="baseline", config_name="primary", K=None,
        tokens_per_s_mean=10.0, tokens_per_s_std=0.0, ttft_mean_s=0.1,
        time_split={"draft_s": 0.0, "verify_s": 9.0, "sampling_s": 0.8, "other_s": 0.2},
        target="Qwen/Qwen2.5-1.5B-Instruct", backend="hf",
    )


def _headline_speculative_run():
    return _run(
        "primary_speculative_k4", mode="speculative", config_name="primary", K=4,
        tokens_per_s_mean=25.0, tokens_per_s_std=1.0, ttft_mean_s=0.08,
        acceptance_rate=0.75, accept_by_position=[0.9, 0.8, 0.7, 0.6],
        time_split={"draft_s": 2.0, "verify_s": 3.0, "sampling_s": 0.5, "other_s": 0.5},
        draft="Qwen/Qwen2.5-0.5B-Instruct", target="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        backend="llama_cpp",
    )


def _sweep_baseline_run():
    return _run(
        "primary_sweep_baseline", mode="baseline", config_name="primary_sweep", K=None,
        tokens_per_s_mean=10.0, tokens_per_s_std=0.0, ttft_mean_s=0.1,
        time_split={"draft_s": 0.0, "verify_s": 9.0, "sampling_s": 0.8, "other_s": 0.2},
        target="Qwen/Qwen2.5-1.5B-Instruct", backend="hf",
    )


def _sweep_speculative_runs():
    return [
        _run("primary_sweep_k1", mode="speculative", config_name="primary_sweep", K=1,
             tokens_per_s_mean=15.0, tokens_per_s_std=0.5, ttft_mean_s=0.09,
             acceptance_rate=0.95, accept_by_position=[0.95]),
        _run("primary_sweep_k2", mode="speculative", config_name="primary_sweep", K=2,
             tokens_per_s_mean=20.0, tokens_per_s_std=0.7, ttft_mean_s=0.085,
             acceptance_rate=0.85, accept_by_position=[0.95, 0.75]),
        _run("primary_sweep_k4", mode="speculative", config_name="primary_sweep", K=4,
             tokens_per_s_mean=25.0, tokens_per_s_std=1.0, ttft_mean_s=0.08,
             acceptance_rate=0.75, accept_by_position=[0.9, 0.8, 0.7, 0.6]),
        _run("primary_sweep_k8", mode="speculative", config_name="primary_sweep", K=8,
             tokens_per_s_mean=23.0, tokens_per_s_std=1.2, ttft_mean_s=0.095,
             acceptance_rate=0.55,
             accept_by_position=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.35, 0.3]),
    ]


def _all_runs():
    return [
        _headline_baseline_run(), _headline_speculative_run(),
        _sweep_baseline_run(), *_sweep_speculative_runs(),
    ]


def _equivalence():
    return {
        "chi2": 102.34, "dof": 100, "p_value": 0.4231, "symmetric_kl": 0.000823,
        "n_tokens_speculative": 10000, "n_tokens_baseline": 10000,
        "greedy_exact_match": True, "pass": True,
        "token_counts_top": [
            [101, 500, 480], [202, 300, 310], [303, 120, 110], [404, 50, 55], [505, 10, 8],
        ],
    }


def _summary(equivalence):
    """Mirrors spec_decode.benchmark.metrics.build_summary's actual output
    shape: "runs" keyed by run_id (mode/config/aggregate only, no per_prompt);
    "speedups" one entry per speculative run; "optimal_k" one entry per group
    with >= 2 speculative runs (the K-sweep group signal)."""
    runs_by_id = {r["run_id"]: r for r in _all_runs()}
    return {
        "generated_at": "2026-07-06T12:00:00",
        "runs": {
            rid: {"mode": r["mode"], "config": r["config"], "aggregate": r["aggregate"]}
            for rid, r in runs_by_id.items()
        },
        "speedups": [
            {
                "config_name": "primary", "temperature": 0.8, "max_tokens": 128, "K": 4,
                "speculative_run_id": "primary_speculative_k4",
                "speculative_tokens_per_s": 25.0,
                "baseline_run_id": "primary_baseline", "baseline_tokens_per_s": 10.0,
                "speedup": 2.5,
            },
            {
                "config_name": "primary_sweep", "temperature": 0.8, "max_tokens": 128, "K": 1,
                "speculative_run_id": "primary_sweep_k1", "speculative_tokens_per_s": 15.0,
                "baseline_run_id": "primary_sweep_baseline", "baseline_tokens_per_s": 10.0,
                "speedup": 1.5,
            },
            {
                "config_name": "primary_sweep", "temperature": 0.8, "max_tokens": 128, "K": 2,
                "speculative_run_id": "primary_sweep_k2", "speculative_tokens_per_s": 20.0,
                "baseline_run_id": "primary_sweep_baseline", "baseline_tokens_per_s": 10.0,
                "speedup": 2.0,
            },
            {
                "config_name": "primary_sweep", "temperature": 0.8, "max_tokens": 128, "K": 4,
                "speculative_run_id": "primary_sweep_k4", "speculative_tokens_per_s": 25.0,
                "baseline_run_id": "primary_sweep_baseline", "baseline_tokens_per_s": 10.0,
                "speedup": 2.5,
            },
            {
                "config_name": "primary_sweep", "temperature": 0.8, "max_tokens": 128, "K": 8,
                "speculative_run_id": "primary_sweep_k8", "speculative_tokens_per_s": 23.0,
                "baseline_run_id": "primary_sweep_baseline", "baseline_tokens_per_s": 10.0,
                "speedup": 2.3,
            },
        ],
        "optimal_k": [
            {
                "config_name": "primary_sweep", "temperature": 0.8, "max_tokens": 128, "K": 4,
                "run_id": "primary_sweep_k4", "tokens_per_s_mean": 25.0, "speedup": 2.5,
            },
        ],
        "equivalence": equivalence,
    }


@pytest.fixture
def results_dir(tmp_path) -> Path:
    """A results/ dir with the full, self-consistent fixture set written out."""
    d = tmp_path / "results"
    d.mkdir()

    equivalence = _equivalence()
    for r in _all_runs():
        (d / f"{r['run_id']}.json").write_text(json.dumps(r))

    (d / "equivalence.json").write_text(json.dumps(equivalence))
    (d / "summary.json").write_text(json.dumps(_summary(equivalence)))
    return d


# ---------------------------------------------------------------------------
# build_report
# ---------------------------------------------------------------------------
def test_build_report_on_empty_results_dir_is_graceful(tmp_path):
    d = tmp_path / "results"
    out_path = report.build_report(results_dir=str(d))
    text = Path(out_path).read_text()

    assert "not yet run" in text
    assert "Equivalence gate" in text
    assert "K-sweep" in text


def test_build_report_headline_speedup(results_dir):
    out_path = report.build_report(results_dir=str(results_dir))
    text = Path(out_path).read_text()

    assert "primary" in text
    assert "10.00" in text          # baseline tok/s mean
    assert "25.00 ± 1.00" in text   # speculative tok/s mean ± std
    assert "2.50×" in text          # hand-computed speedup: 25.0 / 10.0
    assert "75.0%" in text          # acceptance rate


def test_build_report_sweep_table(results_dir):
    out_path = report.build_report(results_dir=str(results_dir))
    text = Path(out_path).read_text()

    assert "| 1 | 15.00 | 95.0% | 1.50× |" in text   # 15.0 / 10.0
    assert "| 2 | 20.00 | 85.0% | 2.00× |" in text   # 20.0 / 10.0
    assert "| 4 | 25.00 | 75.0% | 2.50× |" in text   # 25.0 / 10.0
    assert "| 8 | 23.00 | 55.0% | 2.30× |" in text   # 23.0 / 10.0
    assert "Optimal K = 4" in text


def test_build_report_equivalence_section(results_dir):
    out_path = report.build_report(results_dir=str(results_dir))
    text = Path(out_path).read_text()

    assert "102.34" in text     # chi2
    assert "100" in text        # dof
    assert "0.4231" in text     # p-value
    assert "0.000823" in text   # symmetric KL
    assert "exact match" in text
    assert "Overall verdict: PASS" in text


def test_build_report_latency_section(results_dir):
    out_path = report.build_report(results_dir=str(results_dir))
    text = Path(out_path).read_text()

    # time_split {2.0, 3.0, 0.5, 0.5} sums to 6.0 seconds over the run.
    assert "| draft | 2.000 | 33.3% |" in text
    assert "| verify | 3.000 | 50.0% |" in text
    assert "| sampling | 0.500 | 8.3% |" in text
    assert "| other | 0.500 | 8.3% |" in text


def test_build_report_equivalence_fallback_to_summary_copy(results_dir):
    (results_dir / "equivalence.json").unlink()
    out_path = report.build_report(results_dir=str(results_dir))
    text = Path(out_path).read_text()

    # Still available via summary.json's "equivalence" copy.
    assert "102.34" in text
    assert "Overall verdict: PASS" in text


def test_build_report_missing_equivalence_entirely_is_graceful(results_dir):
    (results_dir / "equivalence.json").unlink()
    summary = json.loads((results_dir / "summary.json").read_text())
    del summary["equivalence"]
    (results_dir / "summary.json").write_text(json.dumps(summary))

    out_path = report.build_report(results_dir=str(results_dir))
    text = Path(out_path).read_text()

    assert "Equivalence gate not yet run" in text
    # The rest of the report must still render.
    assert "2.50×" in text


# ---------------------------------------------------------------------------
# plots — each writes a nonempty PNG
# ---------------------------------------------------------------------------
def _assert_nonempty_png(path):
    assert path is not None
    p = Path(path)
    assert p.exists()
    assert p.stat().st_size > 0
    assert p.suffix == ".png"


def test_plot_throughput_vs_k(results_dir):
    _assert_nonempty_png(plots.plot_throughput_vs_k(results_dir=str(results_dir)))


def test_plot_acceptance_by_position(results_dir):
    _assert_nonempty_png(plots.plot_acceptance_by_position(results_dir=str(results_dir)))


def test_plot_speedup_bar(results_dir):
    _assert_nonempty_png(plots.plot_speedup_bar(results_dir=str(results_dir)))


def test_plot_latency_breakdown(results_dir):
    _assert_nonempty_png(plots.plot_latency_breakdown(results_dir=str(results_dir)))


def test_plot_token_frequency_overlay(results_dir):
    _assert_nonempty_png(plots.plot_token_frequency_overlay(results_dir=str(results_dir)))


def test_plot_token_frequency_overlay_missing_equivalence(results_dir, capsys):
    (results_dir / "equivalence.json").unlink()
    out = plots.plot_token_frequency_overlay(results_dir=str(results_dir))
    assert out is None
    assert "skipping" in capsys.readouterr().out


def test_plots_on_empty_results_dir_skip_gracefully(tmp_path, capsys):
    d = tmp_path / "results"
    d.mkdir()
    assert plots.plot_throughput_vs_k(results_dir=str(d)) is None
    assert plots.plot_acceptance_by_position(results_dir=str(d)) is None
    assert plots.plot_speedup_bar(results_dir=str(d)) is None
    assert plots.plot_latency_breakdown(results_dir=str(d)) is None
    assert plots.plot_token_frequency_overlay(results_dir=str(d)) is None
    assert "skipping" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# generate_all_figures
# ---------------------------------------------------------------------------
def test_generate_all_figures_full(results_dir):
    out = plots.generate_all_figures(results_dir=str(results_dir))

    assert set(out.keys()) == {
        "throughput_vs_k", "acceptance_by_position", "speedup_bar",
        "latency_breakdown", "token_frequency_overlay",
    }
    for name, path in out.items():
        _assert_nonempty_png(path)


def test_generate_all_figures_skips_missing_equivalence(results_dir, capsys):
    (results_dir / "equivalence.json").unlink()
    out = plots.generate_all_figures(results_dir=str(results_dir))

    assert out["token_frequency_overlay"] is None
    assert out["throughput_vs_k"] is not None
    assert out["acceptance_by_position"] is not None
    assert out["speedup_bar"] is not None
    assert out["latency_breakdown"] is not None
    assert "skipping" in capsys.readouterr().out
