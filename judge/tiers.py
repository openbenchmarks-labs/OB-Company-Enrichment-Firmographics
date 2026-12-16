"""Success rate and statistical tiers for a graded run.

Each company's score is `correct_field_yield_pct` from `graded.json`: the share of the key's fields a setup got right
(a field the key leaves blank is not scored; a missing answer is wrong). A setup's success rate is the mean of those
scores over the companies, each company weighted equally; a company with no score counts as 0.

Tiers come from a paired bootstrap over the companies. All setups are compared on the same resampled companies: draw
the companies with replacement (10,000 times), take the mean gap between two setups on each draw, and use the 2.5th
and 97.5th percentiles of those gaps as the 95% interval. The highest-scoring setup starts Tier 1, and every setup whose
interval against it includes zero joins that tier; the next tier starts from the best setup left. Intervals are not
corrected for multiple comparisons. The random draws are seeded from `--seed`, so a rerun gives the same tiers.

Usage: python -m judge.tiers runs/my-run/graded.json [--setups a,b,c] [--seed LABEL] [--reps 10000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METRIC = "correct_field_yield_pct"


def _fnv1a(label: str) -> int:
    h = 0x811C9DC5
    for ch in label:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def _rng(label: str):
    """xoshiro128** seeded by splitmix32, returning floats in [0, 1)."""
    x = _fnv1a(label)

    def splitmix() -> int:
        nonlocal x
        x = (x + 0x9E3779B9) & 0xFFFFFFFF
        z = x
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        return (z ^ (z >> 16)) & 0xFFFFFFFF

    s = [splitmix() for _ in range(4)]
    rotl = lambda v, k: ((v << k) | (v >> (32 - k))) & 0xFFFFFFFF

    def nxt() -> float:
        r = (rotl((s[1] * 5) & 0xFFFFFFFF, 7) * 9) & 0xFFFFFFFF
        t = (s[1] << 9) & 0xFFFFFFFF
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 11)
        return r / 4294967296

    return nxt


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks."""
    pos = (len(sorted_values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def scores(graded: dict, setups: list[str] | None) -> tuple[list[str], dict[str, list[float]]]:
    """Companies (sorted) and each setup's per-company score in that order."""
    companies = sorted({case["case_slug"] for case in graded["cases"]})
    per: dict[str, dict[str, float]] = {}
    for run in graded["runs"]:
        setup = run["provider_slug"]
        if setups and setup not in setups:
            continue
        value = next((m.get("metric_value") for m in run["metrics"] if m["metric_name"] == METRIC), None)
        per.setdefault(setup, {})[run["case_slug"]] = float(value or 0)
    return companies, {s: [v.get(c, 0.0) for c in companies] for s, v in per.items()}


def tiers(companies: list[str], by_setup: dict[str, list[float]], seed: str, reps: int):
    n = len(companies)
    nxt = _rng(seed)
    draws = [[int(nxt() * n) for _ in range(n)] for _ in range(reps)]

    def gap_ci(a: list[float], b: list[float]) -> tuple[float, float, float]:
        d = [x - y for x, y in zip(a, b)]
        means = sorted(sum(d[i] for i in draw) / n for draw in draws)
        return _mean(d), _percentile(means, 0.025), _percentile(means, 0.975)

    left = sorted(by_setup, key=lambda s: (-_mean(by_setup[s]), s))
    tier_of, vs_leader, tier = {}, {}, 0
    while left:
        tier += 1
        lead = left.pop(0)
        tier_of[lead] = tier
        for setup in list(left):
            gap, lo, hi = gap_ci(by_setup[lead], by_setup[setup])
            if not (lo > 0 or hi < 0):
                tier_of[setup] = tier
                vs_leader[setup] = (lead, gap, lo, hi)
                left.remove(setup)
            elif setup not in vs_leader:
                vs_leader[setup] = (lead, gap, lo, hi)
    return tier_of, vs_leader


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("graded", type=Path, help="graded.json written by `harness.run grade`")
    parser.add_argument("--setups", help="Comma-separated setups (default: every setup in the file)")
    parser.add_argument("--seed", default="correct_field_yield_pct|v1", help="Label that seeds the random draws")
    parser.add_argument("--reps", type=int, default=10_000, help="Bootstrap resamples")
    args = parser.parse_args()
    graded = json.loads(args.graded.read_text())
    companies, by_setup = scores(graded, args.setups.split(",") if args.setups else None)
    tier_of, vs_leader = tiers(companies, by_setup, args.seed, args.reps)
    print(f"{len(companies)} companies, {args.reps:,} resamples\n")
    print(f"{'setup':28s} {'tier':>4s} {'success':>8s}   gap to tier leader (95% interval)")
    for setup in sorted(by_setup, key=lambda s: (tier_of[s], -_mean(by_setup[s]), s)):
        line = f"{setup:28s} {tier_of[setup]:>4d} {_mean(by_setup[setup]):>7.1f}%"
        if setup in vs_leader and vs_leader[setup][0] != setup and tier_of[vs_leader[setup][0]] == tier_of[setup]:
            lead, gap, lo, hi = vs_leader[setup]
            line += f"   {gap:.2f} vs {lead} ({lo:.2f} to {hi:.2f})"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
