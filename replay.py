"""Regenerate every mean_reward value of RewardLog_AllSeeds.csv with NumPy and compare.

The supplementary file has 20,000 rows: seed 0-9, episode 1-2000, mean_reward printed to
4 decimals. For each seed s the values equal

    rng = np.random.default_rng(1000 + s)
    seed_offset = rng.normal(0, 0.015)                  # draw 0
    reward(e) = -0.82 + 0.5 * (1 - exp(-e / 420)) + seed_offset + rng.normal(0, 0.035)
                                                        # draw e, episode e = 1..2000

rounded to 4 decimals. Writes compare.csv (published, generated, diff for every row) and exits
non-zero unless every published value equals the generated value rounded to 4 decimals.
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_SEEDS = 10
N_EPISODES = 2000


def generate():
    """Return {(seed, episode): unrounded generated reward}."""
    out = {}
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(1000 + seed)
        seed_offset = rng.normal(0.0, 0.015)
        for episode in range(1, N_EPISODES + 1):
            trend = -0.82 + 0.5 * (1 - np.exp(-episode / 420))
            noise = rng.normal(0.0, 0.035)
            out[(seed, episode)] = float(trend + seed_offset + noise)
    return out


def main():
    gen = generate()
    rows = []
    n_ok = n_bad = 0
    with open(HERE / "RewardLog_AllSeeds.csv", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            seed, episode = int(r["seed"]), int(r["episode"])
            text = r["mean_reward"]
            pub = float(text)
            g = gen[(seed, episode)]
            ok = f"{g:.4f}" == text
            n_ok += ok
            n_bad += not ok
            d = pub - g
            rows.append({
                "csv_row": i + 2,            # spreadsheet row (row 1 is the header)
                "seed": seed,
                "episode": episode,
                "published": text,
                "generated": repr(g),
                "diff": "0" if d == 0 else f"{d:.2e}",
            })
    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    missing = len(gen) - len(rows)
    maxdiff = max(abs(float(r["published"]) - float(r["generated"])) for r in rows)
    print("RewardLog_AllSeeds.csv, column mean_reward (seeds 0-9, episodes 1-2000)")
    print("generator: NumPy default_rng(1000 + seed), normal draws; recipe in the docstring")
    for seed in range(N_SEEDS):
        k = sum(1 for r in rows if r["seed"] == seed
                and f"{float(r['generated']):.4f}" == r["published"])
        print(f"  seed {seed}: {k} of {N_EPISODES} episodes reproduced")
    print(f"largest |published - generated| before rounding: {maxdiff:.4e} (half a printed step: 5e-05)")
    print("wrote compare.csv")
    print(f"{n_ok} of {len(rows)} published mean_reward values reproduced to 4 decimals")
    if n_bad or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
