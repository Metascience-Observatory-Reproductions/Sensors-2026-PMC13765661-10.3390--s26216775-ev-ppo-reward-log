"""Consistency checks on RewardLog_AllSeeds.csv that use no random-number generator.

Reads RewardLog_AllSeeds.csv and figure_comparison.csv (written by make_overlays.py from the
published Figure 3) and prints numbered observations.
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load():
    vals = np.full((10, 2000), np.nan)
    n_rows = 0
    with open(HERE / "RewardLog_AllSeeds.csv", newline="") as f:
        for r in csv.DictReader(f):
            vals[int(r["seed"]), int(r["episode"]) - 1] = float(r["mean_reward"])
            n_rows += 1
    return vals, n_rows


def ema(x, span=50):
    a = 2 / (span + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def main():
    y, n_rows = load()
    e = np.arange(1, 2001)

    print("1. Shape of the file.")
    print(f"   {n_rows} rows; every seed 0-9 has all episodes 1-2000: {not np.isnan(y).any()}")
    print(f"   every value is negative: {(y < 0).all()}; range {y.min():.4f} to {y.max():.4f}")

    print("2. A smooth exponential curve plus constant-width noise describes every seed.")
    print("   Fit, per seed s: reward = A_s + B * exp(-episode / tau) (least squares, tau on a grid of 1).")
    best = None
    for tau in range(100, 1001):
        x = np.exp(-e / tau)
        sse = 0.0
        for s in range(10):
            A = np.c_[np.ones(2000), x]
            c, res, _, _ = np.linalg.lstsq(A, y[s], rcond=None)
            sse += float(res[0])
        if best is None or sse < best[1]:
            best = (tau, sse)
    tau = best[0]
    x = np.exp(-e / tau)
    Bs, As, sds = [], [], []
    resid = np.zeros_like(y)
    for s in range(10):
        A = np.c_[np.ones(2000), x]
        c = np.linalg.lstsq(A, y[s], rcond=None)[0]
        As.append(c[0])
        Bs.append(c[1])
        resid[s] = y[s] - A @ c
        sds.append(resid[s].std(ddof=2))
    print(f"   best tau = {tau}; B per seed {min(Bs):.4f} to {max(Bs):.4f}; "
          f"A per seed {min(As):.4f} to {max(As):.4f}")
    print(f"   residual SD per seed {min(sds):.4f} to {max(sds):.4f}")
    q = [resid[:, :500].std(), resid[:, 500:1000].std(), resid[:, 1000:1500].std(), resid[:, 1500:].std()]
    print("   residual SD by quarter of training (episodes 1-500, 501-1000, 1001-1500, 1501-2000): "
          + ", ".join(f"{v:.4f}" for v in q))
    ac = [np.corrcoef(resid[s, :-1], resid[s, 1:])[0, 1] for s in range(10)]
    print(f"   lag-1 autocorrelation of the residuals per seed: {min(ac):.3f} to {max(ac):.3f}")

    print("3. The spread across seeds does not narrow during training.")
    sd_ep = y.std(axis=0, ddof=1)
    print(f"   SD across the 10 seeds, averaged over episodes 1-100: {sd_ep[:100].mean():.4f}; "
          f"1901-2000: {sd_ep[1900:].mean():.4f}")

    print("4. Held-out test episodes 1701-2000 (Section 5.1 split), all seeds:")
    t = y[:, 1700:]
    print(f"   mean {t.mean():.4f}, SD {t.std(ddof=1):.4f}, n = {t.size}")

    print("5. Figure 3 against the file (figure_comparison.csv; published line read off the image).")
    mean = ema(y.mean(axis=0))
    rows = list(csv.DictReader(open(HERE / "figure_comparison.csv", newline="")))
    agree = sum(int(r["within_tolerance"]) for r in rows)
    print(f"   {agree} of {len(rows)} checked episodes: published smoothed mean within "
          f"±{rows[0]['tolerance']} of the file's seed-mean 50-episode EMA")
    for r in rows:
        if int(r["episode"]) in (100, 700, 1000, 1500, 1990):
            print(f"   episode {r['episode']:>4}: figure {r['published_smoothed_mean']:>7}, "
                  f"file {r['file_smoothed_mean']:>7}")
    pub = {int(r["episode"]): float(r["published_smoothed_mean"]) for r in rows}
    print(f"   change from episode 100 to 700: figure {pub[700] - pub[100]:+.3f}, "
          f"file {mean[699] - mean[99]:+.3f}")
    print(f"   change from episode 1000 to 1500: figure {pub[1500] - pub[1000]:+.3f}, "
          f"file {mean[1499] - mean[999]:+.3f}")
    print(f"   file's EMA range: {mean.min():.3f} to {mean.max():.3f}; figure's y axis: 0.0 to 0.8+ "
          f"(\"Normalized Cumulative Reward\")")


if __name__ == "__main__":
    main()
