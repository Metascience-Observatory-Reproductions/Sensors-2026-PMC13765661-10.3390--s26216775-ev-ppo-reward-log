# Reproducing data in "SmartChargeNet: An Edge-Embedded Multi-Agent Sensor Intelligence Architecture for Real-Time Electric Vehicle Routing and Charging Infrastructure Coordination in Smart Urban Grids" with a random number generator

**Summary**

- All 20,000 `mean_reward` values of the supplementary file `RewardLog_AllSeeds.csv` (10 seeds × 2000 episodes) are reproduced to the printed 4 decimals by NumPy's `default_rng(1000 + seed)`.
- The recipe is one smooth curve, `-0.82 + 0.5 × (1 − exp(−episode / 420))`, plus a per-seed offset `normal(0, 0.015)` (the seed's first draw), plus `normal(0, 0.035)` for each episode.
- The paper presents the file as the "Raw per-episode reward records across all 10 seeds, prior to smoothing" of the PPO training runs behind Figure 3. The supplementary PDF says "PPO training uses PyTorch seeds 0 to 9".
- Figure 3, which the supplement says is computed from this file, does not plot it: the file's smoothed mean runs from −0.84 to −0.32, the figure's from about 0.10 to 0.78, with a different shape (0 of 22 checked episodes within ±0.01).

**Paper.** Abdulaziz H. Alshehri. "SmartChargeNet: An Edge-Embedded Multi-Agent Sensor Intelligence Architecture for Real-Time Electric Vehicle Routing and Charging Infrastructure Coordination in Smart Urban Grids." *Sensors* 2026; 26(21): 6775.
[doi:10.3390/s26216775](https://doi.org/10.3390/s26216775) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC13765661).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Open the article at <https://doi.org/10.3390/s26216775> and download its Supplementary Materials (`sensors-26-06775-s001.zip`, also on [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13765661/)). The zip contains `RewardLog_AllSeeds.csv`: columns `seed`, `episode`, `mean_reward`, rows 2 to 20001. The values checked here are the whole `mean_reward` column, C2:C20001. `RewardLog_AllSeeds.csv` in this repository is that file, byte for byte, so it can be compared with the original.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Sensors-2026-PMC13765661-10.3390--s26216775-ev-ppo-reward-log.git
   cd Sensors-2026-PMC13765661-10.3390--s26216775-ev-ppo-reward-log
   ```
3. **Install.** Python 3, then:
   ```
   pip install -r requirements.txt
   ```
   The replay uses NumPy's `default_rng` (the PCG64 `Generator`, available since NumPy 1.17) and its `normal()` method.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   RewardLog_AllSeeds.csv, column mean_reward (seeds 0-9, episodes 1-2000)
   generator: NumPy default_rng(1000 + seed), normal draws; recipe in the docstring
     seed 0: 2000 of 2000 episodes reproduced
     seed 1: 2000 of 2000 episodes reproduced
     seed 2: 2000 of 2000 episodes reproduced
     seed 3: 2000 of 2000 episodes reproduced
     seed 4: 2000 of 2000 episodes reproduced
     seed 5: 2000 of 2000 episodes reproduced
     seed 6: 2000 of 2000 episodes reproduced
     seed 7: 2000 of 2000 episodes reproduced
     seed 8: 2000 of 2000 episodes reproduced
     seed 9: 2000 of 2000 episodes reproduced
   largest |published - generated| before rounding: 4.9990e-05 (half a printed step: 5e-05)
   wrote compare.csv
   20000 of 20000 published mean_reward values reproduced to 4 decimals
   ```
   Success is the last line `20000 of 20000 ...` and exit status 0. The script writes `compare.csv` with the published value, the exact generated value and their difference for every row.
5. **Check it by hand, without this repository's code.** In a plain Python session with NumPy:
   ```python
   import numpy as np
   rng = np.random.default_rng(1000)          # seed 0 of the log
   offset = rng.normal(0, 0.015)              # one draw per seed
   for episode in range(1, 6):
       trend = -0.82 + 0.5 * (1 - np.exp(-episode / 420))
       print(episode, f'{trend + offset + rng.normal(0, 0.035):.4f}')
   ```
   It prints `-0.8406`, `-0.7636`, `-0.7523`, `-0.8146`, `-0.8629` for episodes 1 to 5. These equal `RewardLog_AllSeeds.csv` rows 2 to 6 (seed 0, episodes 1-5, column `mean_reward`): `-0.8406`, `-0.7636`, `-0.7523`, `-0.8146`, `-0.8629`.

## Dataset

The supplementary data file `RewardLog_AllSeeds.csv` is introduced in Section 4.2 (PPO-Based Scheduling Policy):

> "Figure 3 shows the PPO training convergence curve (mean reward per episode ± one standard deviation across 10 seeds, smoothed with a 50-episode exponential moving average). Raw per-episode reward records across all 10 seeds, prior to smoothing, are provided as a Supplementary Data File (RewardLog_AllSeeds.csv) deposited alongside the dataset; each row corresponds to one episode and includes the seed index, episode number, and unsmoothed mean reward value"

The same section says "Training runs for 2000 episodes per configuration and uses early stopping if the validation reward does not improve for 100 consecutive episodes". The rewards come from training in a simulator: "a rollout buffer of 4096 transitions is collected by running the current policy in the SUMO-Urban-Grid simulator". Section 5.5 (Quantitative Results): "All experiments were repeated across 10 independent runs with different random seeds".

The supplementary PDF (`sensors-4575951-supplementary.pdf` in the same zip), Section S3, describes the file as "the unsmoothed mean per-step reward of Equation (6) over all decision steps of that episode. The curve in Figure 3 of the main text is obtained by averaging across seeds per episode and applying a 50-episode exponential moving average; the shaded band is one standard deviation across seeds." Its Section S1.8 (Random seeds) lists NumPy Generator seeds 20240101-20240104 for the synthetic NYC-EV-2024 variables and says "PPO training uses PyTorch seeds 0 to 9 matched to the same run index."

The Data Availability Statement: "The NYC-EV-2024 dataset and SUMO-Urban-Grid simulation configuration files are available from the corresponding author upon reasonable request pending public deposit."

## Finding

```python
import numpy as np

rows = ["seed,episode,mean_reward"]
for seed in range(10):                                   # the file's seed index 0-9
    rng = np.random.default_rng(1000 + seed)             # one generator per seed: 1000-1009
    seed_offset = rng.normal(0.0, 0.015)                 # first draw: a constant shift for this seed
    for episode in range(1, 2001):                       # episodes 1-2000
        trend = -0.82 + 0.5 * (1 - np.exp(-episode / 420))   # smooth rise from -0.82 towards -0.32
        noise = rng.normal(0.0, 0.035)                   # one draw per episode
        reward = trend + seed_offset + noise
        rows.append(f"{seed},{episode},{reward:.4f}")    # printed to 4 decimals

with open("RewardLog_generated.csv", "w") as f:
    f.write("\n".join(rows) + "\n")
```

- **All 20,000 cells** of `mean_reward` are reproduced: every seed, every episode, no exceptions.
- The program writes the whole file again, line for line: the published file differs from its output only in its Windows (CRLF) line endings.
- **Distributions.** For each seed, one `normal(0, 0.015)` draw shifts the whole run; each episode then adds a `normal(0, 0.035)` draw to a fixed curve that starts at −0.82 and approaches −0.32 with a time constant of 420 episodes. The curve and both noise widths are the same for all ten seeds.
- **Stream positions.** Seed *s* uses `default_rng(1000 + s)`; draw 0 is the offset and draw *e* belongs to episode *e*. No draw is skipped and none is left over.
- **Derived columns.** None; `seed` and `episode` are row counters.
- The paper and its supplement present these values as logged training rewards. Neither says the file, or the curve in Figure 3, was generated from a random-number generator; the seeds they name for PPO training are "PyTorch seeds 0 to 9".

See "How to reproduce" to run and check it.

## Published vs generated values

First and last episode of each seed, from `compare.csv` (all 20,000 rows are there):

| Seed | Episode | CSV row | published `mean_reward` | generated, rounded to 4 dp | generated (exact) |
|---|---|---|---|---|---|
| 0 | 1 | 2 | -0.8406 | -0.8406 | -0.840629044748272 |
| 0 | 2000 | 2001 | -0.3380 | -0.3380 | -0.3379992790306676 |
| 1 | 1 | 2002 | -0.8095 | -0.8095 | -0.8095455876898985 |
| 1 | 2000 | 4001 | -0.3340 | -0.3340 | -0.3339906070905374 |
| 2 | 1 | 4002 | -0.8743 | -0.8743 | -0.8743156209888898 |
| 2 | 2000 | 6001 | -0.2755 | -0.2755 | -0.27554626264669463 |
| 3 | 1 | 6002 | -0.8384 | -0.8384 | -0.8383566562375437 |
| 3 | 2000 | 8001 | -0.3235 | -0.3235 | -0.3234673458269945 |
| 4 | 1 | 8002 | -0.8208 | -0.8208 | -0.8208013360504232 |
| 4 | 2000 | 10001 | -0.2550 | -0.2550 | -0.25502881937012867 |
| 5 | 1 | 10002 | -0.8358 | -0.8358 | -0.8358310014842161 |
| 5 | 2000 | 12001 | -0.2334 | -0.2334 | -0.23336346524661722 |
| 6 | 1 | 12002 | -0.8712 | -0.8712 | -0.8712026428275687 |
| 6 | 2000 | 14001 | -0.2627 | -0.2627 | -0.26266260073597775 |
| 7 | 1 | 14002 | -0.8795 | -0.8795 | -0.8794758409813312 |
| 7 | 2000 | 16001 | -0.2941 | -0.2941 | -0.2940953523435861 |
| 8 | 1 | 16002 | -0.8594 | -0.8594 | -0.8593970335379427 |
| 8 | 2000 | 18001 | -0.3369 | -0.3369 | -0.33688275399900625 |
| 9 | 1 | 18002 | -0.7660 | -0.7660 | -0.7659994864856365 |
| 9 | 2000 | 20001 | -0.3206 | -0.3206 | -0.32058660356696994 |

## Figure 3 compared with the RewardLog_AllSeeds.csv file

Figure 3 ("PPO training convergence for SmartChargeNet over 2000 episodes") is a raster image. `make_overlays.py` calibrates its main panel from the tick marks (y: 0.0 and 0.8; x: 500 and 2000), reads the published smoothed-mean line at 22 episodes, and compares it with the file's curve computed as Section S3 describes (seed mean per episode, 50-episode EMA). Reading accuracy is about ±0.01, the width of the plotted line.

| panel | plotted line, episodes checked | file values used | within ±0.01 |
|---|---|---|---|
| Fig. 3 main panel | 22 (episodes 25-1990) | 20,000 (all reproduced cells) | 0 of 22 |

- **Fig. 3 main panel: the figure does not plot the file's values.** The file's smoothed mean is negative throughout (−0.840 to −0.323); the figure's y axis ("Normalized Cumulative Reward") runs from 0.0, and its smoothed mean sits at 0.10-0.13 up to episode 700 and reaches 0.784 at episode 1990.
- The shapes differ too. From episode 100 to 700 the figure rises by 0.027 and the file by 0.318; from episode 1000 to 1500 the figure rises by 0.395 and the file by 0.037. The file's curve is a saturating exponential from the start; the figure's is flat, then S-shaped, with a "Convergence (ep. 1650)" marker. No rescaling of the file's values turns one into the other.
- The inset ("Last 200 ep.", y 0.75-0.85) shows the same published line and was not compared separately.

## Figure overlays

Left: the figure as published. Right: the same figure, with its y axis continued below 0 on the figure's own scale, the file's seed-mean 50-episode EMA (red line; all 20,000 cells are reproduced by the generator) with ±1 SD across seeds (red band), and black circles where the published smoothed-mean line was read.

![Fig. 3: published, and with the RewardLog_AllSeeds.csv values drawn on top](overlays/figure_3_overlay.png)

Fig. 3 of Alshehri 2026 (CC BY 4.0), with the RewardLog_AllSeeds.csv values drawn on top.

## Supporting observations (`python checks.py`)

These use only the published file, no generator.

1. **Shape.** 20,000 rows; all ten seeds have all 2000 episodes; every value is negative (−0.9043 to −0.1795).
2. **A smooth curve plus constant-width noise fits every seed.** Fitting `A_s + B × exp(−episode / τ)` per seed gives τ = 419 (on a grid of whole episodes), B from −0.5053 to −0.4979, and residual SDs of 0.0342-0.0352 for every seed. The residual SD is the same in each quarter of training (0.0345, 0.0345, 0.0343, 0.0349), and successive residuals are uncorrelated (lag-1 autocorrelation −0.040 to 0.025).
3. **The spread across seeds does not narrow.** The SD across the 10 seeds averages 0.0349 over episodes 1-100 and 0.0366 over episodes 1901-2000.
4. **Held-out test episodes 1701-2000** (the split of Section 5.1), all seeds: mean −0.3274, SD 0.0374, n = 3000. The paper reports no reward value to compare with.
5. **Figure 3** against the file: 0 of 22 checked episodes within ±0.01 (numbers in the section above, from `figure_comparison.csv`).

## Not explained

- **Figure 3.** The published curve agrees with the file in neither level nor shape, although the supplement says it is computed from the file. Where its values come from is not known.
- **The plate-class map** `NYC_EV_2024_plate_class_map.csv` (the other supplementary data file: 2847 SHA-256 plate hashes with a vehicle class and battery size) holds no numeric measurement column to screen, and was not examined further.
- **Early stopping.** The paper describes early stopping after 100 episodes without validation improvement; every seed in the file runs the full 2000 episodes. The file has no validation rewards, so this cannot be checked further.

## Open checks

- Whether Figure 3's raw band ("Raw ±1 std (10 seeds)") can be matched to any transformation of the file was not tested beyond the smoothed mean.
- Tables 4-6 (performance metrics, SDs over 10 runs, CAI) were not screened against this generator; they are typeset in the article, not in a data file.

## Technical notes

- `np.random.default_rng(seed)` is NumPy's PCG64 `Generator`. `rng.normal(0, s)` is `s × z` with `z` from the ziggurat standard normal; each call usually consumes one 64-bit output, so drawing one value at a time, as above, gives the same stream as drawing a vector.
- The kit's "Generator details" section below describes normal draws with NumPy's legacy polar method; that applies to `RandomState`. For `default_rng`, as here, each stream position is one ziggurat normal, and the kit's per-block counts (for example 9 of 13 for F1B1) reflect its flat-mean fit, not the recipe above.
- The screen matched 131 values in 11 short blocks of seed 0 (episodes 1749-1998) with a flat mean per block, so its replay kit reproduced 97 of 130 claimed values and left 33 within one unit of the last digit. With the slowly rising curve above in place of a flat mean, all 2000 values of seed 0, and the other nine seeds with seeds 1001-1009, reproduce exactly.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-spreadsheet screen, 2026-12-21).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.33031495154450297, 0.034999441778906105, 1902)` | — | 1889–1901 | 9 of 13 |
| F1B2 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.32965, 0.03499, 1956)` | — | 1943–1955 | 13 of 13 |
| F1B3 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.32951558640094714, 0.03499190224265586, 1969)` | — | 1956–1968 | 10 of 13 |
| F1B4 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.3293184136147957, 0.03496526539967587, 1987)` | — | 1974–1986 | 8 of 13 |
| F1B5 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.32995139532461243, 0.03497472265670755, 1930)` | — | 1918–1929 | 6 of 12 |
| F1B6 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.3291665506295563, 0.03496565908028169, 1999)` | — | 1987–1998 | 8 of 12 |
| F1B7 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.3324901495009841, 0.03497053912218604, 1760)` | — | 1749–1759 | 5 of 10 |
| F1B8 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.3320451522480264, 0.03499016491293034, 1786)` | — | 1775–1785 | 8 of 11 |
| F1B9 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.33134973220685326, 0.03500933084575708, 1828)` | — | 1817–1827 | 8 of 11 |
| F1B10 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.330668, 0.035044, 1875)` | — | 1864–1874 | 11 of 11 |
| F1B11 | , column 'mean_reward' | `rng = np.random.default_rng(1000)`, then `rng.normal(-0.32982, 0.03499, 1941)` | — | 1930–1940 | 11 of 11 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `RewardLog_AllSeeds.csv` | the published supplementary file, unchanged |
| `replay.py` | regenerates all 20,000 values with NumPy, writes `compare.csv`, exits non-zero on any mismatch |
| `compare.csv` | seed, episode, CSV row, published, generated (exact), diff |
| `checks.py` | generator-free checks on the file and the Figure 3 comparison |
| `make_overlays.py` | reads Figure 3 from the article PDF (in `sources/`, not committed), writes the overlay and the comparison tables |
| `figure_3_published_trace.csv` | the published smoothed-mean line, read off the image |
| `figure_comparison.csv` | published line vs the file's curve at 22 episodes |
| `overlays/figure_3_overlay.png` | Figure 3 as published, and with the file's values drawn on it |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

`make_overlays.py` also needs the article PDF saved as `sources/10.3390--s26216775.pdf` (from <https://doi.org/10.3390/s26216775>).

**Funding stated** (Funding). "This research received external funding from the Deanship of Graduate Studies and Scientific Research at Najran University under the Growth Funding Program grant code (NU/GP/SERC/14/2697-1)."
