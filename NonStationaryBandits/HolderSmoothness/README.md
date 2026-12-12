# Code for "Adaptive Continuum-Armed Bandits under Hölder Gap Drift" (AAAI-27)

This code produces the experiment of the paper: Section 6, Figure 2, and
Section D of the supplement. It tunes MDBE's constant c0 (Nguyen, Gaucher
and Vernade, NeurIPS 2025), runs MDBE, BinningUCB and uniform play on the
moving quadratic peak of the paper's Example, and checks the fast MDBE
implementation against a literal one written from the pseudocode of that
paper.

## Installation

Python 3.10 or later, then

    pip install -r requirements.txt

The paper's numbers were produced on Windows 11 with Python 3.11.9,
NumPy 2.3.5, Numba 0.63.1, SciPy 1.16.3 and Matplotlib 3.10.7 (the versions
are also recorded in `results/config.json`).

## Commands used for the paper

1. Tuning and experiment (the run reported in the paper):

       python run_experiment.py --horizon 10000000 --seed 42 --trials 10 --tune 0.1

   This first tunes c0 on stationary quadratic peaks at T = 10^7: it scans
   c0 = 0.10, 0.15, 0.20, ... in increasing order and selects the first
   (smallest) value for which fewer than 0.1 × 10 of the 10 tuning runs
   restart, that is, no run restarts. The selected value is printed in the
   log and marked in `tuning.csv`; call it C0 below (C0 = 0.65 in the reported
   run). It then runs the three
   algorithms on the moving peak at the horizons 10^4, 3·10^4, 10^5, ...,
   10^7, with 10 runs per algorithm and horizon.

2. Experiment only, with the tuned constant (gives the same experiment
   results as command 1, without the tuning):

       python run_experiment.py --horizon 10000000 --seed 42 --trials 10 --c0 C0

3. Check that the fast MDBE kernel agrees with the literal implementation on
   every output, on the moving peak and on the stationary tuning peaks:

       python verify_optimized_mdbe_code.py --horizon 20000 --seed 42 --trials 2 --c0 0.3 C0

   It prints `ALL OUTPUTS AGREE` and exits with status 0 when every output
   agrees. The literal implementation is slow (about 3 minutes per run at
   T = 20,000 when c0 is large enough that the run never restarts), so keep
   the horizon moderate.

Options of `run_experiment.py` (`--help` lists them all):

| Option | Default | Meaning |
|---|---|---|
| `--tune X` / `--c0 C` | | tune c0 with target false-restart frequency X, or use C |
| `--tune-trials N` | `--trials` | tuning runs per candidate c0 |
| `--c0-range LO HI` | `0.1 2.0` | range searched |
| `--precision P` | `0.05` | grid step of the search; the result is a multiple of P |
| `--search scan\|bisect` | `scan` | increasing scan or bisection (see below) |
| `--workers W` | CPUs − 1 | worker processes |
| `--out DIR` | `results` | output folder |

## How c0 is tuned

With the constant of the MDBE analysis, c0 = 3 + 7(e − 1)√2 ≈ 20.01, MDBE
evicts nothing at these horizons and plays uniformly. c0 is therefore
calibrated the way change-detection thresholds usually are: on environments
without any change, so that false alarms are rare. A tuning run uses a
stationary peak whose location is drawn uniformly from [0.1, 0.9] for each
run; every restart there is a false alarm. A candidate c0 passes if at most
k_max = ⌈X·N⌉ − 1 of its N runs restart (k_max = 0 for X = 0.1, N = 10). The
tuning seeds differ from the experiment seeds, so the moving peak plays no
part in the choice. The constant of the analysis is also run in full on the
same peaks, as a reference row of `tuning.csv`.

Evaluating one c0 is made cheap in two ways that cannot change its outcome:

* a run stops at its first restart;
* the runs of a c0 stop as soon as k_max + 1 of them have restarted: the
  candidate has then failed, so the runs still in progress are killed and
  the others are not started. `tuning.csv` then reports `>k_max` restarted
  runs rather than an exact count, so that the file does not depend on the
  number of workers.

A failing c0 is therefore cheap (low values restart within the first few
blocks), while a passing c0 costs N full runs, because a run that never
restarts goes through all T rounds. This decides the search order:

* `scan` (default) tests c0 in increasing order and stops at the first pass,
  so it makes exactly one passing evaluation.
* `bisect` needs fewer evaluations (about log2((HI − LO)/P)), but about half
  of them pass. At T = 10^5 both orders select the same value, and bisection
  made three passing evaluations instead of one. Use it when the
  answer is far above LO and passing runs are cheap (small T).

Both assume that passing is monotone in c0 (a larger c0 raises the eviction
threshold); under that assumption they return the same grid value. Every
candidate uses the same tuning seeds, so all candidates see the same peaks
and random numbers.

## What the programs do

`run_experiment.py`

* With `--tune`, tunes c0 as described above.
* Runs MDBE, BinningUCB and uniform play on the moving peak
  mu_t(x) = 1 - (1/2)(x - x*(t/T))^2 with x*(u) = 1/2 + 0.4 sin(2πu) and
  Bernoulli rewards. BinningUCB splits [0, 1] into
  K = floor((T / log T)^(1/3)) bins and plays the midpoint of the bin with
  the largest index mean + sqrt(log T / n), never restarting, as in the
  released code of Nguyen et al.
* Computes the two bounds plotted in Figure 2(b) for the class
  H_T(2, 1.44π²): the minimax lower bound with explicit constants
  (supplement, Theorem C.5) and MDBE's upper bound of Theorem 5.4, evaluated
  with the explicit part of the constant of Nguyen et al.'s Theorem 2
  (supplement, Section D).
* Writes into the output folder:

  | File | Content |
  |---|---|
  | `log.txt` | the log printed on screen, ending with the summary table |
  | `tuning.csv` | one row per evaluated c0 in the order evaluated (restarted runs, pass or fail, selected), plus the reference row |
  | `runs.csv` | one row per run: final regret, expected regret of uniform play, restarts, evictions |
  | `summary.csv` | per algorithm and horizon: mean, standard deviation and 95% confidence half-width of the final regret, mean ratio to uniform play's expected regret, and paired comparisons (MDBE against uniform play, BinningUCB against MDBE: runs won and two-sided Wilcoxon signed-rank p-value) |
  | `trajectories.csv` | mean and standard deviation of the cumulative regret at the largest horizon (Figure 2(a)) |
  | `bounds.csv` | the two bounds of Figure 2(b) |
  | `quadratic_peak_results.pdf`, `.png` | Figure 2 of the paper; the PDF draws all text as outlines and embeds no font, since AAAI forbids CID (Identity-H) and Type 3 fonts |
  | `config.json` | parameters, package versions and running times |

`verify_optimized_mdbe_code.py` runs the fast kernel (`nsb/mdbe.py`) and the
literal implementation (`nsb/mdbe_literal.py`) with the same random streams,
on the moving peak and on the stationary tuning peaks, and compares the
action of every round, the regret, the restart rounds, and the numbers of
evictions, replays and blocks; it also checks that the kernel, stopped at
its first restart as in tuning, stops at the literal first restart. The
literal implementation computes the probability of each bin from the full
sampling distribution of Algorithm 2 and the challengers from the recorded
active sets of every round in the window, as in the definitions; the fast
kernel uses two shortcuts that do not change any output (a bound on the
eviction statistic that skips windows which cannot trigger an eviction, and
a rule that limits the challengers to be tested). The module docstring of
`nsb/mdbe.py` proves both exact.

## Files

| File | Content |
|---|---|
| `nsb/rng.py` | xoshiro256** random number generator and seeding |
| `nsb/environment.py` | the moving quadratic peak and its stationary version |
| `nsb/mdbe.py` | fast MDBE kernel |
| `nsb/mdbe_literal.py` | literal MDBE (slow; verification only) |
| `nsb/baselines.py` | BinningUCB and uniform play |
| `nsb/runs.py` | a single run, and parallel execution of many runs with early stopping |
| `nsb/tuning.py` | tuning of c0 |
| `nsb/bounds.py` | the lower and upper bounds of Figure 2(b) |
| `nsb/figures.py` | Figure 2 |

## Reproducibility

* Every run draws its four random streams (reward noise, environment,
  policy, replay schedule) from a NumPy `SeedSequence` of
  (seed, purpose, horizon, trial index), where the purpose separates tuning
  runs from experiment runs. Runs with the same horizon and trial index give
  every algorithm the same reward noise (common random numbers), and tuning
  runs do not depend on the candidate c0.
* The random numbers come from xoshiro256** in integer arithmetic, so they
  are the same on every platform, and the results do not depend on the
  number of worker processes, including when tuning runs are stopped early.
  The only platform-dependent operations are the system's `sin` and `log`,
  which may differ in the last bit; importance-weighted reward sums are
  integers, so such a difference could change a decision only in a tie
  between a sum and an irrational threshold, which does not occur in
  practice.
* Apart from the timing columns (`seconds` in `runs.csv` and `tuning.csv`,
  `mean_seconds` in `summary.csv`, `tuning_seconds` and `wall_clock_seconds`
  in `config.json`), the progress lines of `log.txt`, and the Python,
  package, platform and folder information, a run with the same arguments
  reproduces every output file. We checked this with 1 and 2 workers.

## Running time

A run that restarts is cheap: its blocks stay short. A run that never
restarts goes through all T rounds, and on a stationary peak MDBE's blocks
then grow to 8^7 and 8^8 rounds, which makes its eviction test expensive.
On one core of our machine (Intel Core i5-13500), one such run took about
4 seconds at T = 3·10^5, 20 to 45 seconds at T = 10^6, and 34 to 45 minutes
at T = 10^7 (the MDBE runs on the moving peak; a passing tuning evaluation,
10 full runs on stationary peaks with 19 workers, took 74 minutes). The
paper's command took 2.3 hours with 19 workers, 1.6 of them for tuning. Its
cost is about one passing tuning evaluation (10 full runs at T = 10^7) plus the
10 MDBE runs at T = 10^7 of the experiment, divided by the number of
workers; failing candidates and the other horizons add comparatively little.
With `--workers 10` or more, each of the two parts takes about as long as
its slowest run.
