# Code for "Adaptive Continuum-Armed Bandits under Hölder Gap Drift" (AAAI-27)

This code produces the experiment of the paper. It tunes MDBE's constant c0 (Nguyen, Gaucher
and Vernade, NeurIPS 2025), runs MDBE, BinningUCB and uniform play on the
moving quadratic peak of the paper's Example, and checks the fast MDBE
implementation against a literal one written from the pseudocode of that
paper.

## Installation

Python 3.10 or later, then

    pip install -r requirements.txt

The paper's numbers were produced on Windows 11 with Python 3.11.9,
NumPy 2.3.5, Numba 0.63.1, SciPy 1.16.3 and Matplotlib 3.10.7.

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
   every output, on the moving peak and on the stationary tuning peaks (the
   check reported in Appendix D of the extended version):

       python verify_optimized_mdbe_code.py --horizon 20000 --seed 42 --trials 2 --c0 0.3 0.6 0.65 0.7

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
calibrated on environments
without any change, so that false alarms are rare. A tuning run uses a
stationary peak whose location is drawn uniformly from [0.1, 0.9] for each
run; every restart there is a false alarm. A candidate c0 passes if at most
k_max = ⌈X·N⌉ − 1 of its N runs restart (k_max = 0 for X = 0.1, N = 10). The
tuning seeds differ from the experiment seeds, so the moving peak plays no
part in the choice. The constant of the analysis is also run in full on the
same peaks, as a reference row of `tuning.csv`.

## What the programs do

`run_experiment.py`

* With `--tune`, tunes c0 as described above.
* Runs MDBE, BinningUCB and uniform play on the moving peak
  mu_t(x) = 1 - (1/2)(x - x*(t/T))^2 with x*(u) = 1/2 + 0.4 sin(2πu) and
  Bernoulli rewards. BinningUCB splits [0, 1] into
  K = floor((T / log T)^(1/3)) bins and plays the midpoint of the bin with
  the largest index mean + sqrt(log T / n), never restarting, as in the
  released code of Nguyen et al.
* Computes the two bounds plotted in Figure 1(b) for the class
  H_T(2, 1.44π²).
* Writes into the output folder:

  | File | Content |
  |---|---|
  | `log.txt` | the log printed on screen, ending with the summary table |
  | `tuning.csv` | one row per evaluated c0 in the order evaluated (restarted runs, pass or fail, selected), plus the reference row |
  | `runs.csv` | one row per run: final regret, expected regret of uniform play, restarts, evictions |
  | `summary.csv` | per algorithm and horizon: mean, standard deviation and 95% confidence half-width of the final regret, mean ratio to uniform play's expected regret, and paired comparisons (MDBE against uniform play, BinningUCB against MDBE: runs won and two-sided Wilcoxon signed-rank p-value) |
  | `trajectories.csv` | mean and standard deviation of the cumulative regret at the largest horizon (Figure 1(a)) |
  | `bounds.csv` | the two bounds of Figure 1(b) |
  | `quadratic_peak_results.pdf`, `.png` | Figure 1 of the paper |
  | `config.json` | parameters, package versions and running times |

`verify_optimized_mdbe_code.py` runs the fast kernel (`nsb/mdbe.py`) and the
literal implementation (`nsb/mdbe_literal.py`) with the same random streams,
on the moving peak and on the stationary tuning peaks, and compares the
action of every round, the regret, the restart rounds, and the numbers of
evictions, replays and blocks.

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
| `nsb/bounds.py` | the lower and upper bounds of Figure 1(b) |
| `nsb/figures.py` | Figure 1 |

## License

The code in this folder is released under the MIT License:

    MIT License

    Copyright (c) 2026 Faiz Akhtar, Monosij Roy and Sujit Gujar

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

