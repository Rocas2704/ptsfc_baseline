# How we work (3 people, one submission every Wednesday)

The goal is a submission that is (1) on time, (2) produced by reviewed code, and (3) traceable, and
model changes that are justified by evidence that was fixed *before* looking at the result.

## Roles – rotate every week

| Role | Responsibility |
|---|---|
| **Operator** | Tuesday preview run, Wednesday `--final` run, upload, commit `submissions/<date>/`, run `evaluate_submissions.py` the following week. |
| **Modeller** | Develops at most **one** model change on a branch and opens a PR with the evidence (see below). |
| **Reviewer** | Reviews and merges PRs before the freeze; checks that the evidence follows the rules below. Reviewer ≠ author. |

Suggested rotation (edit as you like):

| Week (forecast date) | Operator | Reviewer | Modeller |
|---|---|---|---|
| 2026-12-02 | Daniel | Rodrigo | Carolin |
| 2026-12-09 | Carolin | Daniel | Rodrigo |
| 2026-12-16 | Rodrigo | Carolin | Daniel |

With three people the reviewer can also be the second modeller; the only hard rule is that nobody
merges their own model change.

## Weekly schedule

| When | What | Who |
|---|---|---|
| Wed (after submitting) | Push `submissions/<date>/`. Write the week's entry in `docs/DECISIONS.md`. | Operator |
| Thu | `python evaluate_submissions.py` (scores of the last weeks with complete observations); short discussion: what to try next. Write the hypothesis of each planned change into `docs/DECISIONS.md` **before** running it. | all |
| Thu – Mon | Experiments on branches `exp/<name>/<topic>`; one PR per change. | Modellers |
| **Tue 18:00 – freeze** | Accepted PRs are merged into `main`. After the freeze no model/config change for this week. Preview run on `main`: `python run_pipeline.py --note "tuesday preview"`. Check plots and the manifest (did any model fall back?). | Reviewer, Operator |
| **Wed morning** | On a clean, up-to-date `main`: `python run_pipeline.py --final`, upload `submissions/<date>/<date>_MonteCarloMafia.csv`, commit + push that folder. | Operator |
| **Wed afternoon (after 13:00 German time)** | `python archive_ecmwf_ens.py` - archives the course weather benchmark (raw ECMWF-ENS, 51 members, the run the course uses). Commit + push `benchmarks/ecmwf_ens/<date>.csv` and `.json`. **Cannot be done later**: Open-Meteo keeps the members only ~3 days and always serves the latest run. (`--final` does it automatically if it runs after 12 UTC.) | Operator |

If something breaks on Wednesday: re-run with `--offline` (cached data) or with the previous week's
commit (`git checkout <commit from last manifest>`), never with untested changes. Document it.

## Rules for a model change (pull request)

1. **One change per PR**, small enough to review. Config changes count as model changes.
2. **State the hypothesis first** (in `docs/DECISIONS.md` or the PR description): what is changed,
   which target, expected effect, and the acceptance criterion. Do not change the criterion afterwards.
3. **Evidence = paired backtest against current `main`** on the same origins, produced by the pipeline
   (`comparisons.csv`; add the comparison to `cfg["comparisons"]`). Report mean QS, `cov50`, `cov95`, the
   block-bootstrap CI of the gain, and the run folder / manifest commit.
4. **Default acceptance criterion:** lower mean QS with the 95 % CI of the gain above 0, and 95 %
   coverage not worse than `main` by more than 3 percentage points. A change with "no clear
   difference" is only accepted if it makes the model simpler or more robust (say so explicitly).
5. **Log every experiment, also the failed ones**, in `docs/DECISIONS.md`. The same 52 weeks are used
   over and over, so backtest gains are optimistic (selection bias). The failed attempts are what lets
   us (and the graders) judge that.
6. `python -m unittest discover -s tests -t . -v` must pass.
7. Anything that is not used for the submission (exploratory scripts, report builders) goes to
   `research/`, not into `ptsfc/`.

## Data

`data/` is a local cache and is **not** in git (binary caches caused merge conflicts every week).
Each run downloads/updates it; the manifest stores the SHA-256 of every cache file. To reproduce a
colleague's run exactly, copy their `data/` folder and compare the hashes with their manifest.

## Git

* `main` = what will be submitted. Protected by convention: changes only via reviewed PR.
* Branches: `exp/<name>/<topic>` for experiments, `fix/<topic>` for bugs.
* After resolving a merge conflict, run the tests and a `--no-backtest` preview: the merges on
  2026-12-01 silently dropped the ensemble loader from `ptsfc/data_nwp.py` (fixed in the restructure).
* Never commit `data/`, `runs/` or `.idea/`.
