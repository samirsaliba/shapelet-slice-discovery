# Ledger

Scope and rationale: `REFACTOR.md`. This file is only status. Do not copy findings here.

Reference tree: `v0.2` (`d9ceb889`). Scores match that tree until a log row says they do not.

## Now

The six planned steps are on `refactor/discover`. Fitness is still split and still open.

## Decisions

Adopted for this pass when work started. Fitness was not unified.

| Choice | Status | Call |
| --- | --- | --- |
| Import name | adopted | `gendis` |
| Distribution name | adopted | `shapelet-slice-discovery` (not `gendis-subgroup`) |
| Fitness | open | individual fitness (`delta * size_weight`) for both threshold and individual |
| Baseline | adopted | stays in the repo, out of core deps, not in this pass |

## Log

| What | Against v0.2 |
| --- | --- |
| Tagged `v0.2`. Wrote `REFACTOR.md` and this file. No code change. | unchanged |
| Step 1. `pyproject.toml`, package `gendis`, distribution `shapelet-slice-discovery` `0.3.0.dev0`. Deleted the old install files, Sphinx tree, `gendis/other/`, `helper.py`. `dtaidistance` import is inside `preprocess_input`. Search modules untouched. | unchanged |
| Step 2. `discover(X, y)` and `python -m gendis`. Experiment script calls that path. sklearn bases removed. Operators, fitness, and threshold mode unchanged. | unchanged. `topk_coverage.json` is still empty; that bug is step 3. |
| Step 3. Coverage is stored and the live population is not popped. Empty slice scores `-1.0` instead of raising. `mask_shapelet` start is on the original series. Second `fit` works. Postprocess does not difference. Import-time start method, warning filter, `n_jobs`, and the module UUID generator are gone. | Generation 1 no longer loses popped individuals, so later generations can differ. Non-empty fitness math is unchanged. Saved coverage is no longer empty, and after review it includes the last accepted slice. |
| Step 4. Removed smooth, the unused crossovers, simulated annealing, and the branches that rewrote mask, slide, and size-1 mutations into replace. `max_shaps` still caps add. Review also removed the unused wasserstein and Mann-Whitney distance functions, and scipy from the core dependencies. | The live `discover` path can now mask, slide, or add where it used to replace. Percentile search and both fitness expressions are unchanged. |
| Step 5. `gendis/tests/test_discover.py` replaces the old classifier tests. Seven tests, including a seeded recovery. Review tightened that recovery to require the planted rows exactly. | unchanged |
| Review. Threshold search no longer divides by a zero median distance. The penalty is 0 in that case. The seven tests still pass, with no warning. | Threshold choice can differ when every distance median is 0. Individual fitness is unchanged. |
| Step 6. `python -m gendis --example` generates a small series, runs the same path, and prints the best slice. README is the install and reading guide. | unchanged |
| Review fixes. An empty slice can be mutated without aborting. A slice that covers every series, and a one-slice top-k, no longer crash the CLI. A second `fit` clears the previous top-k and threshold cache. Equal floored length fractions are rejected. `--example` rejects search flags. Threshold search hoists the population median and mean. The fitness path does not compute match locations. Error histograms use the data range. | Search scores are unchanged except where a run used to abort. |
