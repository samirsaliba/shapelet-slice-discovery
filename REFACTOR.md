# Refactor plan

Status lives in `LEDGER.md`. This file is the scope: what v0.2 is, the smells, and the order of work. Correct it when a finding was wrong. Do not mark progress here.

Snapshot this plan is about: release [`v0.2`](https://github.com/samirsaliba/shapelet-slice-discovery/releases/tag/v0.2), commit `d9ceb889` (2025-09-19, merge of #3). That tag is the pre-refactor tree. This file is not part of it.

Local clone: `/home/samir/git/shapelet-slice-discovery`.

The algorithm to preserve is the one `gendis/experiments/subgroup_discovery/gendis_subgroup_discovery.py` actually runs: raw series (no differencing), percentile thresholds, mean-shift fitness, mutation only, at most two shapelets, top-k by coverage diversity. Older experiment scripts and the original GENDIS classifier API are not the spec.

## What it does

The method finds slices of a time-series collection where a numeric target (classifier error) is shifted relative to the whole collection. A slice is defined by one or more shapelets: a series is in the slice only if its offset-aligned distance to every shapelet is under that shapelet's threshold. Search is evolutionary. The result is a diverse top-k of such slices, not a classifier.

That is an adaptation of GENDIS (Vandewiele et al.). The genetic search, the individual-as-a-set-of-shapelets idea, and a lot of the surrounding repo are inherited. The objective is not. Upstream GENDIS evolved a shapelet set, turned the data into a distance matrix, and fit a classifier. This repo evolves shapelets to maximize a subgroup-discovery score on a numeric target, and keeps several slices instead of one set.

## How a run works

Entry point: `gendis_subgroup_discovery.py`, run from its own directory.

```bash
python3 gendis_subgroup_discovery.py path/to/series.csv
```

The CSV contract is implicit. Columns `error`, `label`, and optionally `predicted`, `pattern_x0`, `pattern_x1`, `pattern_y` are metadata. Every other column is one time step. `error` is the target the search optimizes. `label` is used only afterwards, to score the slice against the original classes. There is no sample CSV in the repo (`*.csv` is gitignored).

Wiring, all required, no defaults that work:

1. `SubgroupSearch` picks a threshold per shapelet and scores the resulting mask.
2. `TopKSubgroups` keeps `k` slices, down-weighting series already covered.
3. `GeneticExtractor.fit(X, y)` runs the search. It does not return the slices. The caller reads `gendis.top_k.subgroups` and `gendis.best`.

Inside one generation (`genetic.py`):

1. Individuals start as one subsequence cut from a random series (`initialization.random_shapelet`). Length is a fraction of the series length.
2. Tournament selection, then optional crossover, then mutation. The main script disables crossover (`cx_ops=[]`, `crossover_prob=0`) and mutates every child. So the live algorithm is mutation-only.
3. Evaluation (`_eval_individual`):
   - Distances: PyTorch sliding window, L2, offset-aligned so the shapelet's first point matches the window's first point (`shapelets_distances.py`). Cached by shapelet id.
   - Threshold: for each shapelet, try the 0th–99th percentiles of its distances and keep the one that scores best (`SubgroupSearch.percentile_search`). Simulated annealing exists and is not what the main script uses.
   - Membership: AND across shapelets (`distance <= threshold`).
   - Fitness of the individual: `|mean(y_slice) - mean(y)| * (n_slice / n) ** beta`.
4. The best individual is copied forward (elitism of 1). `TopKSubgroups.update` rebuilds the top-k.

After the search, the script calls `transform` per top-k individual, writes JSON, CSV, PDF plots, and a pickle of the whole extractor under `./results/<file>_<timestamp>/`.

Two fitness functions are in play, and they are not the same. Threshold search (`compute_fitness_for_shapelet`) uses `kappa * (delta * size_weight) - (1 - kappa) * (median distance inside / median distance overall)`. The individual's fitness (`evaluate`) drops the distance penalty and is just `delta * size_weight`. Thresholds are chosen for an objective the GA does not select on.

`add_shapelet` is guided: the new shapelet is cut from a series already inside the individual's current slice. That is a real part of the method, not an accident.

Data that feeds this script is built elsewhere. `gendis/preprocess/ucr_uea_models/create_errors_datasets.py` trains an sktime classifier, records per-series error, and writes the CSV. Synthetic series come from the notebooks under `gendis/preprocess/`. Neither is on the install path of the library.

The baseline under `gendis/experiments/baseline/` is a different method, kept for comparison: tsfresh features, pysubgroup beam search, aeon `RandomShapeletTransform`, a shallow tree. It is not called by the evolutionary search.

## Layout

Live algorithm, about 1,500 lines:

| File | Role |
| --- | --- |
| `genetic.py` | Search loop. Also a sklearn `TransformerMixin`, which the current `transform` does not honor. |
| `individual.py` | `Shapelet` (an `array.array`) and `ShapeletIndividual` (a `list`). |
| `initialization.py`, `mutation.py`, `crossover.py` | Operators. Main script uses add, mask, replace, slide. |
| `shapelets_distances.py` | The distance. |
| `SubgroupSearch.py` | Thresholds and fitness. |
| `TopKSubgroups.py` | Diverse top-k. |
| `evaluation.py` | Post-hoc class precision/recall/F1, Jaccard. |
| `visualization.py` | Plots for the experiment script. |
| `experiments/subgroup_discovery/gendis_subgroup_discovery.py` | The real user interface today. |

Not the algorithm:

- `gendis/other/` — upstream alternative shapelet extractors (brute force, fast, SAX, PSO, a second genetic extractor). They import `gendis.pairwise_dist`, which is not in the tree. Upstream README says they are unsupported.
- `gendis/docs/` plus a committed `_build/` — upstream Sphinx docs from 2018, including Gilles Vandewiele's contact and install instructions for `IBCNServices/GENDIS`.
- `gendis/helper.py` — commented scratch.
- `gendis/processing.py` — differencing, removed from the main path by the #3 work, still called by postprocess and the older test scripts.
- `experiments/subgroup_discovery/subgroup_param_tests.py` and `subgroup_multiple_tests.py` — older harnesses. They still difference the series.
- `experiments/baseline/` — the comparison pipeline.
- `preprocess/` — dataset construction. Notebooks are tracked even though `.gitignore` ignores `*.ipynb`.
- `.travis.yml`, `.readthedocs.yml` — Python 3.5/3.6, nose2, `build_ext` for extensions that do not exist.

`__init__.py` is empty. Nothing is re-exported.

## Install

Three descriptions, none of them the truth.

`environment.yml` creates a conda env named `gendis_fresh`, Python 3.12, PyTorch 2.8.0 with CUDA 12.8. `ENVIRONMENT_SETUP.md` says `conda activate env`, PyTorch 2.5.0, CUDA 12.4, and then:

```python
from gendis import GeneticExtractor
```

That import fails. The shell scripts activate `gendis_fresh`, which at least matches the yml name.

`setup.py` names the package `gendis-subgroup`, version `0.2`, description and url `TODO`, `install_requires=[]`, and imports numpy at setup time only to pass `include_dirs` for a C extension that does not exist. `pip install -e .` installs no dependencies.

`requirements.txt` pins a working-looking scientific stack (numpy, scipy, pandas, sklearn, deap, torch, matplotlib, seaborn) and also pins packages the live code does not import: `numba`, `SQLAlchemy`, `tslearn`, `dtaidistance` (only the removed differencing path), `pysubgroup` (baseline only). Packages the other pipelines do import are absent: `aeon`, `tsfresh`, `sktime`.

So a fresh machine cannot follow the README (it is `# TODO`), cannot follow the setup doc, and cannot run the baseline or the UCR error-dataset builder from the declared dependencies. The evolutionary script can run only if someone already has the conda env and invokes the script from its directory, because it does `from util import ...`.

GPU is optional in `genetic.py` (`cuda` if available, else `cpu`). It is not optional in `smooth_shapelet`, whose default device is `"cuda"`. The main script comments that operator out.

## Tests and validation

`setup.py` points at nose2. `.travis.yml` runs `nose2 -v gendis` and a doctest of `genetic.py`. Nothing in that setup can pass against the current code.

| File | What it actually checks |
| --- | --- |
| `test_inputs.py` | Constructs `GeneticExtractor(population_size=5, iterations=5)` and calls `fit`. Those two arguments are not sufficient; `subgroup_search` and `top_k` are required. No assertions. |
| `test_sklearn_pipeline.py` | Puts the extractor in a sklearn `Pipeline` with logistic regression. `transform` does not have the sklearn signature, and `fit` does not return `self`. |
| `test_serialization.py` | Calls `fit_transform` and `transform(X)`. Neither matches the current methods. |
| `test_custom_fitness.py` | Passes `fitness=` and imports `gendis.pairwise_dist`, which does not exist. This is the old classifier objective. |
| `test_histogram.py` | Not a test. It plots and writes PNGs at import time. |

There is no check that a known planted pattern is recovered, that membership matches the threshold rule, or that a second `fit` in the same process works. The scientific validation that exists is manual: run a script, read plots and JSON, compare against the baseline by eye. That is how the thesis was run. It is not a regression suite.

## Code smells

Correctness first. These are from reading the tagged tree, not from a run.

### Silent wrongness

`TopKSubgroups.coverage` is never stored. `update` computes a local `coverage`, compares it to `self.coverage`, and does not assign it back (`TopKSubgroups.py`). On the first call `self.coverage` is set to an empty array; after that it stays empty. Consequences:

- `topk_coverage.json` written by the main script is empty.
- `last_update` is set every generation, because the empty array never equals the computed one. Early stopping (`it - last_update > wait`) cannot fire. Population restarts cannot fire. The feature is dead even if `wait` is set. The main script sets `wait=None`, so the thesis runs did not depend on it, but the code claims the feature exists.

On the first `update`, `pop_star = pop` is the live population list, and the selection loop `pop`s from it. Later generations copy first (`self.subgroups + pop`). Generation 1 loses the individuals that were inspected for the top-k. With `k=10` and a population of 500 this is a small bite, and it is still the search mutating its own population as a side effect of bookkeeping.

`gendis_postprocess.py` differences `X` and then applies thresholds that were learned on raw series. The main script imports `preprocess_input` and does not call it. Postprocess plots are not plots of the run that was saved.

`mask_shapelet` records `start` as the offset inside the shapelet, not `shap.start + rand_start`. Distances use the values, so the score can still be right. Anything that places the shapelet on the original series (plots, and crossover if it were turned back on) uses the wrong index. The main script includes this operator.

Shapelet identity is `i{index}_s{start}_l{len}` plus an op suffix. It does not include the values. The distance cache and the threshold cache key on that id. `Shapelet.__deepcopy__` drops the op history and rebuilds the id from index, start, and length, so a copied smoothed shapelet collides with the unsmoothed one. Realistic once smoothing or in-place value edits are used; the main script has smoothing disabled.

`class_predominance` indexes a pandas Series with the mask. That is positional only while the Series index is a default range. It happens to be, on a fresh `read_csv`. It is not a contract.

### Crashes on a realistic path

An individual whose slice is empty raises `ValueError` after printing debug state (`SubgroupSearch.evaluate`). Mutation tries to avoid this by swapping some operators for `replace_shapelet`, and does not guarantee it. One unlucky child kills a 500-by-500 run. An empty slice should be an invalid individual, not an aborted search.

`creator.create("FitnessMax" / "Individual")` runs inside `fit`. The second `fit` in the same process raises. DEAP does not allow those names twice.

`transform(..., return_positions=False)` uses `data` before it is assigned. The main script keeps the default `True`, so thesis runs did not hit it.

`add_shapelet` and `random_shapelet` call `np_random.integers(min_len, max_len)`. The high bound is exclusive, and a zero-width range raises. `min_len` / `max_len` are `floor(ratio * length)`. Short series, or a ratio that floors to 0, crash instead of rejecting the draw.

`smooth_shapelet` defaults to `device="cuda"`. Enabling it on a CPU machine crashes. `genetic.py` does not pass the device it already chose.

`crossover_uniform` calls `np_random.rand()`, which a `numpy` Generator does not have. Dead only because the main script passes no crossover ops.

### Import-time and process-global behavior

`genetic.py` calls `mp.set_start_method("spawn", force=True)` and `warnings.filterwarnings("ignore")` at import. Importing the extractor changes process-global multiprocessing and silences every warning.

`individual.py` keeps a module-level `random.Random` with a fixed seed and draws UUIDs from it. Identity depends on how many individuals have been reset in this process. Spawned workers restart the same sequence. `n_jobs > 1` builds a `Pool` and never closes it; combined with the import-time start method and a bound method that closes over a torch tensor, that path is not a supported configuration. The main script uses `n_jobs=1`. Leave it broken until the search owns its parallelism on purpose, or delete the argument.

### Structure

The sklearn base classes are a leftover. `GeneticExtractor` is not a transformer: `fit` does not return `self`, `transform` requires the caller to pass shapelets and thresholds, and the docstring still says "Feature selection with genetic algorithm." The class name is the upstream name. Keeping the inheritance forces the public shape to stay a fake estimator.

The user-facing surface is an experiment script. A caller has to construct three objects, know which operators are safe, know the column names, and know to read `top_k.subgroups` afterwards. There is no function that means "find slices."

Operators, threshold modes, and distance functions are a menu. Most entries are unused by the live script, and several are unsafe. The flexibility is how the special cases accumulated (`if mut_op.__name__ == "add_shapelet"`, the `len > 1` ban on mask/smooth/slide, `subgroup_size == 1` forcing a replace). Those branches are patches over operators that can empty a slice. They should go away with the operators, not gain more cases.

Evaluation is copied. `gendis/evaluation.py` and `experiments/baseline/helpers/subgroup_evaluation.py` both define class predominance, precision, recall, F1, and Jaccard. JSON encoding of numpy is copied again in both experiment trees. `LRUCache` exists three times.

Module names are mixed (`SubgroupSearch.py`, `TopKSubgroups.py` next to `genetic.py`). Experiments live inside the importable package but only run as scripts.

`fit` deletes `X`, `X_tensor`, and `y` at the end, and still pickles the population, the cache, and the DEAP individual classes via `GeneticExtractor.save`. The artifact is the whole search object, not the result.

Generated and inherited bulk: committed Sphinx `_build` (about 800K), `GENDIS.png`, `evolving_shaps.gif`, upstream `other/`, upstream docs, a LICENSE that is the 2018 Ghent University / IMEC non-commercial research license. That license covers the inherited code. New subgroup-discovery code is interleaved in the same files (`genetic.py` in particular). A revamp can keep the notice. It should not silently relicense, and it should not present the upstream docs as the docs for this method.

Declared dependencies that the live path does not use, and missing dependencies that the other paths need, are listed under Install. `ENVIRONMENT_SETUP.md` is already drifting from `environment.yml` (env name, torch, CUDA, tslearn, sklearn). Two sources of truth is how that happened.

## Plan

Do these in order. Each step should leave the algorithm's results unchanged, except where a step fixes a bug above; those fixes need a before/after note, not a silent change in scores.

### 1. Make the current algorithm installable and named

One install path: `pip install -e .` from a pyproject, Python 3.12, dependencies that the evolutionary path actually imports. Torch stays a dependency; CUDA stays optional and must not be required to import or to mutate.

`__init__.py` exports the one function from step 2 once it exists, and until then exports the three classes a caller needs. Delete `install_requires=[]` and the numpy `include_dirs` hack.

Replace `ENVIRONMENT_SETUP.md`, the Sphinx tree, and `.travis.yml` / `.readthedocs.yml` with a README that says what a slice is, the CSV columns, and one command. Do not keep a second setup doc.

Move `gendis/other/`, the upstream docs, and `helper.py` out of the import path. Delete them in this step if nothing in the live script imports them, which nothing does. Keep the upstream license notice.

Leave the baseline and the preprocess scripts in the tree, but take their packages (`aeon`, `tsfresh`, `sktime`, `pysubgroup`) out of the core dependencies. They can be an extra later. They are not part of installing the algorithm.

### 2. One way to call it

A function, not a new framework:

```python
result = discover(X, y)
```

`result` holds the top-k slices (shapelets, thresholds, mask, score, the info dict the script already builds), the coverage vector, and the iteration stats. `discover` constructs `SubgroupSearch`, `TopKSubgroups`, and the extractor internally, with the main script's current defaults.

A CLI that reads the CSV contract and writes the same result directory the script writes now:

```bash
python -m gendis data.csv
```

`gendis_subgroup_discovery.py` becomes a thin caller of that function, then goes away once the CLI matches its outputs. Do not keep both as ways to run the search.

Knobs that the thesis actually varied (`k`, `beta`, length fractions, population, iterations, seed) are arguments. Operators, threshold mode, and the distance are not a plugin list. One internal set, the set the main script uses. A `distance_function` argument can stay, because `SubgroupSearch` already takes one and the main script passes `mean_shift`; it does not need a registry.

Drop the sklearn base classes. `transform` becomes a function of `(X, shapelets, thresholds)` used by the result object, not a fake `TransformerMixin.transform`.

### 3. Fix the bugs that change results or kill runs

Do this after step 2, so the fixes have one call path to test.

- Store coverage. Stop popping from the live population. Early stopping can then be judged against a real `last_update`; until that is tested, the default stays off, matching the main script.
- An empty slice is invalid and gets a defined fitness, not an exception.
- `mask_shapelet` start index, if the operator survives step 4.
- `fit` can run twice in one process.
- Postprocess must not difference series that were fit raw. Once the CLI owns output, this script is either a caller of the same plotting functions or it is deleted.
- No import-time multiprocessing start method, no process-wide warning filter, no module-level UUID generator. Identity can be a counter local to the run, or dropped if nothing reads it except the top-k uniqueness check, which can compare shapelet content.

Do not "fix" `n_jobs` by making the pool more careful. Remove it until there is a measured reason and a design for what is shared.

### 4. Cut the operator and objective surface

Keep the operators the main script runs: add (including the guided draw from the current slice), replace, slide, mask. Delete smooth until it shares the run's device and has a test. Delete `crossover_AND`, `crossover_uniform`, and the `__name__` branches that exist to disarm operators.

Keep percentile threshold search. Simulated annealing leaves with it, or stays behind one explicit argument only if a recorded experiment used it. The main script does not.

Decide, in the README and in one place in the code, which fitness is the objective. Today the threshold and the individual optimize different expressions. Pick the individual fitness (`delta * size_weight`) as the one both use, unless a thesis result depends on the kappa penalty, in which case both should use that and the README should say so. Do not leave them different.

This is the step most likely to change numbers. State the choice in the commit, and keep `v0.2` as the reference implementation.

### 5. Tests that would catch a real mistake

One path through `discover` on a few dozen short series. Assert:

- A shapelet cut from series `i` at start `s` has distance 0 at that window under the offset-aligned distance. This locks `shapelets_distances.py`.
- Membership is the AND of `distance <= threshold`.
- Fitness equals the expression chosen in step 4, on a hand-built mask.
- `discover` returns `k` non-empty masks, finite scores, a coverage vector of length `n`, and a second call in the same process works.
- Applying the returned thresholds to the training `X` reproduces the stored mask.

One synthetic recovery check: plant a short pattern in a subset of series, shift those series' target, run a small search, assert the best slice overlaps that subset and the shapelet overlaps the planted region. That is the validation the plots were standing in for. It will be seed-sensitive; fix the seed and keep the series short enough that the search cannot miss it.

Do not revive the nose2 classifier tests. Do not add a test per operator. Add a test for `mask_shapelet`'s start index only if that operator stays.

`test_histogram.py` is a script. Delete it. Plotting does not need a unit test.

### 6. README and the example

The README from step 1 grows three things: how to read a result (score, size, what the shapelet is a subsequence of), a synthetic CSV or an in-repo generator so the command runs with no external data, and a short statement of what the method does not do (it does not train the classifier whose errors it explains).

Stop gitignoring a single small example if the example is a CSV. Or generate it in the CLI's `--example` path and never commit data. Prefer generation; the ignore rule exists because real datasets were landing in the repo.

GPU: one sentence. CPU is the supported path. CUDA is used for the distance when it is present.

## Decisions already made

- `v0.2` is the freeze. Tag name matches `setup.py`'s version string. The release notes say it is not a supported install.
- The spec is the main script, not the older differencing harnesses and not upstream GENDIS.
- The baseline is a comparison, not part of the library install.
- `gendis/other` and the upstream docs are not part of the revamp.
- No plugin system for operators.

## Open choices

These change the plan if the answer is not the recommendation.

1. Package name. Recommendation: keep `gendis` for this pass so imports in the experiment scripts move once, and rename only if the public function lands cleanly. The distribution name should not stay `gendis-subgroup`.
2. Kappa penalty. Recommendation: one fitness, the individual one, unless a saved thesis table was produced with the threshold penalty mattering. `v0.2` is there to check.
3. Whether the baseline stays in this repo at all. Recommendation: stay, as an optional extra, after the library is installable. Not in the first pass.
