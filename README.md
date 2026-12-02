# Shapelet slice discovery

A slice is a subset of series near one or more shapelets, where the numeric target is shifted. The search does not train the classifier whose errors it explains. You bring the series and the error.

The CSV has `error` as the target. `label` is scored after search. Optional columns `predicted`, `pattern_x0`, `pattern_x1`, and `pattern_y` are metadata. Every other column is a time step.

Install with Python 3.12:

```bash
pip install -e .
```

CPU is the supported path. The default PyPI torch wheel is the CUDA build and is several GB. CUDA is used for the distances when a GPU is present.

```bash
python -m gendis path/to/series.csv
```

Results go to `results/<stem>_<timestamp>/` in the current directory. `python -m gendis --example` runs without a data file.

The score is `|mean(error in the slice) - mean(error)| * (slice size / n) ** beta`. Size is the number of series in the slice. `n` is the number of series. A shapelet is a subsequence of one training series, identified by that series' row, the start index, and the length. Open `best_info.json` and `topk.json` first.

`gendis/experiments/subgroup_discovery/gendis_subgroup_discovery.py` is a wrapper around the same command.

LICENSE is the upstream Ghent University / IMEC non-commercial research license.

`python -m unittest gendis.tests.test_discover`
