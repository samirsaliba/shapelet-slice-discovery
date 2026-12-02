import argparse
import json
import logging
import os
import tempfile
from datetime import datetime
from os.path import basename, join, splitext
import pathlib
import sys

import numpy as np
import pandas as pd

from .discover import discover, run_parameters
from .evaluation import (
    class_predominance,
    evaluate_subgroup,
    get_jaccard_df_summary,
    summarize_shapelet_distances,
)
from .visualization import (
    plot_best_matching_shaps,
    plot_coverage_heatmap,
    plot_jaccard_heatmap,
    plot_subgroup_alignment_comparison,
    plot_target_histograms_in_batches,
)


_EXAMPLE_SEARCH = {
    "k": 2,
    "population_size": 16,
    "iterations": 4,
    "min_len": 0.15,
    "max_len": 0.4,
    "seed": 0,
}


_SEARCH_FLAGS = (
    "--k",
    "--beta",
    "--coverage-alpha",
    "--population-size",
    "--iterations",
    "--min-len",
    "--max-len",
    "--max-shaps",
    "--seed",
)


def _explicit_search_flags(argv):
    found = []
    for token in argv:
        name = token.split("=", 1)[0]
        if name in _SEARCH_FLAGS:
            found.append(name)
    return found


def main(argv=None):
    args = _parse_args(argv)
    if args.example:
        with tempfile.TemporaryDirectory(prefix="gendis-example-") as directory:
            path = join(directory, "example.csv")
            _example_frame().to_csv(path, index=False)
            extractor = _run(path, args)
    else:
        extractor = _run(args.input_file_path, args)
    _print_best_summary(extractor)


def _run(input_file_path, args):
    input_filename = splitext(basename(input_file_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_folder = join(os.getcwd(), "results", f"{input_filename}_{timestamp}")
    _setup_logging(results_folder, timestamp)

    logging.info("Script started")
    logging.info(f"Received input file path: {input_file_path}")

    df = pd.read_csv(input_file_path)

    logging.info("Error column info:")
    logging.info(df.error.describe().to_dict())

    logging.info("Labels info:")
    logging.info(df.label.value_counts().to_dict())

    img_path = join(results_folder, "error_dist")
    plot_target_histograms_in_batches(
        df,
        label_col="label",
        target_col="error",
        bins=20,
        max_labels_per_plot=6,
        img_path=img_path,
    )

    labels = df["label"]
    X = df.drop(
        columns=[
            "pattern_x0",
            "pattern_x1",
            "pattern_y",
            "error",
            "label",
            "predicted",
        ],
        errors="ignore",
    ).values
    y = df["error"].values

    subgroup_args, gendis_args = run_parameters(
        k=args.k,
        beta=args.beta,
        coverage_alpha=args.coverage_alpha,
        population_size=args.population_size,
        iterations=args.iterations,
        min_len=args.min_len,
        max_len=args.max_len,
        max_shaps=args.max_shaps,
        seed=args.seed,
    )
    logging.info("Parameters TopKSubgroups and SubgroupDistance")
    logging.info(subgroup_args)
    logging.info("Parameters Gendis")
    logging.info(gendis_args)

    result = discover(
        X,
        y,
        k=args.k,
        beta=args.beta,
        coverage_alpha=args.coverage_alpha,
        population_size=args.population_size,
        iterations=args.iterations,
        min_len=args.min_len,
        max_len=args.max_len,
        max_shaps=args.max_shaps,
        seed=args.seed,
    )
    extractor = result.extractor

    _save_json(
        {**gendis_args, **subgroup_args, "training_time": round(result.elapsed)},
        join(results_folder, "run_info.json"),
    )

    logging.info(f"Finished training, it={extractor.it}, time={result.elapsed}\n\n\n")
    logging.info("Best individual stats")
    logging.info(extractor.best["info"])
    _save_json(extractor.best["info"], join(results_folder, "best_info.json"))

    logging.info("Top-K info")
    topk_info = []
    for individual in extractor.top_k.subgroups:
        data = individual.info
        data["coverage_weight"] = individual.coverage_weight
        topk_info.append(data)
    logging.info(topk_info)
    _save_json(topk_info, join(results_folder, "topk_info.json"))
    _save_json(extractor.top_k.to_dict(), join(results_folder, "topk.json"))

    logging.info("Top-K coverage")
    logging.info(extractor.top_k.coverage)
    _save_json(
        {"coverage": extractor.top_k.coverage},
        join(results_folder, "topk_coverage.json"),
    )
    img_path = join(results_folder, "coverage_heatmap.pdf")
    plot_coverage_heatmap(extractor.top_k.subgroups, img_path=img_path, cmap="YlGnBu")

    jaccard_df, jaccard_summary = get_jaccard_df_summary(extractor.top_k.to_dict())
    jaccard_df.to_csv(join(results_folder, "jaccard_matrix.csv"))
    _save_json(jaccard_summary, join(results_folder, "jaccard_matrix_summary.json"))

    img_path = join(results_folder, "jaccard_heatmap.pdf")
    plot_jaccard_heatmap(jaccard_df, img_path=img_path)

    topk_classes = []
    topk_metrics = []
    topk_dist_metrics = {}
    topk_alignment_plots_data = {}

    for i, individual in enumerate(extractor.top_k.subgroups):
        distances, subgroup = extractor.transform(
            X, shapelets=individual, thresholds=individual.thresholds
        )

        distance_metrics = summarize_shapelet_distances(
            distances=distances, subgroup=subgroup
        )
        topk_dist_metrics[f"subgroup_{i}"] = distance_metrics

        img_path = join(results_folder, f"sg_{i}_top_members.pdf")
        plot_best_matching_shaps(
            X,
            distances,
            subgroup,
            individual,
            undiff_shapelets=False,
            img_path=img_path,
        )

        img_path = join(results_folder, f"sg_{i}_shap_alignment_comparison.pdf")
        alignment_plot_data = plot_subgroup_alignment_comparison(
            X,
            distances,
            subgroup,
            individual,
            use_mean=True,
            undiff_shapelets=False,
            img_path=img_path,
        )
        alignment_plot_data["shapelet_thresholds"] = individual.thresholds
        topk_alignment_plots_data[f"subgroup_{i}"] = alignment_plot_data

        predominant_class = class_predominance(subgroup, labels=labels, n=1)

        ind_class = {
            "top_k_subgroup": i,
            "class": predominant_class.index[0],
            "proportion": predominant_class.values[0],
        }
        topk_classes.append(ind_class)

        metrics = evaluate_subgroup(subgroup, labels=labels)
        for metric in metrics:
            metric["top_k_subgroup"] = i

        topk_metrics.extend(metrics)

    _save_json(topk_dist_metrics, join(results_folder, "topk_distance_metrics.json"))
    _save_json(
        topk_alignment_plots_data,
        join(results_folder, "topk_alignment_plots_data.json"),
    )
    classes_df = pd.DataFrame(topk_classes)
    metrics_df = pd.DataFrame(topk_metrics)

    classes_df.to_csv(join(results_folder, "topk_classes.csv"))
    metrics_df.to_csv(join(results_folder, "topk_classes_metrics.csv"))

    extractor.save(join(results_folder, "gendis.pickle"))
    return extractor


def _example_frame():
    n, length = 16, 20
    planted = np.zeros(n, dtype=bool)
    planted[:4] = True
    series = np.zeros((n, length))
    series[np.ix_(planted, np.arange(6, 12))] = [0.0, 5.0, -3.0, 8.0, 1.0, -4.0]
    frame = pd.DataFrame(series, columns=[str(i) for i in range(length)])
    frame.insert(0, "label", np.where(planted, "pattern", "flat"))
    frame.insert(0, "error", np.where(planted, 100.0, 0.0))
    return frame


def _print_best_summary(extractor):
    best = extractor.best
    print(
        f"best slice score={float(best['score'])} covers {int(best['info']['subgroup_size'])} series"
    )
    for shapelet in best["shapelets"]:
        print(
            f"shapelet series={int(shapelet.index)} start={int(shapelet.start)} length={len(shapelet)}"
        )


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Search a series CSV for shapelet slices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input_file_path",
        nargs="?",
        metavar="series.csv",
        help="Path to the series CSV",
    )
    parser.add_argument(
        "--example",
        action="store_true",
        help="Generate a small series and search it",
    )
    parser.add_argument("--k", type=int, default=10, help="Number of slices to keep")
    parser.add_argument("--beta", type=float, default=0.5, help="Subgroup size exponent")
    parser.add_argument(
        "--coverage-alpha",
        type=float,
        default=0.5,
        help="Coverage diversity weight",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=500,
        help="Individuals per generation",
    )
    parser.add_argument("--iterations", type=int, default=500, help="Generations")
    parser.add_argument(
        "--min-len",
        type=float,
        default=0.1,
        help="Minimum shapelet length as a fraction of the series",
    )
    parser.add_argument(
        "--max-len",
        type=float,
        default=0.25,
        help="Maximum shapelet length as a fraction of the series",
    )
    parser.add_argument(
        "--max-shaps",
        type=int,
        default=2,
        help="Maximum shapelets in one individual",
    )
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    args = parser.parse_args(argv)
    if args.example and args.input_file_path:
        parser.error("pass a series CSV or --example, not both")
    if not args.example and not args.input_file_path:
        parser.error("pass a series CSV or --example")
    if args.example:
        tokens = sys.argv[1:] if argv is None else argv
        explicit = _explicit_search_flags(tokens)
        if explicit:
            parser.error(
                "--example does not take search flags: " + ", ".join(explicit)
            )
        for name, value in _EXAMPLE_SEARCH.items():
            setattr(args, name, value)
    return args


def _setup_logging(path, timestamp):
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)
    log_file = f"{path}/script_{timestamp}.log"
    log_format = "%(asctime)s - %(levelname)s - %(message)s"
    logging.basicConfig(
        filename=log_file,
        filemode="a",
        format=log_format,
        level=logging.INFO,
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(console_handler)


class _NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _save_json(data, filepath):
    with open(filepath, "w") as f:
        json.dump(data, f, cls=_NpEncoder)


if __name__ == "__main__":
    main()
