import random
import time

from .genetic import GeneticExtractor
from .mutation import (
    add_shapelet,
    mask_shapelet,
    replace_shapelet,
    slide_shapelet,
)
from .SubgroupSearch import SubgroupSearch
from .TopKSubgroups import TopKSubgroups

_CACHE_SIZE = 8192
_THRESHOLD_KAPPA = 0.9
_THRESHOLD_MAX_IT = None
_SEARCH_MODE = "percentile"


class Result:
    def __init__(self, extractor, subgroup_args, gendis_args, elapsed):
        self.extractor = extractor
        self.subgroups = extractor.top_k.subgroups
        self.coverage = extractor.top_k.coverage
        self.best = extractor.best
        self.history = extractor.history
        self.stats_history = extractor.top_k.stats_history
        self.subgroup_args = subgroup_args
        self.gendis_args = gendis_args
        self.elapsed = elapsed


def run_parameters(
    *,
    k,
    beta,
    coverage_alpha,
    population_size,
    iterations,
    min_len,
    max_len,
    max_shaps,
    seed,
):
    subgroup_args = {
        "K": k,
        "coverage_alpha": coverage_alpha,
        "subgroup_size_beta": beta,
        "cache_size": _CACHE_SIZE,
        "random_seed": seed,
        "max_it": _THRESHOLD_MAX_IT,
        "threshold_kappa": _THRESHOLD_KAPPA,
        "threshold_search_mode": _SEARCH_MODE,
    }
    gendis_args = {
        "population_size": population_size,
        "iterations": iterations,
        "mutation_prob": 1,
        "crossover_prob": 0,
        "max_shaps": max_shaps,
        "wait": None,
        "pop_restarts": None,
        "min_len": min_len,
        "max_len": max_len,
        "cache_size": _CACHE_SIZE,
        "verbose": False,
        "random_seed": seed,
    }
    return subgroup_args, gendis_args


def discover(
    X,
    y,
    *,
    k=10,
    beta=0.5,
    coverage_alpha=0.5,
    population_size=500,
    iterations=500,
    min_len=0.1,
    max_len=0.25,
    max_shaps=2,
    seed=1337,
) -> Result:
    random.seed(seed)
    subgroup_args, gendis_args = run_parameters(
        k=k,
        beta=beta,
        coverage_alpha=coverage_alpha,
        population_size=population_size,
        iterations=iterations,
        min_len=min_len,
        max_len=max_len,
        max_shaps=max_shaps,
        seed=seed,
    )

    subgroup_search = SubgroupSearch(
        distance_function=SubgroupSearch.mean_shift,
        threshold_search_mode=_SEARCH_MODE,
        threshold_kappa=_THRESHOLD_KAPPA,
        sg_size_beta=beta,
        max_it=_THRESHOLD_MAX_IT,
        cache_size=_CACHE_SIZE,
        random_seed=seed,
    )
    top_k = TopKSubgroups(k, coverage_alpha)
    extractor = GeneticExtractor(
        subgroup_search=subgroup_search,
        top_k=top_k,
        cx_ops=[],
        mut_ops=[
            add_shapelet,
            mask_shapelet,
            replace_shapelet,
            slide_shapelet,
        ],
        **gendis_args,
    )

    t0 = time.time()
    extractor.fit(X, y)
    elapsed = time.time() - t0
    return Result(extractor, subgroup_args, gendis_args, elapsed)
