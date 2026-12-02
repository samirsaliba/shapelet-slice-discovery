import copy
from deap import base, creator, tools
import logging
import math
import numpy as np
import pandas as pd
import pickle
import random
import time
import torch

from .LRUCache import LRUCache

from .mutation import (
    random_shapelet,
    add_shapelet,
    mask_shapelet,
    replace_shapelet,
    slide_shapelet,
)
from .individual import ShapeletIndividual
from .shapelets_distances import calculate_shapelet_dist_matrix
from .SubgroupSearch import SubgroupSearch


class GeneticExtractor:
    """Feature selection with genetic algorithm.

    Parameters
    ----------
    TODO
    """

    def __init__(
        self,
        subgroup_search,
        top_k,
        population_size,
        iterations,
        mutation_prob,
        crossover_prob,
        wait=10,
        pop_restarts=5,
        max_shaps=None,
        min_len=0.1,
        max_len=0.2,
        init_ops=[random_shapelet],
        cx_ops=[],
        mut_ops=[add_shapelet, mask_shapelet, replace_shapelet, slide_shapelet],
        cache_size=8192,
        verbose=False,
        random_seed=None,
        log_each_it=10,
        run_id=None,
    ):
        self.subgroup_search = subgroup_search
        self.top_k = top_k

        # Hyper-parameters
        self.population_size = population_size
        self.iterations = iterations
        self.mutation_prob = mutation_prob
        self.crossover_prob = crossover_prob
        if wait is not None:
            logging.info(
                f"Early stopping enabled [wait={wait}, restarts={pop_restarts}]."
            )
            self.early_stopping_enabled = True
            self.wait = wait
            self.pop_restarts = pop_restarts
        else:
            self.early_stopping_enabled = False
            logging.info(f"Early stopping disabled.")

        self.max_shaps = max_shaps
        self.min_len = min_len
        self.max_len = max_len
        self.init_ops = init_ops
        self.cx_ops = cx_ops
        self.mut_ops = mut_ops
        self.cache_size = cache_size
        self.verbose = verbose
        self.random_seed = random_seed
        self.np_random = np.random.default_rng(random_seed)

        # Attributes
        self.log_each_it = log_each_it
        self.run_id = run_id
        self.is_fitted = False
        self.should_restart_pop = False
        self.pop_restart_counter = 0
        self.plot = False

    def _create_individual(self, n_shapelets=None):
        """Generate a random shapelet set"""
        n_shapelets = 1
        init_op = self.np_random.choice(self.init_ops)
        return init_op(
            X=self.X,
            n_shapelets=n_shapelets,
            min_len=self._min_len_int,
            max_len=self._max_len_int,
            np_random=self.np_random,
        )

    def _eval_individual(self, ind):
        """Evaluate the fitness of an individual"""
        D, _ = calculate_shapelet_dist_matrix(
            self.X_tensor,
            ind,
            cache=self.cache,
            device=self.device,
        )
        fit = self.subgroup_search(D=D, y=self.y, shaps=ind)
        ind.register_op("eval")
        ind.fitness.values = fit["value"]
        ind.valid = fit["valid"]
        ind.subgroup = fit["subgroup"]
        ind.subgroup_size = fit["subgroup_size"]
        ind.thresholds = fit["thresholds"]
        ind.info = fit["info"]

        return ind

    def _mutate_individual(self, ind):
        """Mutate an individual"""
        assert (
            len(ind) > 0
        ), "_mutate_individual requires an individual with at least one shapelet"
        if self.np_random.random() < self.mutation_prob:
            clone = copy.deepcopy(ind)
            mut_op = self.np_random.choice(self.mut_ops)

            if (
                self.max_shaps is not None
                and mut_op is add_shapelet
                and len(clone) >= self.max_shaps
            ):
                mut_op = replace_shapelet

            ind = mut_op(
                X=self.X,
                individual=clone,
                min_len=self._min_len_int,
                max_len=self._max_len_int,
                np_random=self.np_random,
            )
            ind.register_op(mut_op.__name__)
            ind.reset()
            return ind

        return ind

    def _cross_individuals(self, ind1, ind2):
        """Cross two individuals"""
        if self.np_random.random() < self.crossover_prob:
            cx_op = self.np_random.choice(self.cx_ops)
            ind1, ind2 = copy.deepcopy(ind1), copy.deepcopy(ind2)
            child1, child2 = cx_op(
                parent1=ind1, parent2=ind2, X=self.X, np_random=self.np_random
            )
            child1.reset()
            child1.register_op("cx-child1")
            child2.reset()
            child2.register_op("cx-child2")
            return child1, child2
        return ind1, ind2

    def _check_early_stopping(self):
        if self.early_stopping_enabled:
            if self.it - self.top_k.last_update > self.wait:
                if self.pop_restart_counter < self.pop_restarts:
                    # Will trigger population reset
                    self.top_k.last_update = self.it
                    self.should_restart_pop = True
                else:
                    return True
        return False

    def fit(self, X, y):
        """Extract shapelets from the provided timeseries and labels.

        Parameters
        ----------
        X : array-like, shape = [n_ts, ]
            The training input timeseries. Each timeseries must be an array,
            but the lengths can be variable

        y : array-like, shape = [n_samples]
            The target values.
        """
        random_arr = self.np_random.integers(0, 100, size=10)
        if self.verbose:
            logging.info(f"Random seed ({self.random_seed})")
            logging.info(f"np:{random_arr} random:{random.sample(range(1, 50), 7)}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.verbose:
            logging.info(f"Using torch:{self.device}")

        self.X = X
        self.X_tensor = torch.tensor(X, dtype=torch.float32, device=self.device)
        self.y = y

        series_len = X.shape[1]
        self._min_len_int = math.floor(self.min_len * series_len)
        self._max_len_int = math.floor(self.max_len * series_len)
        if (
            self._min_len_int < 1
            or self._max_len_int <= self._min_len_int
            or self._max_len_int >= series_len
        ):
            raise ValueError(
                f"shapelet length range is empty for series length {series_len}: "
                f"floor({self.min_len}*{series_len})={self._min_len_int}, "
                f"floor({self.max_len}*{series_len})={self._max_len_int}"
            )

        self.top_k.subgroups = None
        self.top_k.coverage = None
        self.top_k.ids = None
        self.top_k.last_update = 1
        self.top_k.stats_history = []
        self.subgroup_search.cache.cache.clear()
        self.pop_restart_counter = 0
        self.should_restart_pop = False

        self.cache = LRUCache(self.cache_size)
        self.history = []

        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=[1.0])
        if not hasattr(creator, "Individual"):
            creator.create("Individual", ShapeletIndividual, fitness=creator.FitnessMax)

        # Register all operations in the toolbox
        toolbox = base.Toolbox()
        toolbox.register("map", map)

        toolbox.register("create", self._create_individual)
        toolbox.register(
            "individual", tools.initIterate, creator.Individual, toolbox.create
        )
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", self._eval_individual)
        toolbox.register("mutate", self._mutate_individual)
        toolbox.register("crossover", self._cross_individuals)
        toolbox.register("select", tools.selTournament, tournsize=2)

        self.best = {
            "it": -1,
            "score": float("-inf"),
            "info": None,
            "shapelets": [],
        }

        self.it = 1
        pop = list(
            toolbox.map(toolbox.evaluate, toolbox.population(n=self.population_size))
        )

        # The genetic algorithm starts here
        it_start = time.time()
        while self.it <= self.iterations:
            if self.verbose and (self.it % self.log_each_it == 0):
                logging.info(
                    f"it:{self.it}, it_time: {(time.time() - it_start):.2f}s, topk.last_update: {self.top_k.last_update}"
                )
                logging.info(f"Best ind: {best.uuid} covers {sum(best.subgroup)}")
            it_start = time.time()

            # Early stopping and pop reset
            if self._check_early_stopping():
                break

            if self.should_restart_pop:
                logging.info(
                    f"Restarting pop {self.pop_restart_counter+1}/{self.pop_restarts}"
                )
                self.should_restart_pop = False
                self.pop_restart_counter += 1
                pop = list(
                    toolbox.map(
                        toolbox.evaluate, toolbox.population(n=self.population_size)
                    )
                )

            # Elitism
            elit_n = 1
            elitism_individuals = [toolbox.clone(x) for x in tools.selBest(pop, elit_n)]

            # Selection
            selected = toolbox.select(pop, len(pop))

            # Crossover
            if len(self.cx_ops) > 0:
                offspring = []
                for parent1, parent2 in zip(selected[::2], selected[1::2]):
                    child1, child2 = toolbox.crossover(parent1, parent2)
                    offspring.extend([child1, child2])
            else:
                offspring = selected  # No crossover, use selected individuals as is

            # Mutation
            if len(self.mut_ops) > 0:
                offspring = list(toolbox.map(toolbox.mutate, offspring))

            invalid = [ind for ind in offspring if not ind.valid]
            _ = list(toolbox.map(toolbox.evaluate, invalid))

            # Replace population and update hall of fame, statistics & history
            pop = offspring[: self.population_size - elit_n] + elitism_individuals
            it_stats = SubgroupSearch.compile_pop_stats(
                pop, it=self.it, run_id=self.run_id
            )
            self.history.append(it_stats)

            # Have we found a new best score?
            if it_stats["fitness_max"] > self.best["score"]:
                best = tools.selBest(pop, 1)[0]
                self.best = {
                    "it": self.it,
                    "score": best.fitness.values[0],
                    "info": best.info,
                    "shapelets": best,
                }

            self.top_k.update(pop, self.it, len(self.X), toolbox)
            self.it += 1

        self.pop = pop
        self.is_fitted = True
        del self.X, self.X_tensor, self.y

    def transform(self, X, shapelets, thresholds, return_positions=True):
        """After fitting the Extractor, we can transform collections of
        timeseries in matrices with distances to each of the shapelets in
        the evolved shapelet set.

        Parameters
        ----------
        X : array-like, shape = [n_ts, ]
            The training input timeseries. Each timeseries must be an array,
            but the lengths can be variable

        Returns
        -------
        """
        assert self.is_fitted, "Fit the gendis model first calling fit()"
        assert len(shapelets) > 0, "len(shapelets) must be > 0"

        index = None
        if hasattr(X, "index"):
            index = X.index

        device = "cuda" if torch.cuda.is_available() else "cpu"
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        logging.info(f"using torch:{device}")

        D, L = calculate_shapelet_dist_matrix(
            X_tensor,
            shapelets,
            cache=None,
            device=device,
            with_locations=return_positions,
        )

        subgroup = self.subgroup_search.transform(D, thresholds)

        cols = [f"D_{i}" for i in range(D.shape[1])]
        if return_positions:
            data = np.hstack((D, L))
            cols += [f"L_{i}" for i in range(L.shape[1])]
        else:
            data = D

        data = np.hstack((data, subgroup.reshape(-1, 1)))
        cols.append("in_subgroup")

        return pd.DataFrame(data=data, columns=cols, index=index), subgroup

    def save(self, path):
        """Write away all hyper-parameters and discovered shapelets to disk"""
        pickle.dump(self, open(path, "wb+"))

    @staticmethod
    def load(path):
        """Instantiate a saved GeneticExtractor"""
        return pickle.load(open(path, "rb"))
