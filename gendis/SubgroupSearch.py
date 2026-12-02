import numpy as np
from operator import itemgetter
from .LRUCache import LRUCache


class SubgroupSearch:
    """TODO"""

    threshold_options = ["percentile"]

    def __init__(
        self,
        distance_function,
        threshold_search_mode,
        sg_size_beta,
        max_it=100,
        threshold_kappa=0.75,
        cache_size=4096,
        random_seed=None,
    ):
        self.distance_function = distance_function

        assert (
            threshold_search_mode in self.threshold_options
        ), f"Threshold mode not implemented. Available modes {self.threshold_options}"

        self.threshold_search_function = self.percentile_search

        self.sg_size_beta = sg_size_beta
        self.max_it = max_it
        self.kappa = threshold_kappa
        self.random_seed = random_seed
        self.np_random = np.random.default_rng(random_seed)

        self.cache = LRUCache(cache_size)

    def __call__(self, D, y, shaps):
        return self.evaluate(D, y, shapelets=shaps)

    def subgroup_size_factor(self, subgroup_n, y_n):
        """Score that favors larger subgroups"""
        return (subgroup_n / y_n) ** self.sg_size_beta

    def get_threshold_filter(self, distances, threshold):
        """
        Parameters
        ----------
        distances : array-like
            A 1D array of distances for each instance to a specific shapelet.
        threshold : float
            The threshold for the distance.

        Returns
        -------
        subgroup : array-like
            Boolean array indicating whether each instance i belongs to the subgroup,
            considering the distance to this specific shapelet.
        """
        return distances <= threshold

    def compute_fitness_for_shapelet(self, dists, y, threshold):
        """
        Compute the fitness for a single shapelet based on its threshold.

        Parameters
        ----------
        dists : array-like
            Distance matrix column.
        y : array-like
            Target variable.
        threshold : float
            The threshold used for filtering the subgroup.

        Returns
        -------
        fitness : float
            The fitness value for the shapelet and threshold.
        """
        # Filter the subgroup using the threshold for this shapelet
        subgroup = self.get_threshold_filter(dists, threshold)
        subgroup_y = y[subgroup]

        # Compute the fitness (e.g., based on distribution delta and size factor)
        distribution_delta = self.distance_function(subgroup_y, y)
        sizeW = self.subgroup_size_factor(len(subgroup_y), len(y))
        population_median = np.median(dists)
        if population_median == 0:
            shap_distance_factor = 0.0
        else:
            shap_distance_factor = np.median(dists[subgroup]) / population_median

        fitness = (
            self.kappa * (distribution_delta * sizeW)
            - (1 - self.kappa) * shap_distance_factor
        )

        return fitness

    def percentile_search(self, shapelet, distances, y):
        if self.cache:
            cache_threshold = self.cache.get(shapelet.id)
            if cache_threshold is not None:
                return cache_threshold

        percentiles = np.percentile(distances, np.arange(0, 100))

        fitness_func = lambda threshold: self.compute_fitness_for_shapelet(
            distances, y, threshold
        )
        fitnesses = list(map(fitness_func, percentiles))
        index, fitness = max(enumerate(fitnesses), key=itemgetter(1))
        best_threshold = percentiles[index]

        if self.cache:
            self.cache.set(shapelet.id, best_threshold)
        return best_threshold

    def get_shapelet_subgroup(self, shap, distances, y):
        threshold = self.threshold_search_function(shap, distances, y)
        shap.threshold = threshold
        subgroup = self.get_threshold_filter(distances, threshold)
        return threshold, subgroup

    def fit(self, shapelets, D, y):
        thresholds = []
        subgroups = []
        for i, shap in enumerate(shapelets):
            distances = D[:, i]
            threshold, subgroup = self.get_shapelet_subgroup(shap, distances, y)
            thresholds.append(threshold)
            subgroups.append(subgroup)

        subgroup = np.all(subgroups, axis=0)
        return subgroup, thresholds

    def transform(self, D, thresholds):
        subgroups = []
        for i, threshold in enumerate(thresholds):
            distances = D[:, i]
            subgroup = self.get_threshold_filter(distances, threshold)
            subgroups.append(subgroup)

        return np.all(subgroups, axis=0)

    def evaluate(self, D, y, shapelets):
        subgroup, thresholds = self.fit(shapelets, D, y)
        subgroup_y = y[subgroup]
        subgroup_n = np.sum(subgroup)

        if subgroup_n < 1:
            fitness = -1.0
            return {
                "valid": True,
                "value": np.array([fitness]),
                "subgroup": np.zeros(len(y), dtype=bool),
                "subgroup_size": 0,
                "thresholds": thresholds,
                "info": {
                    "fitness": fitness,
                    "distribution_delta": 0,
                    "subgroup_size": 0,
                    "subgroup_error_mean": None,
                    "population_mean": np.mean(y),
                    "subgroup_size_weight": 0,
                    "thresholds": thresholds,
                },
            }

        distribution_delta = self.distance_function(subgroup_y, y)
        sizeW = self.subgroup_size_factor(subgroup_n, len(y))
        fitness = distribution_delta * sizeW
        sg_mean = np.mean(subgroup_y)
        return {
            "valid": subgroup_n > 0,
            "value": np.array([fitness]),
            "subgroup": subgroup,
            "subgroup_size": subgroup_n,
            "thresholds": thresholds,
            "info": {
                "fitness": fitness,
                "distribution_delta": distribution_delta,
                "subgroup_size": subgroup_n,
                "subgroup_error_mean": sg_mean,
                "population_mean": np.mean(y),
                "subgroup_size_weight": sizeW,
                "thresholds": thresholds,
            },
        }

    @staticmethod
    def compile_pop_stats(pop, it, run_id=None):
        fitnesses = []
        sizes = []
        target_distribution_shift_values = []

        for ind in pop:
            fitnesses.append(ind.fitness.values[0])
            sizes.append(ind.subgroup_size)
            target_distribution_shift_values.append(ind.info["distribution_delta"])

        stats = {
            "run_id": run_id,
            "it": it,
            "fitness_mean": np.mean(fitnesses),
            "fitness_std": np.std(fitnesses),
            "fitness_max": np.max(fitnesses),
            "fitness_min": np.min(fitnesses),
            "size_mean": np.mean(sizes),
            "size_std": np.std(sizes),
            "size_max": np.max(sizes),
            "size_min": np.min(sizes),
            "target_distribution_mean": np.mean(target_distribution_shift_values),
            "target_distribution_std": np.std(target_distribution_shift_values),
            "target_distribution_max": np.max(target_distribution_shift_values),
            "target_distribution_min": np.min(target_distribution_shift_values),
        }

        return stats

    @staticmethod
    def mean_shift(y1, y2):
        return np.absolute(np.mean(y1.reshape(-1)) - np.mean(y2.reshape(-1)))
