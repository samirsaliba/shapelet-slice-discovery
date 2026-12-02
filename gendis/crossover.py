from .individual import Shapelet


def point_crossover(parent1, parent2, X, np_random):
    """
    Point crossover between two ShapeletIndividuals.

    Args:
        parent1, parent2: ShapeletIndividual objects, each containing a list of shapelets.
        X: Time-series matrix where shapelets are extracted from.
        np_random: Instance of a random numpy generator.

    Returns:
        Tuple containing two new ShapeletIndividuals (child1, child2).
    """
    # Select a random shapelet from each individual for crossover
    idx1 = np_random.integers(len(parent1))
    idx2 = np_random.integers(len(parent2))

    shap_a = parent1[idx1]
    shap_b = parent2[idx2]

    timeseries_c = X[shap_a.index][shap_b.start : shap_b.start + len(shap_b)]
    shap_c = Shapelet(timeseries_c, index=shap_a.index, start=shap_b.start)

    timeseries_d = X[shap_b.index][shap_a.start : shap_a.start + len(shap_a)]
    shap_d = Shapelet(timeseries_d, index=shap_b.index, start=shap_a.start)

    # Create new individuals
    child1_shapelets = parent1[:]
    child2_shapelets = parent2[:]

    child1_shapelets[idx1] = shap_c
    child2_shapelets[idx2] = shap_d

    parent1.clear()
    parent1.extend(child1_shapelets)
    parent2.clear()
    parent2.extend(child2_shapelets)

    return parent1, parent2
