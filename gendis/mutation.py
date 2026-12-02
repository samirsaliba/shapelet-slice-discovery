import numpy as np
from .initialization import random_shapelet
from .individual import Shapelet


def remove_shapelet(individual, np_random, remove_last=False):
    """Remove a random shapelet from the individual"""
    assert (
        len(individual) > 0
    ), "remove_shapelet requires an individual with at least 1 shapelets"

    if remove_last:
        individual.pop()
        individual.pop_uuid()
        return individual
    rand_shapelet = np_random.integers(len(individual))

    individual.pop(rand_shapelet)
    return individual


def mask_shapelet(individual, min_len, np_random, **kwargs):
    """Mask part of a random shapelet from the individual"""
    rand_shapelet = np_random.integers(len(individual))
    len_shap = len(individual[rand_shapelet])

    if len_shap > min_len:
        rand_start = np_random.integers(len_shap - min_len)
        rand_end = np_random.integers(rand_start + min_len, len_shap)
        shap = individual[rand_shapelet]
        masked_series = Shapelet(
            shap[rand_start:rand_end], index=shap.index, start=shap.start + rand_start
        )

        individual[rand_shapelet] = masked_series

    return individual


def replace_shapelet(X, individual, min_len, max_len, np_random):
    assert (
        len(individual) > 0
    ), "replace_shapelet requires an individual with at least one shapelet"

    individual = remove_shapelet(individual=individual, np_random=np_random)
    return add_shapelet(
        X=X,
        individual=individual,
        min_len=min_len,
        max_len=max_len,
        np_random=np_random,
    )


def add_shapelet(X, individual, min_len, max_len, np_random):
    """
    Mutation operator that adds a new shapelet from the same time series instance as an existing one,
    ensuring the new shapelet is not identical to any already in the individual and meets the minimum length requirement.

    Parameters:
    X (np.ndarray): The time series data (2D array where rows are instances and columns are time steps)
    individual (ShapeletIndividual): The individual to mutate
    max_len (int): Maximum length allowed for a shapelet
    min_length (int): Minimum length allowed for a shapelet

    Returns:
    individual (ShapeletIndividual): The mutated individual with an additional shapelet
    """
    if len(individual) == 0:
        individual.append(
            random_shapelet(
                X=X,
                n_shapelets=1,
                min_len=min_len,
                max_len=max_len,
                np_random=np_random,
            )[0]
        )
        return individual

    covered = (
        np.where(individual.subgroup)[0] if individual.subgroup is not None else None
    )
    if covered is not None and len(covered) > 0:
        index = np_random.choice(covered)
    elif individual.subgroup is not None:
        index = np_random.integers(len(individual.subgroup))
    else:
        index = individual[-1].index

    # Get the total length of the time series
    time_series_length = X.shape[1]
    new_start = np_random.integers(0, time_series_length - max_len)
    new_length = np_random.integers(min_len, max_len)

    # Create the new shapelet
    timeseries = X[index][new_start : new_start + new_length]
    new_shapelet = Shapelet(timeseries, index=index, start=new_start)

    # Add the new shapelet to the individual's shapelet list
    individual.append(new_shapelet)
    return individual


def slide_shapelet(X, individual, np_random, max_slide=20, **kwargs):
    """Slide a random shapelet forwards or backwards within the X data.

    Args:
        shapelets (list): A list of Shapelet objects.
        X (np.ndarray): The time series matrix where each row is a time series.
        max_slide (int): Maximum number of positions to slide forwards or backwards.

    Returns:
        shapelets (list): The modified list of Shapelet objects.
    """
    rand_shapelet_idx = np_random.integers(len(individual))
    shapelet = individual[rand_shapelet_idx]

    # Get the corresponding time series row from X based on shapelet index
    timeseries = X[shapelet.index]

    # Determine the length of the shapelet
    shapelet_length = len(shapelet)

    # Define the range within which we can slide the shapelet
    start_min = max(0, shapelet.start - max_slide)
    start_max = min(len(timeseries) - shapelet_length, shapelet.start + max_slide)

    # Choose a new random start position within the valid range
    new_start = np_random.integers(start_min, start_max + 1)

    # Extract the new shapelet from the time series with the new start position
    new_shapelet_data = timeseries[new_start : new_start + shapelet_length]

    # Create a new Shapelet with the updated start position
    individual[rand_shapelet_idx] = Shapelet(
        new_shapelet_data, index=shapelet.index, start=new_start
    )

    return individual
