"""How many places of a class-stratified evaluation pool each class receives.

This module only needs NumPy, so both the benchmark, which draws the pools, and reporting,
which computes the expected group counts of a pool, can use one definition.
"""

import numpy as np


def class_allocation(class_counts: np.ndarray, size: int) -> np.ndarray:
    """Split `size` pool places over classes in proportion to their `class_counts`.

    Each class receives its proportional quota rounded down, and the remaining places go to
    the classes with the largest remainders (Hamilton's method). A tie between remainders
    goes to the class that comes first in `class_counts`, which for the benchmark's sorted
    labels is the negative class.
    """
    class_counts = np.asarray(class_counts)
    quotas = size * class_counts / class_counts.sum()
    allocation = np.floor(quotas).astype(int)
    largest_remainders = np.argsort(-(quotas - allocation), kind="stable")
    allocation[largest_remainders[: size - allocation.sum()]] += 1
    return allocation
