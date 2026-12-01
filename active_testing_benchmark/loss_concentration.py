"""How much of the cross-entropy loss of the model under test a few costly images hold.

Active testing gains most when a few images hold most of the loss, but only if the proposal
finds them. This module only needs NumPy, so both the pool diagnostics, which run the model,
and reporting, which reads the saved per-image losses, can use one definition.
"""

from dataclasses import dataclass

import numpy as np


def cross_entropy_losses(log_probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The cross-entropy loss of each image, minus the log probability of its true class.

    `log_probabilities` has one row per image and one column per class index.
    """
    labels = np.asarray(labels)
    return -log_probabilities[np.arange(len(labels)), labels]


def costliest_order(losses: np.ndarray) -> np.ndarray:
    """The image positions sorted from the costliest image to the cheapest, ties in order."""
    return np.argsort(-np.asarray(losses), kind="stable")


def top_fraction_count(n_images: int, top_fraction: float) -> int:
    """The number of images in the costliest `top_fraction`, rounded and at least one."""
    return max(1, round(top_fraction * n_images))


@dataclass(frozen=True)
class CostliestImages:
    """What the `count` costliest images of an evaluation source hold.

    - `loss_share`: their share of the total loss.
    - `misclassified`: how many of them the model classifies wrongly.
    - `median_confidence`: the median probability the model gives its predicted class over
      all of them.
    - `median_wrong_class_confidence`: the same median over the misclassified ones only,
      where the predicted class is a wrong class. A high value means confident errors, which
      a proposal built from the model's own confidence rarely looks for. NaN when none of
      them is misclassified.
    """

    count: int
    loss_share: float
    misclassified: int
    median_confidence: float
    median_wrong_class_confidence: float


def costliest_images(
    losses: np.ndarray, labels: np.ndarray, probabilities: np.ndarray, count: int
) -> CostliestImages:
    """Describe the `count` costliest images, or every image when there are fewer.

    `losses` and `labels` hold one value per image, and `probabilities` one row per image
    with the model's probability of each class index. The predicted class is the class with
    the highest probability.
    """
    losses = np.asarray(losses, dtype=float)
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    costliest = costliest_order(losses)[:count]
    predicted = probabilities[costliest].argmax(1)
    confidence = probabilities[costliest, predicted]
    misclassified = predicted != labels[costliest]
    return CostliestImages(
        count=len(costliest),
        loss_share=float(losses[costliest].sum() / losses.sum()),
        misclassified=int(misclassified.sum()),
        median_confidence=float(np.median(confidence)),
        median_wrong_class_confidence=(
            float(np.median(confidence[misclassified])) if misclassified.any() else np.nan
        ),
    )
