from collections.abc import Callable

import numpy as np
from scipy.special import log_softmax, softmax
import torch
from torch import nn

from active_testing_benchmark.active_testing.interface import (
    ActiveEvaluationMethod,
    Estimate,
    Problem,
    SelectionPlan,
    get_subgroup_indices,
)


class KossenActiveTesting(ActiveEvaluationMethod):
    """Active testing with the LURE risk estimator (Kossen et al., 2021).

    For cross-entropy, the acquisition score is the expected loss
    under a surrogate distribution (Eq. 12 from the paper). For 0-1 loss, it is
    the surrogate probability of disagreeing with the evaluated model (Eq. 14).

    Sampling is without replacement, with a uniform exploration mixture to
    keep every conditional selection probability strictly positive. The
    actual conditional probabilities are retained for the LURE correction
    (Eqs. 3-4). `estimate()` uses the number of observed labels as the LURE
    horizon, so every prefix has an unbiased risk estimate.

    Parameters
    ----------
    surrogate:
        Optional classifier with outputs for the same classes as `model`.
        Defaults to the evaluated model itself (the paper's inexpensive
        predictive-entropy / model-uncertainty baseline). For better
        acquisitions, pass a distinct, well-calibrated surrogate.
    num_classes:
        Number of classes the evaluated model and any surrogate must return.
    acquisition:
        'cross_entropy' (default) or 'error_rate'. The `loss_fn` given to
        `run_active_evaluation` must compute the corresponding per-item loss:
        cross-entropy for the first, 0-1 error for the second. The method
        estimates the losses that the runner actually passes to `observe`.
    surrogate_output:
        Whether a distinct surrogate returns logits or class probabilities.
        The *evaluated* model is assumed to return logits, as required by
        the runner's default `nn.CrossEntropyLoss`.
    exploration:
        Fraction of each proposal mixed with uniform sampling (0 < e <= 1).
        Ensures all weights are finite, even for zero acquisition scores. Every
        remaining item keeps at least `exploration` times its uniform probability,
        which bounds the LURE weights. The default 0.2 matches the minimum proposal
        probability of Kossen et al. (2021, app. B.1).
    surrogate_update:
        Optional callback `(surrogate, X_observed, y_observed) -> None`, called
        after every `observe`. It receives only labels acquired so far and
        may refit the surrogate, using original training data captured by a
        closure if desired. It must never modify the evaluated model.
    batch_size:
        Number to acquire before observing new labels. Each draw within a
        batch uses an updated *without-replacement* proposal, but the
        surrogate is only updated after the full batch is observed.
    """

    def __init__(
        self,
        surrogate: nn.Module | None = None,
        *,
        num_classes: int,
        acquisition: str = "cross_entropy",
        surrogate_output: str = "logits",
        exploration: float = 0.2,
        surrogate_update: (Callable[[nn.Module, torch.Tensor, torch.Tensor], None] | None) = None,
        seed: int = 0,
        batch_size: int | None = 1,
        prediction_batch_size: int = 256,
    ) -> None:
        if acquisition not in {"cross_entropy", "error_rate"}:
            raise ValueError("acquisition must be 'cross_entropy' or 'error_rate'")

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")

        if surrogate_output not in {"logits", "probabilities"}:
            raise ValueError("surrogate_output must be 'logits' or 'probabilities'")

        if not 0 < exploration <= 1:
            raise ValueError("exploration must be in (0, 1]")

        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be positive or None")

        if prediction_batch_size < 1:
            raise ValueError("prediction_batch_size must be positive")

        if surrogate_update is not None and surrogate is None:
            raise ValueError("surrogate_update requires a distinct surrogate")

        self.surrogate = surrogate
        self.num_classes = num_classes
        self.acquisition = acquisition
        self.surrogate_output = surrogate_output
        self.exploration = float(exploration)
        self.surrogate_update = surrogate_update
        self.rng = np.random.default_rng(seed)
        self.batch_size = batch_size
        self.prediction_batch_size = prediction_batch_size

    def _predict(self, module: nn.Module, X: torch.Tensor) -> np.ndarray:
        """Predict batched network outputs without accessing any pool labels."""
        module.eval()
        parameter = next(module.parameters(), None)
        device = parameter.device if parameter is not None else X.device

        chunks = []
        with torch.inference_mode():
            for start in range(0, len(X), self.prediction_batch_size):
                inputs = X[start : start + self.prediction_batch_size].to(device)
                outputs = module(inputs)
                if outputs.ndim != 2 or outputs.shape[1] != self.num_classes:
                    raise ValueError(f"Classifier must return [batch, {self.num_classes}]")
                chunks.append(outputs.cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def initialize(self, problem: Problem) -> dict:
        N = int(problem.N)
        budget = int(problem.budget)
        if N < 1 or not 0 <= budget <= N:
            raise ValueError("Require N > 0 and 0 <= budget <= N")

        X = problem.X_pool
        if len(X) != N or not isinstance(X, torch.Tensor):
            raise ValueError("X_pool must be a tensor containing N inputs")

        # Ensure that the model under test is not being updated if passed as surrogate
        model = problem.model
        if self.surrogate_update is not None and self.surrogate is model:
            raise ValueError("Cannot update the model being evaluated")

        # The runner's default loss is cross entropy on logits. A 0-1
        # acquisition requires supplying a matching 0-1 loss to the runner.
        if self.acquisition == "error_rate" and isinstance(problem.loss_fn, nn.CrossEntropyLoss):
            raise ValueError("error_rate requires a 0-1 loss_fn, not CrossEntropyLoss")
        if self.acquisition == "cross_entropy" and not isinstance(
            problem.loss_fn, nn.CrossEntropyLoss
        ):
            raise TypeError("cross_entropy acquisition requires nn.CrossEntropyLoss")

        logits = self._predict(model, X)
        if not np.isfinite(logits).all():
            raise ValueError("Expected finite logits")

        log_probs = log_softmax(logits, axis=1)
        if isinstance(problem.loss_fn, nn.CrossEntropyLoss):
            class_weights = (
                np.ones(self.num_classes, dtype=np.float64)
                if problem.loss_fn.weight is None
                else problem.loss_fn.weight.detach().cpu().double().numpy()
            )
            if class_weights.shape != (self.num_classes,):
                raise ValueError("Cross-entropy class weights must match num_classes")
            label_smoothing = float(problem.loss_fn.label_smoothing)
            if problem.loss_fn.reduction == "mean" and problem.loss_fn.weight is not None:
                if np.any(class_weights <= 0):
                    raise ValueError("Weighted mean cross entropy needs positive class weights")
                loss_denominators = class_weights
            else:
                loss_denominators = np.ones(self.num_classes, dtype=np.float64)
        else:
            class_weights = np.ones(self.num_classes, dtype=np.float64)
            label_smoothing = 0.0
            loss_denominators = np.ones(self.num_classes, dtype=np.float64)

        groups = problem.stratification_groups

        subgroup_indices = get_subgroup_indices(problem)
        sizes = {group: len(indices) for group, indices in subgroup_indices.items()}

        return {
            "N": N,
            "X_pool": X,
            "model": model,
            "log_probs": log_probs,
            "class_weights": class_weights,
            "loss_denominators": loss_denominators,
            "label_smoothing": label_smoothing,
            "predicted_classes": np.argmax(logits, axis=1),
            "scores": None,  # Recomputed after any surrogate refit.
            "remaining": set(range(N)),
            "remaining_budget": budget,
            "selections": set(),
            "selected_order": [],  # LURE uses selection order for estimation so keep track of that
            "selection_probs": [],
            "observed_losses": [],
            "observed_labels": [],
            "stratification_group_by_index": groups,
            "subgroup_indices": subgroup_indices,
            "subgroup_sizes": sizes,
            "subgroup_counts": {g: 0 for g in sizes},
        }

    def _acquisition_scores(self, state: dict) -> np.ndarray:
        """Compute expected loss using surrogate y_hat as proxy for labels"""
        if self.surrogate is None:
            surrogate_probs = np.exp(state["log_probs"])
        else:
            surrogate_predictions = self._predict(self.surrogate, state["X_pool"])
            if surrogate_predictions.shape != state["log_probs"].shape:
                raise ValueError(
                    "Surrogate and evaluated model need to return the same output shape"
                )
            if not np.isfinite(surrogate_predictions).all():
                raise ValueError("Surrogate returned non-finite predictions")

            if self.surrogate_output == "logits":
                surrogate_probs = softmax(surrogate_predictions.astype(np.float64), axis=1)
            else:
                # Normalize any nonnegative surrogate outputs to probabilities
                if np.any(surrogate_predictions < 0):
                    raise ValueError("Surrogate probabilities must be nonnegative")
                row_sums = surrogate_predictions.sum(axis=1, keepdims=True)
                if np.any(row_sums <= 0):
                    raise ValueError("Surrogate probability rows must sum to > 0")
                surrogate_probs = surrogate_predictions / row_sums

        if self.acquisition == "cross_entropy":
            weighted_log_probs = state["log_probs"] * state["class_weights"][None, :]
            target_log_loss = weighted_log_probs / state["loss_denominators"][None, :]
            expected_target_loss = np.sum(surrogate_probs * target_log_loss, axis=1)
            smoothing = state["label_smoothing"]
            if smoothing:
                smoothed_target_loss = (
                    np.sum(weighted_log_probs, axis=1, keepdims=True)
                    / self.num_classes
                    / state["loss_denominators"][None, :]
                )
                smoothed_loss = np.sum(surrogate_probs * smoothed_target_loss, axis=1)
                scores = -((1.0 - smoothing) * expected_target_loss + smoothing * smoothed_loss)
            else:
                scores = -expected_target_loss
        else:
            scores = 1 - surrogate_probs[np.arange(state["N"]), state["predicted_classes"]]

        if not np.isfinite(scores).all():
            raise ValueError("Acquisition scores must be finite")

        return np.maximum(scores, 0.0)

    def acquire(self, state: dict, history: list[dict]) -> SelectionPlan:
        """
        Iterative selection from a score-proportional proposal mixed with
        uniform exploration without replacement
        """
        count = min(
            self.batch_size or state["remaining_budget"],
            state["remaining_budget"],
            len(state["remaining"]),
        )
        if count < 1:
            raise ValueError("No remaining budget or unlabeled items")

        if state["scores"] is None:
            state["scores"] = self._acquisition_scores(state)

        candidates = np.array(sorted(state["remaining"]), dtype=np.int64)
        selected, selection_probs = [], []

        for _ in range(count):
            scores = state["scores"][candidates]
            score_sum = scores.sum()

            # Construct the sampling probability as a mix of acquisition scores and exploration
            if score_sum > 0:
                q = (1 - self.exploration) * (scores / score_sum)
                q += self.exploration / len(candidates)
            else:
                q = np.full(len(candidates), 1 / len(candidates))

            # pick one sample
            position = int(self.rng.choice(len(candidates), p=q))
            selected.append(int(candidates[position]))
            selection_probs.append(float(q[position]))

            # Update local candidates list before next selection
            candidates = np.delete(candidates, position)

        return SelectionPlan(
            indices=selected,
            selection_probabilities=selection_probs,
            inclusion_probabilities=None,
            stratification_groups=(
                [state["stratification_group_by_index"][i] for i in selected]
                if state["stratification_group_by_index"] is not None
                else None
            ),
            metadata={
                "design": "kossen_active_testing_lure_without_replacement",
                "acquisition": self.acquisition,
                "exploration": self.exploration,
            },
        )

    def observe(self, state: dict, selection: SelectionPlan, new_labels, new_losses) -> dict:
        """
        Update the state after observing a selection, including their labels and losses
        with an optional update of the surrogate
        """
        indices = list(selection.indices)
        q = selection.selection_probabilities

        if (
            not indices
            or q is None
            or len(indices) != len(q)
            or len(indices) != len(new_losses)
            or len(indices) != len(new_labels)
            or len(indices) != len(set(indices))
            or len(indices) > state["remaining_budget"]
            or not set(indices).issubset(state["remaining"])
        ):
            raise ValueError("Invalid selection, labels, losses, or probabilities")

        q_array = np.asarray(q, dtype=np.float64)
        loss_array = np.asarray(new_losses, dtype=np.float64)
        if (
            not np.isfinite(q_array).all()
            or np.any(q_array <= 0)
            or np.any(q_array > 1)
            or not np.isfinite(loss_array).all()
        ):
            raise ValueError("Require finite losses and probabilities in (0, 1]")

        # update the state
        state["remaining"].difference_update(indices)
        state["remaining_budget"] -= len(indices)
        state["selections"].update(indices)

        # Keep track of order of selections, probs and losses
        state["selected_order"].extend(indices)
        state["selection_probs"].extend(q_array.tolist())
        state["observed_losses"].extend(loss_array.tolist())

        # Count each selected item in every reporting group containing it.
        for index in indices:
            for group, subgroup in state["subgroup_indices"].items():
                if index in subgroup:
                    state["subgroup_counts"][group] += 1

        if self.surrogate_update is not None and self.surrogate:
            state["observed_labels"].extend(
                torch.as_tensor(new_labels).detach().cpu().reshape(-1).tolist()
            )

            # Use ONLY observed labels (and never update the target model).
            X_observed = state["X_pool"][state["selected_order"]]
            y_observed = torch.as_tensor(
                state["observed_labels"], device=X_observed.device, dtype=torch.long
            )

            self.surrogate_update(self.surrogate, X_observed, y_observed)

            # Invalidate the previous acquisition scores after updating surrogate
            state["scores"] = None
        return state

    def estimate(self, state: dict, history: list[dict]) -> Estimate:
        """
        Estimate the full finite pool risk for the population and individual
        subgroups
        """
        n, N = len(state["observed_losses"]), state["N"]
        if n == 0:
            return Estimate(
                risk=float("nan"),
                n_labels=0,
                subgroup_risks={g: None for g in state["subgroup_sizes"]},
                subgroup_n_labels=dict(state["subgroup_counts"]),
            )

        q = np.asarray(state["selection_probs"], dtype=np.float64)
        losses = np.asarray(state["observed_losses"], dtype=np.float64)

        # Full pool: the empirical risk is an exact estimate
        if n == N:
            weights = np.ones(n)

        # Compute per sample LURE weights based on their selection order and selection probabilities
        else:
            m = np.arange(1, n + 1, dtype=np.float64)
            weights = 1.0 + (N - n) / (N - m) * (1.0 / ((N - m + 1.0) * q) - 1.0)

        weighted_losses = weights * losses
        risk = float(np.sum(weighted_losses) / n)

        # Group risks are self-normalised (Hajek) LURE means: the LURE-weighted loss
        # sum over a group's acquired members divided by the sum of their LURE
        # weights. Both sums estimate N_g / N times their target, so the ratio is a
        # consistent group-risk estimate. With a uniform proposal every weight is one
        # and this is the group sample mean of uniform sampling, so a subgroup
        # difference from uniform sampling comes from the proposal, not the estimator.
        # Dividing by the expected weight sum n * N_g / N instead (Horvitz-Thompson) is
        # exactly unbiased but does not reduce to the group sample mean, since the
        # number of labels that land in the group is random. The ratio has an O(1/n)
        # bias in exchange (Sarndal et al., 1992, Sec. 5.7). Groups without acquired
        # labels stay undefined.
        selected = state["selected_order"]

        subgroup_risks = {}
        for group, members in state["subgroup_indices"].items():
            if state["subgroup_counts"][group] == 0:
                subgroup_risks[group] = None
                continue

            in_group = np.array([index in members for index in selected], dtype=bool)
            subgroup_risks[group] = float(
                np.sum(weighted_losses[in_group]) / np.sum(weights[in_group])
            )

        return Estimate(
            risk=risk,
            n_labels=n,
            subgroup_risks=subgroup_risks,
            subgroup_n_labels=dict(state["subgroup_counts"]),
        )
