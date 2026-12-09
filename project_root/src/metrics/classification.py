from typing import Dict, Any
import torch
from torch import Tensor
from .abstract import BaseMetric
from ..utils.registry import METRIC_REGISTRY

@METRIC_REGISTRY.register("Accuracy")
class Accuracy(BaseMetric):
    """
    Computes the accuracy for classification tasks.
    """

    def __init__(self, name: str = "accuracy"):
        super().__init__(name)
        self._total_samples = 0
        self._correct_predictions = 0
        self.reset()

    def reset(self) -> None:
        """
        Resets the internal counters for correct predictions and total samples.
        """
        self._total_samples = 0
        self._correct_predictions = 0

    def update(self, outputs: Dict[str, Tensor], batch: Dict[str, Any]) -> None:
        """
        Updates the metric's state with new predictions and ground truth.

        Args:
            outputs: A dictionary containing model outputs. Expected to have 'logits'.
                     'logits' should be a Tensor of shape (Batch, NumClasses).
            batch: A dictionary containing the input batch data. Expected to have 'targets'.
                   'targets' should be a Tensor of shape (Batch,) or (Batch, 1)
                   containing class indices.
        """
        if 'logits' not in outputs:
            raise KeyError("Outputs dictionary must contain 'logits' key for Accuracy metric.")
        if 'targets' not in batch:
            raise KeyError("Batch dictionary must contain 'targets' key for Accuracy metric.")

        logits = outputs['logits']
        targets = batch['targets']

        # Ensure targets is on the same device as logits before comparison
        targets = targets.to(logits.device)

        # Ensure targets are flattened if they have an extra dimension (Batch, 1)
        if targets.dim() > 1 and targets.size(1) == 1:
            targets = targets.squeeze(1)

        # Get the predicted class with the highest logit
        predictions = torch.argmax(logits, dim=1)

        # Check if predictions and targets have compatible shapes
        if predictions.shape != targets.shape:
            raise ValueError(
                f"Shape mismatch between predictions ({predictions.shape}) and targets ({targets.shape}). "
                "Ensure targets are 1D (Batch,) and logits are 2D (Batch, NumClasses)."
            )

        self._correct_predictions += (predictions == targets).sum().item()
        self._total_samples += targets.size(0)

    def compute(self) -> Dict[str, float]:
        """
        Computes the final accuracy.

        Returns:
            A dictionary containing the accuracy under the key 'self.name'.
        """
        if self._total_samples == 0:
            return {self.name: 0.0}
        accuracy = self._correct_predictions / self._total_samples
        return {self.name: accuracy}