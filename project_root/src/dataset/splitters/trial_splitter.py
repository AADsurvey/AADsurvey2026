from typing import Tuple, Optional, List, Union
from torch.utils.data import Dataset, Subset
from .base import BaseSplitter
import random
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from ...utils.registry import SPLITTER_REGISTRY

@SPLITTER_REGISTRY.register("TrialSplitter")
class TrialSplitter(BaseSplitter):
    def __init__(self, train_ratio: float = 0.8, valid_ratio: float = 0.2, test_ratio: float = 0, seed: Optional[int] = None, n_folds: Optional[int] = None, fold_idx: int = 0, trial_ranges: Optional[List[List[int]]] = None):
        if n_folds is None:
            if not(0 <= train_ratio <= 1 and 0 <= valid_ratio <= 1 and 0 <= test_ratio <= 1 and abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-9):
                raise ValueError("train_ratio, valid_ratio, and test_ratio should be between 0 and 1. Sum of them should be equal to 1")
        self.train_ratio = train_ratio
        self.valid_ratio = valid_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.n_folds = n_folds
        self.fold_idx = fold_idx
        self.trial_ranges = trial_ranges

    def __call__(self, dataset: Dataset) -> Tuple[Dataset, Dataset, Dataset]:
        dataset_len = len(dataset)
        indices = np.arange(dataset_len)
        
        if self.n_folds is not None and self.n_folds > 1:
            if self.trial_ranges is None:
                raise ValueError(f"trial_ranges must be provided for Group K-Fold.")
            
            groups = np.full(dataset_len, -1, dtype=int)
            for i, trial_range in enumerate(self.trial_ranges):
                start, end = trial_range
                if end > dataset_len:
                    raise ValueError(f"Trial range [{start}, {end}] exceeds dataset length {dataset_len}")
                groups[start:end] = i
            
            if np.any(groups == -1):
                raise ValueError(f"trial_ranges do not cover the entire dataset. Found {np.sum(groups == -1)} unassigned samples.")
            
            gkf = GroupKFold(n_splits=self.n_folds)
            
            # 获取所有折的切分索引
            splits = list(gkf.split(indices, groups=groups))
            
            if self.fold_idx < 0 or self.fold_idx >= self.n_folds:
                raise ValueError(f"fold_idx {self.fold_idx} is out of range for {self.n_folds} folds.")

            # 取出指定的那一折
            train_idx, valid_idx = splits[self.fold_idx]
            
            # 按照你的要求：取出的折作为 Valid，Test 为空，其余为 Train
            return Subset(dataset, list(train_idx)), Subset(dataset, list(valid_idx)), Subset(dataset, [])
        else:
            # Fallback to simple split
            valid_len = int(dataset_len * self.valid_ratio)
            test_len = int(dataset_len * self.test_ratio)
            train_len = dataset_len - valid_len - test_len

            train_indices = indices[:train_len]
            valid_indices = indices[train_len:train_len + valid_len]
            test_indices = indices[train_len + valid_len:]

        return Subset(dataset, list(train_indices)), Subset(dataset, list(valid_indices)), Subset(dataset, list(test_indices))