import numpy as np
import torch
from typing import Union, Optional, Callable
from pathlib import Path

# 导入框架需要的基础组件
from .base_dataset import BaseDataset
from ..utils.registry import DATASET_REGISTRY
from .sample_type import SampleDict

@DATASET_REGISTRY.register("AVEDDataset")
class AVEDDataset(BaseDataset):
    """
    AVED EEG Dataset.
    - 'eeg' is loaded as 'inputs'.
    - 'label' is loaded as 'targets'.
    - A specific min-max normalization is applied to EEG channels.
    """

    def __init__(self, file_path: Union[str, Path], transform: Optional[Callable] = None):
        """
        Initializes the dataset. The file_path is automatically provided by the DataBuilder.
        """
        super().__init__(file_path, transform)

        # 1. load data from npz file
        data_payload = np.load(self.file_path, allow_pickle=True)

        # 2. check data existence
        if 'data' not in data_payload or 'labels' not in data_payload:
            raise KeyError(
                f"Dataset file {self.file_path} must include 'data' and 'labels'。 "
                f"But only found: {list(data_payload.keys())}"
            )

        self.eeg_data = data_payload['data']
        self.event_data = data_payload['labels']

        # 3. check data length
        if len(self.eeg_data) != len(self.event_data):
            raise ValueError(
                f"Length of input and target are different: "
                f"{len(self.eeg_data)} != {len(self.event_data)}"
            )
        
        self.num_samples = len(self.eeg_data)
        print(f"Loaded AVEDDataset successful: {self.file_path.name}，including {self.num_samples} samples。")

    def __len__(self) -> int:
        """

        """
        return self.num_samples

    def __getitem__(self, index: int) -> SampleDict:
        """

        """
        eeg = self.eeg_data[index]
        event_label = self.event_data[index]

        eeg_tensor = torch.from_numpy(eeg.astype(np.float32))

        epsilon = 1e-8
        eeg_min, _ = torch.min(eeg_tensor, dim=1, keepdim=True)
        eeg_max, _ = torch.max(eeg_tensor, dim=1, keepdim=True)
        normalized_eeg = (eeg_tensor - eeg_min) / (eeg_max - eeg_min + epsilon)

        targets_tensor = torch.tensor(event_label, dtype=torch.long)

        sample: SampleDict = {
            'inputs': normalized_eeg,
            'targets': targets_tensor,
            'meta': {'subject_id': self.file_path.stem, 'sample_idx': index}
        }

        if self.transform:
            sample = self.transform(sample)

        return sample
