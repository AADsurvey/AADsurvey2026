import numpy as np
import torch
from typing import Union, Optional, Callable
from pathlib import Path

from .base_dataset import BaseDataset
from ..utils.registry import DATASET_REGISTRY
from .sample_type import SampleDict

@DATASET_REGISTRY.register("DTUDataset")
class DTUDataset(BaseDataset):
    """

    """
    def __init__(self, file_path: Union[str, Path], transform: Optional[Callable] = None):
        """
        Initializes the dataset. The file_path is automatically provided by the DataBuilder.
        """
        super().__init__(file_path, transform)

        # 1. load data from npz file
        data_payload = np.load(self.file_path, allow_pickle=True)

        # 2. check data existence
        if 'eeg_slices' not in data_payload or 'event_slices' not in data_payload:
            raise KeyError(
                f"Dataset file {self.file_path} must include 'eeg_slices' and 'ear_slices'。 "
                f"But only found: {list(data_payload.keys())}"
            )

        self.eeg_data = data_payload['eeg_slices']
        self.event_data = data_payload['event_slices']

        # 3. check data length
        if len(self.eeg_data) != len(self.event_data):
            raise ValueError(
                f"Length of input and target are different: "
                f"{len(self.eeg_data)} != {len(self.event_data)}"
            )

        self.num_samples = len(self.eeg_data)
        print(f"Loaded DTUDataset successful: {self.file_path.name}，including {self.num_samples} samples")

    def __len__(self) -> int:
        """

        """
        return self.num_samples

    def __getitem__(self, index: int) -> SampleDict:
        """

        """
        eeg = self.eeg_data[index]
        # Slice to only include the first 64 channels
        eeg = eeg[:64, :]
        event_label = self.event_data[index] - 1

        inputs_tensor = torch.from_numpy(eeg.astype(np.float32))

        if np.isscalar(event_label):
            targets_tensor = torch.tensor(event_label, dtype=torch.long)
        else:
            targets_tensor = torch.from_numpy(event_label.astype(np.int64)).long()

        sample: SampleDict = {
            'inputs': inputs_tensor,
            'targets': targets_tensor,
            'meta': {'subject_id': self.file_path.stem, 'sample_idx': index}
        }

        if self.transform:
            sample = self.transform(sample)

        return sample