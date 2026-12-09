import numpy as np
import torch
import h5py
import scipy.io as sio
from typing import Union, Optional, Callable
from pathlib import Path

from .base_dataset import BaseDataset
from ..utils.registry import DATASET_REGISTRY
from .sample_type import SampleDict


@DATASET_REGISTRY.register("MNADataset")
class MNADataset(BaseDataset):
    """
    MNA 255-channel high-density EEG dataset loader.
    Supports .mat v7.3 (HDF5) format with fallback to scipy for older .mat versions.

    Expected keys in .mat file:
        - 'eeg_data_permuted': EEG data with shape (num_samples, 255, 128)
        - 'all_labels': labels with shape (num_samples,) or (1, num_samples)

    __getitem__ returns a SampleDict:
        - 'inputs': normalized EEG tensor of shape (255, 128)
        - 'targets': label tensor (long)
        - 'meta': dict with subject_id and sample_idx
    """

    def __init__(self, file_path: Union[str, Path], transform: Optional[Callable] = None):
        """
        Initializes the MNA dataset.
        The file_path is automatically provided by the DataBuilder.
        """
        super().__init__(file_path, transform)

        # Load data from .mat file (try HDF5 first, fallback to scipy)
        eeg_data, labels = self._load_mat(self.file_path)

        self.eeg_data = eeg_data   # shape: (num_samples, 255, 128)
        self.label_data = labels   # shape: (num_samples,)

        # Validate data
        if len(self.eeg_data) != len(self.label_data):
            raise ValueError(
                f"Length of input and target are different: "
                f"{len(self.eeg_data)} != {len(self.label_data)}"
            )

        self.num_samples = len(self.eeg_data)
        print(f"Loaded MNADataset successful: {self.file_path.name}, including {self.num_samples} samples.")

    @staticmethod
    def _load_mat(file_path: Path):
        """
        Load .mat file, handling both v7.3 (HDF5) and older formats.

        Returns:
            eeg_data: np.ndarray of shape (num_samples, channels, time_points)
            labels: np.ndarray of shape (num_samples,)
        """
        try:
            # Try HDF5 format first (MATLAB v7.3)
            with h5py.File(str(file_path), 'r') as f:
                if 'eeg_data_permuted' not in f or 'all_labels' not in f:
                    raise KeyError(
                        f"Dataset file {file_path} must include 'eeg_data_permuted' and 'all_labels'. "
                        f"But only found: {list(f.keys())}"
                    )

                raw_data = f['eeg_data_permuted'][:]
                raw_labels = f['all_labels'][:]

                # HDF5 reads MATLAB arrays in reversed dimension order.
                # MATLAB (num_samples, 255, 128) -> HDF5 (128, 255, num_samples)
                # We need to transpose back to (num_samples, 255, 128)
                if raw_data.ndim == 3 and raw_data.shape[-1] != 128:
                    # Dimensions are reversed, transpose to (num_samples, channels, time_points)
                    eeg_data = np.transpose(raw_data, (2, 1, 0))
                else:
                    eeg_data = raw_data

                # Handle label dimensions
                labels = raw_labels.flatten()

        except Exception:
            # Fallback: older .mat format via scipy
            mat = sio.loadmat(str(file_path))

            if 'eeg_data_permuted' not in mat or 'all_labels' not in mat:
                raise KeyError(
                    f"Dataset file {file_path} must include 'eeg_data_permuted' and 'all_labels'. "
                    f"But only found: {[k for k in mat.keys() if not k.startswith('__')]}"
                )

            eeg_data = mat['eeg_data_permuted']
            labels = mat['all_labels'].flatten()

        return eeg_data, labels

    def __len__(self) -> int:
        """
        Return the total number of samples.
        """
        return self.num_samples

    def __getitem__(self, index: int) -> SampleDict:
        """
        Retrieves a single sample with per-channel min-max normalization.
        """
        eeg = self.eeg_data[index]       # (255, 128)
        label = self.label_data[index]

        # Convert to tensors
        inputs_tensor = torch.from_numpy(eeg.astype(np.float32))  # (255, 128)

        # Per-channel Min-Max normalization (along time axis, dim=1)
        epsilon = 1e-8
        eeg_min, _ = torch.min(inputs_tensor, dim=1, keepdim=True)
        eeg_max, _ = torch.max(inputs_tensor, dim=1, keepdim=True)
        inputs_tensor = (inputs_tensor - eeg_min) / (eeg_max - eeg_min + epsilon)

        targets_tensor = torch.tensor(label, dtype=torch.long)

        sample: SampleDict = {
            'inputs': inputs_tensor,
            'targets': targets_tensor,
            'meta': {'subject_id': self.file_path.stem, 'sample_idx': index}
        }

        if self.transform:
            sample = self.transform(sample)

        return sample
