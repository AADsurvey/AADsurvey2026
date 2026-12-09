from .base import BaseSplitter
from .random_splitter import RandomSplitter
from .loso_splitter import LOSOSplitter
from .trial_splitter import TrialSplitter

from ...utils.registry import SPLITTER_REGISTRY