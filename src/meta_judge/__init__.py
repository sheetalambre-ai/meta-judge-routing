"""meta_judge: check answers against a source with a two-tier judge cascade, and evaluate such cascades."""

__version__ = "0.3.0"

from meta_judge.config import DatasetSpec, ExperimentConfig, JudgeSpec, RouterSpec

__all__ = [
    "__version__",
    "DatasetSpec",
    "ExperimentConfig",
    "JudgeSpec",
    "RouterSpec",
]
