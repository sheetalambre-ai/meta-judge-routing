"""Typed configuration dataclasses for reproducible meta-judge routing runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class DatasetSpec:
    """Specification for a verification benchmark dataset."""

    name: str
    subset: Optional[str] = None
    max_samples: Optional[int] = None
    license: str = "unknown"
    seed: int = 42


@dataclass
class JudgeSpec:
    """Specification for a Tier-1 or Tier-2 judge model."""

    name: str
    model_id: str
    kind: str  # "nli", "minicheck", "generative_slm", "ollama"
    max_length: int = 512
    chunk_words: int = 280
    chunk_stride: int = 200
    cost_per_token: float = 1.0
    fixed_cost: float = 0.0
    license: str = "unknown"


@dataclass
class RouterSpec:
    """Specification for a routing / deferral strategy."""

    name: str
    kind: str
    feature_groups: Tuple[str, ...] = (
        "nli_core",
        "cross_family",
        "lexical_structural",
        "cost_proxy",
    )
    cost_aware: bool = True
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    name: str = "sadr_default"
    seed: int = 42
    n_splits: int = 5
    cal_frac: float = 0.25
    budgets: List[float] = field(
        default_factory=lambda: [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    )
    output_dir: str = "results"
    cache_dir: str = "cache"
    tier1: Optional[JudgeSpec] = None
    tier2: Optional[JudgeSpec] = None
    datasets: List[DatasetSpec] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
