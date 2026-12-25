from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DMTConfig:
    window_size: int = 24
    step_size: int = 6
    corr_threshold: float = 0.62
    z_threshold: float = 2.75
    mahal_threshold: float = 3.2
    drift_threshold: float = 0.32
    ewma_alpha: float = 0.35
    ridge_eps: float = 1e-4
    top_components: int = 4
    output_dir: Path = Path("dmt_out")
    export_dot: bool = False
