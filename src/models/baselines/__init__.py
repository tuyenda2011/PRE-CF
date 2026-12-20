"""Official baselines evaluated in the PRE-CF paper: FISM, Mult-VAE, LightGCN, LightCCF, and MostPop."""
from src.models.baselines.fism import FISM, FISMConfig
from src.models.baselines.lightccf import LightCCF, LightCCFConfig
from src.models.baselines.lightgcn import LightGCN, LightGCNConfig
from src.models.baselines.mostpop import build_interaction_csr, mostpop_predictions
from src.models.baselines.multvae import MultVAE, MultVAEConfig

BASELINE_NAMES: tuple[str, ...] = ("fism", "multvae", "lightgcn", "lightccf")

__all__ = [
    "BASELINE_NAMES",
    "FISM",
    "FISMConfig",
    "LightCCF",
    "LightCCFConfig",
    "LightGCN",
    "LightGCNConfig",
    "MultVAE",
    "MultVAEConfig",
    "build_interaction_csr",
    "mostpop_predictions",
]
