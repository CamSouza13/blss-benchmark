"""blssbench: reference scenarios and scoring for life support mass-balance models."""
from .reference import reference
from .scenarios import load, load_all, series_keys, time_grid
from .score import ACCURACY_LIMIT, CONSERVATION_LIMIT, score, score_scenario, to_markdown

__version__ = "0.1.0"
__all__ = ["reference", "load", "load_all", "series_keys", "time_grid", "score", "score_scenario",
           "to_markdown", "ACCURACY_LIMIT", "CONSERVATION_LIMIT"]
