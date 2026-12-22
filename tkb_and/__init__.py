"""TKB-AND: temporal knowledge-based evidence fusion for author name disambiguation.

Stages 1-4 build precise clusters with joint coauthor/affiliation rules, year by year; Stage 5 merges clusters with a
temporally consistent, variant-aware cluster knowledge base and Dempster-Shafer evidence combined by Yager's rule.
"""
from .pipeline import OPERATING_POINTS, run_block, run_dataset  # noqa: F401
__version__ = "1.1.0"
