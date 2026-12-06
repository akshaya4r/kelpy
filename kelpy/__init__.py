"""Kelpy: modality-agnostic drift detection, agent-first."""

from .engine import DriftDetector, DriftReport, FeatureFrame, Group, StreamMonitor

__version__ = "0.1.0"
__all__ = ["DriftDetector", "DriftReport", "FeatureFrame", "Group", "StreamMonitor"]
