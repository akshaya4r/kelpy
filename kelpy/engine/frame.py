"""Modality-agnostic data container.

Every adapter (agent traces, images, sensors, ...) turns its raw data into a
FeatureFrame. The engine only ever sees FeatureFrames, so it never needs to
know where the data came from.

A frame holds n samples, described by one or more named *groups*:

- ``numeric``: an (n, d) array of interpretable scalar features (step count,
  latency, sensor mean, ...). Tested column by column, so drift can be
  attributed to a named feature.
- ``embedding``: an (n, d) array of dense, high-dimensional representations
  (image embeddings, text embeddings, ...). Tested jointly with MMD.
- ``categorical``: a length-n list of token lists (tool-call n-grams, event
  types, error codes, ...). Tested on aggregated counts with chi-square.

A group with ``alarm=False`` is tested and reported but never raises drift on
its own: use it for signals that also move for reasons outside the system being
monitored, such as wall-clock latency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

GroupKind = Literal["numeric", "embedding", "categorical"]


@dataclass
class Group:
    kind: GroupKind
    data: np.ndarray | list[list[str]]
    names: list[str] = field(default_factory=list)  # column names, numeric only
    alarm: bool = True  # False: reported only, left out of the drift decision

    def __post_init__(self) -> None:
        if self.kind in ("numeric", "embedding"):
            arr = np.asarray(self.data, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2:
                raise ValueError(f"{self.kind} group must be 2-D, got shape {arr.shape}")
            self.data = arr
            if self.kind == "numeric" and not self.names:
                self.names = [f"f{i}" for i in range(arr.shape[1])]
        elif self.kind == "categorical":
            self.data = [list(tokens) for tokens in self.data]
        else:
            raise ValueError(f"unknown group kind: {self.kind}")

    def __len__(self) -> int:
        return len(self.data)

    def take(self, idx: Sequence[int] | np.ndarray) -> "Group":
        idx = np.asarray(idx)
        if self.kind == "categorical":
            return Group(self.kind, [self.data[i] for i in idx], self.names, self.alarm)
        return Group(self.kind, self.data[idx], list(self.names), self.alarm)


class FeatureFrame:
    """n samples described by named groups of features."""

    def __init__(self, groups: dict[str, Group], timestamps: Sequence[float] | None = None):
        if not groups:
            raise ValueError("a FeatureFrame needs at least one group")
        lengths = {name: len(g) for name, g in groups.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"all groups must have the same number of samples: {lengths}")
        self.groups = groups
        self.n = next(iter(lengths.values()))
        self.timestamps = (
            np.asarray(timestamps, dtype=float) if timestamps is not None else np.arange(self.n, dtype=float)
        )
        if len(self.timestamps) != self.n:
            raise ValueError("timestamps must have one entry per sample")

    def __len__(self) -> int:
        return self.n

    def take(self, idx: Sequence[int] | np.ndarray) -> "FeatureFrame":
        idx = np.asarray(idx)
        return FeatureFrame({k: g.take(idx) for k, g in self.groups.items()}, self.timestamps[idx])

    def slice(self, start: int, stop: int) -> "FeatureFrame":
        return self.take(np.arange(start, stop))

    @classmethod
    def from_array(cls, X: np.ndarray, kind: GroupKind = "embedding", name: str = "x") -> "FeatureFrame":
        """Shortcut for the common case of one dense array (e.g. image embeddings)."""
        return cls({name: Group(kind, X)})

    @staticmethod
    def concat(frames: Sequence["FeatureFrame"]) -> "FeatureFrame":
        first = frames[0]
        groups = {}
        for name, g in first.groups.items():
            if g.kind == "categorical":
                data = [tok for f in frames for tok in f.groups[name].data]
            else:
                data = np.vstack([f.groups[name].data for f in frames])
            groups[name] = Group(g.kind, data, list(g.names), g.alarm)
        ts = np.concatenate([f.timestamps for f in frames])
        return FeatureFrame(groups, ts)
