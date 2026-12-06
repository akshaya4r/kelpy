"""Download-free vision smoke test (sklearn's bundled 8x8 digits).

Checks the vision path end to end in seconds, with no torch and no downloads.
The 'embedding' is just the 64 pixel values; CIFAR-10-C with a real backbone is
the actual benchmark.

    python -m kelpy.bench.vision.digits_smoke
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

from ...engine import FeatureFrame
from ..evaluate import run_dashboard, run_kelpy, summary_table
from .cifar10c import headline


def corrupt(imgs: np.ndarray, kind: str, sev: int, rng) -> np.ndarray:
    x = imgs.astype(float)
    if kind == "gaussian_noise":
        x = x + rng.normal(0, 1.0 * sev, x.shape)
    elif kind == "blur":
        x = np.stack([ndimage.gaussian_filter(i, 0.25 * sev) for i in x])
    elif kind == "brightness":
        x = x + 0.8 * sev
    elif kind == "contrast":
        x = (x - x.mean((1, 2), keepdims=True)) * (1 - 0.15 * sev) + x.mean((1, 2), keepdims=True)
    elif kind == "rotate":
        x = np.stack([ndimage.rotate(i, 6 * sev, reshape=False, order=1) for i in x])
    return np.clip(x, 0, 16)


def main(ref_size=150, window=50, stride=10, patience=2, pre=100, post=200, n_null=10, seed=0):
    d = load_digits()
    imgs, y = d.images, d.target
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    train, clean, corr = perm[:500], perm[500:1150], perm[1150:]
    probe = LogisticRegression(max_iter=3000).fit(imgs[train].reshape(len(train), -1), y[train])

    def dash(x, yy):
        p = probe.predict_proba(x)
        return np.column_stack([(p.argmax(1) == yy).astype(float), p.max(1)])

    kw = dict(ref_size=ref_size, window=window, stride=stride, patience=patience)
    scores = []
    for i in range(n_null):
        idx = rng.choice(clean, ref_size + pre + post, replace=False)
        x = imgs[idx].reshape(len(idx), -1)
        scores += [run_kelpy(FeatureFrame.from_array(x), None, f"none#{i}", seed=i, **kw),
                   run_dashboard(dash(x, y[idx]), ["accuracy", "confidence"], None, f"none#{i}", **kw)]
    for kind in ("gaussian_noise", "blur", "brightness", "contrast", "rotate"):
        for sev in (1, 3, 5):
            ci = rng.choice(clean, ref_size + pre, replace=False)
            ki = rng.choice(corr, post, replace=False)
            x = np.vstack([imgs[ci].reshape(len(ci), -1), corrupt(imgs[ki], kind, sev, rng).reshape(post, -1)])
            yy = np.concatenate([y[ci], y[ki]])
            onset = ref_size + pre
            scores += [run_kelpy(FeatureFrame.from_array(x), onset, f"{kind}@{sev}", **kw),
                       run_dashboard(dash(x, yy), ["accuracy", "confidence"], onset, f"{kind}@{sev}", **kw)]
    print(headline(scores))
    print()
    print(summary_table([s for s in scores if not s.condition.startswith("none#") or s.condition == "none#0"]))
    return scores


if __name__ == "__main__":
    main()
