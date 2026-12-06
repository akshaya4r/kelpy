"""Vision shift bench on CIFAR-10-C (Hendrycks & Dietterich, 2019).

Same engine, same monitor settings as the agent bench. Only the adapter differs
(images -> frozen ResNet-18 embeddings), which is the point: if Kelpy is really
modality-agnostic, it should work here without tuning.

    # 1. download (~3 GB for CIFAR-10-C) and embed (a few minutes on Apple Silicon)
    python -m kelpy.bench.vision.cifar10c prepare --data data/ --per-condition 500

    # 2. evaluate Kelpy vs a dashboard baseline on every corruption x severity
    python -m kelpy.bench.vision.cifar10c evaluate --data data/ --out results/vision

Stream design per condition: clean images (reference + pre-drift) followed by
corrupted images. Clean and corrupted samples come from disjoint test images,
so no image appears on both sides. Several all-clean streams measure false alarms.

Dashboard baseline: a linear probe trained on clean CIFAR-10 train embeddings
gives accuracy and mean confidence per image, the metrics a vision team would
typically chart. Accuracy needs labels, which production rarely has, so the
baseline is generous.
"""

from __future__ import annotations

import argparse
import csv
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

CIFAR10C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"


# --------------------------------------------------------------------------- data


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} -> {dest}")

    def hook(blocks, bs, total):
        if total > 0 and blocks % 2000 == 0:
            print(f"  {blocks * bs / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)

    urllib.request.urlretrieve(url, tmp, hook)
    tmp.rename(dest)


def load_cifar10(data: Path):
    import torchvision

    train = torchvision.datasets.CIFAR10(data, train=True, download=True)
    test = torchvision.datasets.CIFAR10(data, train=False, download=True)
    return (np.asarray(train.data), np.asarray(train.targets)), (np.asarray(test.data), np.asarray(test.targets))


def cifar10c_dir(data: Path) -> Path:
    d = data / "CIFAR-10-C"
    if not d.exists():
        tar = data / "CIFAR-10-C.tar"
        _download(CIFAR10C_URL, tar)
        print("extracting ...")
        with tarfile.open(tar) as t:
            t.extractall(data)  # noqa: S202 (trusted academic dataset)
    return d


# --------------------------------------------------------------------------- prepare


def prepare(data: Path, per_condition: int = 500, n_train_probe: int = 5000, seed: int = 0) -> Path:
    from ...adapters.vision import ResNetEmbedder

    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    (xtr, ytr), (xte, yte) = load_cifar10(data)
    cdir = cifar10c_dir(data)
    emb = ResNetEmbedder()
    print(f"embedding on {emb.device}")

    # Disjoint halves of the 10k test images: clean pool vs corrupted pool.
    perm = rng.permutation(10_000)
    clean_idx, corrupt_idx = perm[:5000], perm[5000:]
    tr_idx = rng.choice(len(xtr), n_train_probe, replace=False)

    out = {
        "train_emb": emb(xtr[tr_idx]), "train_y": ytr[tr_idx],
        "clean_emb": emb(xte[clean_idx]), "clean_y": yte[clean_idx],
    }
    labels = np.load(cdir / "labels.npy")
    corruptions = sorted(p.stem for p in cdir.glob("*.npy") if p.stem != "labels")
    for c in corruptions:
        arr = np.load(cdir / f"{c}.npy", mmap_mode="r")  # 50k = 5 severities x 10k
        for sev in range(1, 6):
            idx = rng.choice(corrupt_idx, per_condition, replace=False)
            rows = (sev - 1) * 10_000 + idx
            out[f"{c}/{sev}/emb"] = emb(np.ascontiguousarray(arr[rows]))
            out[f"{c}/{sev}/y"] = labels[rows]
        print(f"  {c}: done", flush=True)
    path = data / "cifar10c_embeddings.npz"
    np.savez_compressed(path, **out)
    print(f"saved {path}")
    return path


# --------------------------------------------------------------------------- evaluate


def evaluate(data: Path, out: Path, ref_size=150, window=50, stride=10, patience=2, pre=100, post=200,
             n_null=10, severities=(1, 2, 3, 4, 5), seed=0) -> list:
    from sklearn.linear_model import LogisticRegression

    from ...engine import FeatureFrame
    from ..evaluate import run_dashboard, run_kelpy, summary_table, to_rows

    z = np.load(data / "cifar10c_embeddings.npz")
    probe = LogisticRegression(max_iter=2000).fit(z["train_emb"], z["train_y"])

    def dash(emb, y):
        prob = probe.predict_proba(emb)
        return np.column_stack([(prob.argmax(1) == y).astype(float), prob.max(1)])

    rng = np.random.default_rng(seed)
    clean_emb, clean_y = z["clean_emb"], z["clean_y"]
    corruptions = sorted({k.split("/")[0] for k in z.files if "/" in k})
    kw = dict(ref_size=ref_size, window=window, stride=stride, patience=patience)
    scores = []

    for i in range(n_null):  # all-clean control streams
        idx = rng.choice(len(clean_emb), ref_size + pre + post, replace=False)
        e, y = clean_emb[idx], clean_y[idx]
        cond = f"none#{i}"
        scores.append(run_kelpy(FeatureFrame.from_array(e, name="image"), None, cond, seed=i, **kw))
        scores.append(run_dashboard(dash(e, y), ["accuracy", "confidence"], None, cond, **kw))

    for c in corruptions:
        for sev in severities:
            idx = rng.choice(len(clean_emb), ref_size + pre, replace=False)
            ce, cy = z[f"{c}/{sev}/emb"][:post], z[f"{c}/{sev}/y"][:post]
            e = np.vstack([clean_emb[idx], ce])
            y = np.concatenate([clean_y[idx], cy])
            cond, onset = f"{c}@{sev}", ref_size + pre
            scores.append(run_kelpy(FeatureFrame.from_array(e, name="image"), onset, cond, **kw))
            scores.append(run_dashboard(dash(e, y), ["accuracy", "confidence"], onset, cond, **kw))
        print(f"  {c}: evaluated", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    rows = to_rows(scores)
    with (out / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = headline(scores) + "\n\n" + summary_table(scores)
    (out / "summary.md").write_text(report + "\n")
    print(headline(scores))
    return scores


def headline(scores) -> str:
    lines = ["| method | detection rate | median delay | false-alarm rate (clean streams) |", "|---|---|---|---|"]
    for m in ("kelpy", "dashboard"):
        drift = [s for s in scores if s.method == m and s.drift_at is not None]
        null = [s for s in scores if s.method == m and s.drift_at is None]
        delays = [s.delay for s in drift if s.detected]
        lines.append(f"| {m} | {np.mean([s.detected for s in drift]):.0%} | "
                     f"{np.median(delays) if delays else float('nan'):.0f} | "
                     f"{np.mean([s.false_alarm for s in null]):.0%} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--data", type=Path, default=Path("data"))
    a.add_argument("--per-condition", type=int, default=500)
    b = sub.add_parser("evaluate")
    b.add_argument("--data", type=Path, default=Path("data"))
    b.add_argument("--out", type=Path, default=Path("results/vision"))
    b.add_argument("--n-null", type=int, default=10)
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.data, args.per_condition)
    else:
        evaluate(args.data, args.out, n_null=args.n_null)


if __name__ == "__main__":
    main()
