import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from rdkit.DataStructs import BulkTanimotoSimilarity

_BIN_EDGES = np.array([0.0, 0.3, 0.4, 0.5, 0.6, 1.0001])
_MIN_BIN = 30


def bootstrap_ci(y_true, y_score, metric_fn, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, yp = y_true[idx], y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(metric_fn(yt, yp))
    if not scores:
        return float("nan"), float("nan"), float("nan")
    scores = np.array(scores)
    return float(np.mean(scores)), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def cluster_bootstrap_ci(y_true, y_score, mol_ids, metric_fn, n_boot=1000, seed=42):
    """Bootstrap CI resampling at the level of unique molecules to respect dependence across seeds."""
    rng = np.random.RandomState(seed)
    unique_ids = np.unique(mol_ids)

    idx_by_id = {}
    for i, mid in enumerate(mol_ids):
        idx_by_id.setdefault(mid, []).append(i)

    scores = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        idx = np.concatenate([idx_by_id[m] for m in sampled])
        yt, yp = y_true[idx], y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(metric_fn(yt, yp))
    if not scores:
        return float("nan"), float("nan"), float("nan")
    scores = np.array(scores)
    return float(np.mean(scores)), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def compute_metrics(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return {f"{k}_{s}": float("nan")
                for k in ("roc_auc", "pr_auc", "brier")
                for s in ("mean", "lo", "hi")}
    result = {}
    for name, fn in [
        ("roc_auc", roc_auc_score),
        ("pr_auc", average_precision_score),
        ("brier", brier_score_loss),
    ]:
        mean, lo, hi = bootstrap_ci(y_true, y_score, fn)
        result[f"{name}_mean"] = mean
        result[f"{name}_lo"] = lo
        result[f"{name}_hi"] = hi
    return result


def max_tanimoto(test_fps, train_fps):
    return np.array([max(BulkTanimotoSimilarity(fp, train_fps)) for fp in test_fps])


def bin_by_similarity(sims, y_true, y_score, mol_ids):
    sims = np.asarray(sims)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    mol_ids = np.asarray(mol_ids)

    # bin_ids: 0 = [0,0.3), 1 = [0.3,0.4), ..., 4 = [0.6,1.0]
    bin_ids = np.digitize(sims, _BIN_EDGES[1:-1])

    n_bins = len(_BIN_EDGES) - 1
    segs = []
    for b in range(n_bins):
        idx = np.where(bin_ids == b)[0]
        segs.append([float(_BIN_EDGES[b]), float(_BIN_EDGES[b + 1]), idx])

    # Forward-merge bins below min_bin threshold
    merged = True
    while merged:
        merged = False
        out = []
        i = 0
        while i < len(segs):
            if len(segs[i][2]) < _MIN_BIN and i + 1 < len(segs):
                segs[i + 1][0] = segs[i][0]
                segs[i + 1][2] = np.concatenate([segs[i][2], segs[i + 1][2]])
                merged = True
            else:
                out.append(segs[i])
            i += 1
        segs = out

    # If last segment still too small and there's something before it, merge backward
    if len(segs) > 1 and len(segs[-1][2]) < _MIN_BIN:
        segs[-2][1] = segs[-1][1]
        segs[-2][2] = np.concatenate([segs[-2][2], segs[-1][2]])
        segs = segs[:-1]

    rows = []
    for lo, hi, idx in segs:
        hi_display = min(hi, 1.0)
        label = f"[{lo:.2f},{hi_display:.2f}]"
        n = len(idx)
        yt, yp = y_true[idx], y_score[idx]
        mids = mol_ids[idx]
        n_pos = int(np.sum(yt))
        n_neg = n - n_pos
        pos_rate = float(n_pos / n) if n > 0 else float("nan")
        if len(np.unique(yt)) < 2:
            rows.append({
                "bin": label, "bin_lo": lo, "bin_hi": hi_display, "n": n,
                "n_pos": n_pos, "n_neg": n_neg, "positive_rate": pos_rate,
                "roc_auc_mean": float("nan"), "roc_auc_lo": float("nan"), "roc_auc_hi": float("nan"),
            })
        else:
            mean, ci_lo, ci_hi = cluster_bootstrap_ci(yt, yp, mids, roc_auc_score)
            rows.append({
                "bin": label, "bin_lo": lo, "bin_hi": hi_display, "n": n,
                "n_pos": n_pos, "n_neg": n_neg, "positive_rate": pos_rate,
                "roc_auc_mean": mean, "roc_auc_lo": ci_lo, "roc_auc_hi": ci_hi,
            })
    return rows
