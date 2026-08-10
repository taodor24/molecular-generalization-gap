import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data import load_dataset
from splits import random_split, scaffold_split
from evaluate import compute_metrics, max_tanimoto, bin_by_similarity

DATASETS = ["BBBP", "BACE"]
SEEDS = [0, 1, 2, 3, 4]


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    metrics_rows = []
    # pool entries: (sims, y_true, hgb_score, test_smiles_list)
    pooled = {}
    sim_pool = {}
    test_splits = {}  # (dataset, split_type) -> list of sets of test indices

    for dataset in DATASETS:
        print(f"\n=== {dataset} ===")
        smiles, labels, fps, fps_arr, descs_arr = load_dataset(dataset)

        X_lr = fps_arr
        X_hgb = np.hstack([fps_arr, descs_arr])

        for split_type in ["random", "scaffold"]:
            print(f"  [{split_type} split]")
            key = (dataset, split_type)
            pooled[key] = []
            test_splits[key] = []

            for seed in SEEDS:
                if split_type == "random":
                    tr, te = random_split(len(labels), seed)
                else:
                    tr, te = scaffold_split(smiles, seed)

                tr = np.array(tr)
                te = np.array(te)
                test_splits[key].append(set(te.tolist()))

                lr = LogisticRegression(max_iter=2000, solver="lbfgs", random_state=seed)
                lr.fit(X_lr[tr], labels[tr])
                lr_score = lr.predict_proba(X_lr[te])[:, 1]

                hgb = HistGradientBoostingClassifier(random_state=seed)
                hgb.fit(X_hgb[tr], labels[tr])
                hgb_score = hgb.predict_proba(X_hgb[te])[:, 1]

                for model, score in [("lr", lr_score), ("hgb", hgb_score)]:
                    m = compute_metrics(labels[te], score)
                    m["prevalence"] = float(np.mean(labels[te]))
                    m.update(dataset=dataset, split=split_type, seed=seed, model=model)
                    metrics_rows.append(m)

                print(
                    f"    seed={seed}  lr={metrics_rows[-2]['roc_auc_mean']:.3f}"
                    f"  hgb={metrics_rows[-1]['roc_auc_mean']:.3f}"
                )

                train_fps = [fps[i] for i in tr]
                test_fps_list = [fps[i] for i in te]
                sims = max_tanimoto(test_fps_list, train_fps)
                test_smiles_seed = [smiles[i] for i in te]
                pooled[key].append((sims, labels[te], hgb_score, test_smiles_seed))

    pd.DataFrame(metrics_rows).to_csv("results/metrics.csv", index=False)
    print("\nWrote results/metrics.csv")

    # FIX 5: mean pairwise Jaccard similarity of test-set membership across seeds
    stability_rows = []
    for dataset in DATASETS:
        for split_type in ["random", "scaffold"]:
            key = (dataset, split_type)
            test_sets = test_splits[key]
            pairs = []
            for i in range(len(test_sets)):
                for j in range(i + 1, len(test_sets)):
                    inter = len(test_sets[i] & test_sets[j])
                    union = len(test_sets[i] | test_sets[j])
                    pairs.append(inter / union if union > 0 else 1.0)
            stability_rows.append({
                "dataset": dataset,
                "split": split_type,
                "mean_pairwise_jaccard": float(np.mean(pairs)),
            })
    pd.DataFrame(stability_rows).to_csv("results/split_stability.csv", index=False)
    print("Wrote results/split_stability.csv")

    # FIX 1: bootstrap CI on the difference between random and scaffold ROC-AUC
    metrics_df = pd.DataFrame(metrics_rows)
    split_gap_rows = []
    for dataset in DATASETS:
        sub = metrics_df[(metrics_df["dataset"] == dataset) & (metrics_df["model"] == "hgb")]
        rand_aucs = sub[sub["split"] == "random"].sort_values("seed")["roc_auc_mean"].values
        scaf_aucs = sub[sub["split"] == "scaffold"].sort_values("seed")["roc_auc_mean"].values
        deltas = rand_aucs - scaf_aucs  # per-seed differences

        rand_pool = pooled[(dataset, "random")]
        scaf_pool = pooled[(dataset, "scaffold")]
        all_rand_yt = np.concatenate([p[1] for p in rand_pool])
        all_rand_yp = np.concatenate([p[2] for p in rand_pool])
        all_scaf_yt = np.concatenate([p[1] for p in scaf_pool])
        all_scaf_yp = np.concatenate([p[2] for p in scaf_pool])

        # Two-independent-sample bootstrap on the difference
        # The two pools partially share molecule members, so independence is approximate.
        rng = np.random.RandomState(42)
        n_r, n_s = len(all_rand_yt), len(all_scaf_yt)
        boot_diffs = []
        for _ in range(1000):
            idx_r = rng.randint(0, n_r, n_r)
            idx_s = rng.randint(0, n_s, n_s)
            yt_r, yp_r = all_rand_yt[idx_r], all_rand_yp[idx_r]
            yt_s, yp_s = all_scaf_yt[idx_s], all_scaf_yp[idx_s]
            if len(np.unique(yt_r)) < 2 or len(np.unique(yt_s)) < 2:
                continue
            boot_diffs.append(roc_auc_score(yt_r, yp_r) - roc_auc_score(yt_s, yp_s))
        boot_diffs = np.array(boot_diffs)
        split_gap_rows.append({
            "dataset": dataset,
            "model": "hgb",
            "boot_mean_diff": float(np.mean(boot_diffs)),
            "boot_ci_lo": float(np.percentile(boot_diffs, 2.5)),
            "boot_ci_hi": float(np.percentile(boot_diffs, 97.5)),
            "seed_mean_delta": float(np.mean(deltas)),
            "seed_min_delta": float(np.min(deltas)),
            "seed_max_delta": float(np.max(deltas)),
        })
        print(
            f"  {dataset} split gap: mean={np.mean(boot_diffs):.3f}"
            f" CI=[{np.percentile(boot_diffs, 2.5):.3f}, {np.percentile(boot_diffs, 97.5):.3f}]"
            f"  seed deltas mean={np.mean(deltas):.3f} range=[{np.min(deltas):.3f},{np.max(deltas):.3f}]"
        )
    pd.DataFrame(split_gap_rows).to_csv("results/split_gap.csv", index=False)
    print("Wrote results/split_gap.csv")

    bin_rows = []
    for (dataset, split_type), pool in pooled.items():
        all_sims = np.concatenate([p[0] for p in pool])
        all_yt = np.concatenate([p[1] for p in pool])
        all_yp = np.concatenate([p[2] for p in pool])
        all_smiles = np.array([s for p in pool for s in p[3]])
        sim_pool[(dataset, split_type)] = all_sims

        for row in bin_by_similarity(all_sims, all_yt, all_yp, all_smiles):
            row.update(dataset=dataset, split=split_type)
            bin_rows.append(row)

    pd.DataFrame(bin_rows).to_csv("results/similarity_bins.csv", index=False)
    print("Wrote results/similarity_bins.csv")

    _plot_similarity_distribution(sim_pool)
    _plot_performance_vs_similarity(bin_rows)
    _plot_calibration(pooled)

    print("\nFigures written to figures/")


def _plot_similarity_distribution(sim_pool):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dataset in zip(axes, DATASETS):
        r_sims = sim_pool[(dataset, "random")]
        s_sims = sim_pool[(dataset, "scaffold")]
        ax.hist(r_sims, bins=40, density=True, alpha=0.6, color="#1f77b4", label="Random")
        ax.hist(s_sims, bins=40, density=True, alpha=0.6, color="#ff7f0e", label="Scaffold")
        ax.set_xlabel("Max Tanimoto similarity to training set")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 1)
        ax.legend(frameon=False)
        ax.set_title(dataset, fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/similarity_distribution.png", dpi=150)
    plt.close(fig)


def _plot_performance_vs_similarity(bin_rows):
    df = pd.DataFrame(bin_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"random": "#1f77b4", "scaffold": "#ff7f0e"}
    max_n = df["n"].max()

    for ax, dataset in zip(axes, DATASETS):
        sub = df[df["dataset"] == dataset]
        for split_type, color in colors.items():
            s = sub[sub["split"] == split_type].copy()
            if s.empty:
                continue
            s["midpoint"] = (s["bin_lo"] + s["bin_hi"]) / 2
            s = s.sort_values("midpoint")
            means = s["roc_auc_mean"].values
            los = s["roc_auc_lo"].values
            his = s["roc_auc_hi"].values
            x = s["midpoint"].values
            ns = s["n"].values
            valid = ~np.isnan(means)
            # Marker area proportional to bin n; range 4–16 pts
            msizes = 4 + 12 * np.sqrt(ns / max_n)
            for xi, mi, lo_i, hi_i, ms in zip(
                x[valid], means[valid], los[valid], his[valid], msizes[valid]
            ):
                ax.errorbar(
                    xi, mi,
                    yerr=[[mi - lo_i], [hi_i - mi]],
                    fmt="o", color=color, capsize=4,
                    markersize=ms, linewidth=1.2,
                )
            # Legend proxy (no line, no connecting points)
            ax.errorbar([], [], fmt="o", color=color, label=split_type.capitalize(), markersize=6)

        if dataset == "BACE":
            ax.text(0.03, 0.05, "BACE bins are thin; trend not reliable",
                    transform=ax.transAxes, fontsize=8, color="#555555",
                    va="bottom", ha="left")

        ax.set_xlabel("Max Tanimoto similarity to training set (bin midpoint)")
        ax.set_ylabel("ROC-AUC (HistGBM, 95% CI)")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0.35, 1.0)
        ax.legend(frameon=False)
        ax.set_title(dataset, fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig("figures/performance_vs_similarity.png", dpi=150)
    plt.close(fig)


def _plot_calibration(pooled):
    from sklearn.calibration import calibration_curve
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for row_i, dataset in enumerate(DATASETS):
        for col_i, split_type in enumerate(["random", "scaffold"]):
            ax = axes[row_i][col_i]
            pool = pooled[(dataset, split_type)]
            all_yt = np.concatenate([p[1] for p in pool])
            all_yp = np.concatenate([p[2] for p in pool])
            prob_true, prob_pred = calibration_curve(all_yt, all_yp, n_bins=10, strategy="quantile")
            ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect")
            ax.plot(prob_pred, prob_true, "o-", color="#2ca02c", linewidth=1.5, markersize=5, label="HistGBM")
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Fraction positive")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"{dataset} — {split_type}", fontsize=10)
            ax.legend(frameon=False, fontsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/calibration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
