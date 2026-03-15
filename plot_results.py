
import sys
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

#Scenario and model types and labels, modify these if you want to add more scenarios or model types
SCENARIO_LABELS = {
    "0_base_dope":      "Single Object",
    "1_2_object_dope":  "Two-Object",
    "2_round_base_dope":"Round Object",
}
MODEL_TYPES = ["spiking", "gru", "original"]
MODEL_LABELS = {"spiking": "Spiking NN", "gru": "ConvGRU", "original": "Original (VGG)"}

# 90% Confidence interval z-value
Z_90 = 1.645

#This function calculates the 90% confidence interval for the mean
def ci_90(errors):
    n = len(errors)
    if n < 2:
        return 0.0
    return Z_90 * np.std(errors, ddof=1) / np.sqrt(n)

#This function calculates the 90% confidence interval for the median
def ci_90_median(errors):
    rng = np.random.default_rng(42)
    arr = np.array(errors)
    boot_medians = [np.median(rng.choice(arr, size=len(arr), replace=True)) for _ in range(1000)]
    lo, hi = np.percentile(boot_medians, [5, 95])
    return (hi - lo) / 2.0




#This function loads all the evaluation summaries from the given directories
def load_all_summaries(dirs):
    combined = {}
    for d in dirs:
        path = os.path.join(d, "summary.json")
        if not os.path.isfile(path):
            print(f"warning: {path} not found")
            continue
        with open(path) as f:
            data = json.load(f)
        for key, v in data.items():
            parts = key.split("/", 1)
            if len(parts) != 2:
                continue
            sc, mt = parts
            combined[(sc, mt)] = v
    return combined



#This function makes the plots for each scenario, with the mean and median pixel error for each model type and the CIs
def make_plots(combined, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    scenarios = [s for s in SCENARIO_LABELS if any((s, mt) in combined for mt in MODEL_TYPES)]
    if not scenarios:
        print("no data found")
        return

    fig_paths = []

    for sc in scenarios:
        means, medians = [], []
        mean_cis, median_cis = [], []
        labels = []
        missing = False

        for model_type in MODEL_TYPES:
            key = (sc, model_type)
            if key not in combined:
                print(f"missing data for {sc} {model_type}")
                missing = True
                break
            v = combined[key]
            errors = v.get("all_errors", [])
            if not errors:
                print(f"no error list for {sc}/{model_type}")
                errors = [v["mean_pixel_error"]] * v.get("n_examples", 1)

            arr = np.array(errors)
            means.append(float(np.mean(arr)))
            medians.append(float(np.median(arr)))
            mean_cis.append(ci_90(errors))
            median_cis.append(ci_90_median(errors))
            labels.append(MODEL_LABELS[model_type])

        if missing:
            continue

        n = 3
        x = np.arange(n)
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))

        bars_mean = ax.bar(
            x - width / 2, means, width,
            yerr=mean_cis, capsize=5,
            label="Mean", color="#4C72B0", alpha=0.85,
            error_kw={"elinewidth": 1.5, "ecolor": "#2c4a7c"}
        )
        bars_med = ax.bar(
            x + width / 2, medians, width,
            yerr=median_cis, capsize=5,
            label="Median", color="#DD8452", alpha=0.85,
            error_kw={"elinewidth": 1.5, "ecolor": "#a85e2e"}
        )

        for bar in list(bars_mean) + list(bars_med):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.5,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel("Pixel error (px)", fontsize=11)
        ax.set_title(
            f"{SCENARIO_LABELS[sc]} Scenario\n(error bars = 90% CI)",
            fontsize=12
        )
        ax.legend(fontsize=10)
        ax.set_ylim(bottom=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()

        out_path = os.path.join(out_dir, f"comparison_{sc}.png")
        plt.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"saved: {out_path}")
        fig_paths.append(out_path)

    return fig_paths

if __name__ == "__main__":
    dirs = sys.argv[1:] #list of directories, 3 for now (one for each scenario)
    out_dir = dirs[0]   #I save plots next to the first summary in the first directory

    print(f"loading from: {dirs}")
    combined = load_all_summaries(dirs)
    print(f"loaded {len(combined)} entries")

    make_plots(combined, out_dir)
    print("done")
