import argparse
import csv
import os

import numpy as np
from scipy.stats import mannwhitneyu

FRACTIONS = (0.5, 0.9)


def load_runs(site_dir, targets_curve, volume_curve):
    runs = []
    for name in sorted(os.listdir(site_dir)):
        run = os.path.join(site_dir, name)
        if os.path.isfile(os.path.join(run, targets_curve)) and os.path.isfile(os.path.join(run, volume_curve)):
            runs.append((np.load(os.path.join(run, targets_curve)).ravel(), np.load(os.path.join(run, volume_curve))))
    return runs


def first_index(curve, threshold):
    i = int(np.argmax(curve >= threshold))
    return i if curve[i] >= threshold else np.nan


def costs(runs, targets_threshold, volume_threshold):
    requests = [first_index(targets, targets_threshold) for targets, _ in runs]
    volumes = []
    for _, volume in runs:
        i = first_index(volume[:, 1], volume_threshold)
        volumes.append(volume[i, 0] if not np.isnan(i) else np.nan)
    return np.array(requests, float), np.array(volumes, float)


def compare(values, reference):
    values, reference = values[~np.isnan(values)], reference[~np.isnan(reference)]
    return np.median(values) / np.median(reference), mannwhitneyu(values, reference).pvalue


def benjamini_hochberg(p_values, rate=0.05):
    order = np.argsort(p_values)
    m = len(p_values)
    passed = np.zeros(m, bool)
    below = [k for k, i in enumerate(order, 1) if p_values[i] <= k / m * rate]
    if below:
        passed[order[:max(below)]] = True
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs_dir", help="directory holding one subdirectory per experiment, as written by crawl.sh")
    parser.add_argument("reference", help="experiment of the immediate-reward crawler")
    parser.add_argument("experiments", nargs="+", help="experiments of multi-hop crawlers")
    parser.add_argument("--output", default="multihop_comparison.csv")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--targets-curve", default="nb_data_resources.npy")
    parser.add_argument("--volume-curve", default="data_volumes.npy")
    args = parser.parse_args()

    rows = []
    for site in sorted(os.listdir(os.path.join(args.logs_dir, args.reference))):
        reference = load_runs(os.path.join(args.logs_dir, args.reference, site), args.targets_curve, args.volume_curve)
        if not reference:
            continue
        final_targets = np.median([t[-1] for t, _ in reference])
        final_volume = np.median([v[-1, 1] for _, v in reference])
        for experiment in args.experiments:
            site_dir = os.path.join(args.logs_dir, experiment, site)
            runs = load_runs(site_dir, args.targets_curve, args.volume_curve) if os.path.isdir(site_dir) else []
            if not runs:
                continue
            for fraction in FRACTIONS:
                ref_requests, ref_volumes = costs(reference, fraction * final_targets, fraction * final_volume)
                requests, volumes = costs(runs, fraction * final_targets, fraction * final_volume)
                for metric, values, ref_values in (("requests", requests, ref_requests), ("non_target_volume", volumes, ref_volumes)):
                    ratio, p_value = compare(values, ref_values)
                    rows.append({"experiment": experiment, "site": site, "metric": metric, "fraction": fraction,
                                 "median_ratio": ratio, "p_value": p_value})

    if not rows:
        raise SystemExit("no comparable runs found: each experiment directory must contain <site>/<run>/" + args.targets_curve)
    for experiment in args.experiments:
        selected = [r for r in rows if r["experiment"] == experiment]
        if not selected:
            continue
        corrected = benjamini_hochberg(np.array([r["p_value"] for r in selected]), args.alpha)
        for row, significant in zip(selected, corrected):
            row["significant_after_correction"] = bool(significant)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "site", "metric", "fraction", "median_ratio", "p_value", "significant_after_correction"])
        writer.writeheader()
        writer.writerows(rows)

    print("experiment | metric | fraction | geometric mean of median ratios | better / worse (p < alpha) | better / worse (after correction)")
    for experiment in args.experiments:
        for metric in ("requests", "non_target_volume"):
            for fraction in FRACTIONS:
                selected = [r for r in rows if r["experiment"] == experiment and r["metric"] == metric and r["fraction"] == fraction]
                if not selected:
                    continue
                mean = np.exp(np.mean([np.log(r["median_ratio"]) for r in selected]))
                better = sum(r["p_value"] < args.alpha and r["median_ratio"] < 1 for r in selected)
                worse = sum(r["p_value"] < args.alpha and r["median_ratio"] > 1 for r in selected)
                better_c = sum(r["significant_after_correction"] and r["median_ratio"] < 1 for r in selected)
                worse_c = sum(r["significant_after_correction"] and r["median_ratio"] > 1 for r in selected)
                print(f"{experiment} | {metric} | {fraction:.0%} | {mean:.3f} | {better} / {worse} | {better_c} / {worse_c}")


if __name__ == "__main__":
    main()
