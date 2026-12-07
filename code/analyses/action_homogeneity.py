import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np


def run_homogeneity(path, min_pages, purity_margin, null_draws, rng):
    productive_by_action = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            productive_by_action[row["action"]].append(float(row["reward"]) > 0)
    sizes, productive = [], []
    for pages in productive_by_action.values():
        if len(pages) >= min_pages:
            sizes.append(len(pages))
            productive.append(sum(pages))
    if not sizes:
        return None
    sizes, productive = np.array(sizes), np.array(productive)
    share = productive / sizes
    nb_pages = sizes.sum()
    impurity = float((sizes * np.minimum(share, 1 - share)).sum() / nb_pages)
    pure = float(sizes[(share <= purity_margin) | (share >= 1 - purity_margin)].sum() / nb_pages)
    # Null model: the same action sizes, filled with the same pages at random.
    pages = np.concatenate([np.r_[np.ones(k), np.zeros(s - k)] for s, k in zip(sizes, productive)])
    boundaries = np.cumsum(sizes)[:-1]
    null = []
    for _ in range(null_draws):
        rng.shuffle(pages)
        random_share = np.array([group.mean() for group in np.split(pages, boundaries)])
        null.append((sizes * np.minimum(random_share, 1 - random_share)).sum() / nb_pages)
    return {"actions": len(sizes), "pages": int(nb_pages), "productive_pages_share": float(productive.sum() / nb_pages),
            "impurity": impurity, "random_impurity": float(np.mean(null)), "pages_in_pure_actions_%": 100 * pure}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("runs", nargs="+", help="run directories of a multi-hop crawler, each containing page_rewards.csv")
    parser.add_argument("--min-pages", type=int, default=5)
    parser.add_argument("--purity-margin", type=float, default=0.1)
    parser.add_argument("--null-draws", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    measures = [m for m in (run_homogeneity(os.path.join(r, "page_rewards.csv"), args.min_pages, args.purity_margin, args.null_draws, rng)
                            for r in args.runs) if m]
    if not measures:
        raise SystemExit("no run with an action of at least --min-pages pages")
    median = {k: float(np.median([m[k] for m in measures])) for k in measures[0]}
    median["impurity_ratio_to_random"] = median["impurity"] / median["random_impurity"] if median["random_impurity"] > 0 else None
    with open(args.output, "w") as f:
        json.dump({"runs": len(measures), **median}, f, indent=1)


if __name__ == "__main__":
    main()
