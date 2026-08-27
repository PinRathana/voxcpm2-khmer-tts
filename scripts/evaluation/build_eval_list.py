#!/usr/bin/env python3
"""
Build a story-stratified MCD evaluation set from the held-out (dev) split,
and copy the corresponding ground-truth audio into a local directory.

Samples proportionally from each story so no single story dominates the
evaluation set, using a fixed random seed for reproducibility.
"""

import json
import os
import shutil
import random
import argparse
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-jsonl", type=str, required=True,
                         help="Path to dev.jsonl (held-out split)")
    parser.add_argument("--ground-truth-dir", type=str, required=True,
                         help="Directory to copy ground-truth audio into")
    parser.add_argument("--eval-list-out", type=str, required=True,
                         help="Path to write the resulting mcd_eval_list.json")
    parser.add_argument("--target-total", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.ground_truth_dir, exist_ok=True)

    with open(args.dev_jsonl, encoding="utf-8") as f:
        dev_entries = [json.loads(l) for l in f if l.strip()]

    print(f"Total dev entries available: {len(dev_entries)}")

    by_story = defaultdict(list)
    for e in dev_entries:
        by_story[e["story"]].append(e)

    stories = sorted(by_story.keys())
    print(f"Found {len(stories)} stories")

    total_dev = sum(len(v) for v in by_story.values())
    allocation = {}
    for s in stories:
        share = len(by_story[s]) / total_dev
        n = max(1, round(share * args.target_total))
        allocation[s] = min(n, len(by_story[s]))

    diff = args.target_total - sum(allocation.values())
    if diff != 0:
        ordered = sorted(stories, key=lambda s: len(by_story[s]), reverse=(diff > 0))
        i = 0
        while diff != 0 and i < len(ordered) * 3:
            s = ordered[i % len(ordered)]
            if diff > 0 and allocation[s] < len(by_story[s]):
                allocation[s] += 1
                diff -= 1
            elif diff < 0 and allocation[s] > 1:
                allocation[s] -= 1
                diff += 1
            i += 1

    eval_subset = []
    for s in stories:
        pool = by_story[s][:]
        random.shuffle(pool)
        chosen = pool[: allocation[s]]
        eval_subset.extend(chosen)
        print(f"  Selected {len(chosen)} / {len(pool)} from {s}")

    random.shuffle(eval_subset)
    print(f"\nTotal selected: {len(eval_subset)}")

    copied = 0
    for e in eval_subset:
        src = e["audio_path"]
        filename = os.path.basename(src)
        dst = os.path.join(args.ground_truth_dir, filename)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied += 1

    print(f"Copied {copied} new ground truth files -> {args.ground_truth_dir}")

    with open(args.eval_list_out, "w", encoding="utf-8") as f:
        json.dump(eval_subset, f, ensure_ascii=False, indent=2)

    print(f"Saved eval list ({len(eval_subset)} entries) -> {args.eval_list_out}")


if __name__ == "__main__":
    main()
