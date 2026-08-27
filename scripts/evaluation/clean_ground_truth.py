#!/usr/bin/env python3
"""
Remove any file from the ground_truth directory that is not present in the
current mcd_eval_list.json.

This addresses a bug found during the project: expanding the evaluation set
from 30 to 150 files added new ground-truth files but did not remove files
from the original set that were no longer selected, leaving orphaned files
that produced spurious "No matching synthesized file found" warnings during
evaluation. See docs/BUGS.md.
"""

import json
import os
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-list", type=str, required=True)
    parser.add_argument("--ground-truth-dir", type=str, required=True)
    args = parser.parse_args()

    with open(args.eval_list, encoding="utf-8") as f:
        eval_entries = json.load(f)

    expected_filenames = {os.path.basename(e["audio_path"]) for e in eval_entries}
    print(f"Eval list expects {len(expected_filenames)} files")

    current_files = {f for f in os.listdir(args.ground_truth_dir) if f.endswith(".wav")}
    print(f"ground_truth currently has {len(current_files)} files")

    orphans = current_files - expected_filenames
    print(f"Orphaned files to remove: {len(orphans)}")

    for f in orphans:
        os.remove(os.path.join(args.ground_truth_dir, f))

    remaining = len(os.listdir(args.ground_truth_dir))
    print(f"Cleaned. ground_truth now has {remaining} files")


if __name__ == "__main__":
    main()
