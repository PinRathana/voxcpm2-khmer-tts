#!/usr/bin/env python3
"""
Compute average Mel Cepstral Distortion (MCD, DTW-aligned) between a
ground-truth directory and a synthesized-audio directory, matching files
by filename.

Usage:
    python calculate_mcd.py --ground-truth <dir> --synthesized <dir>
"""

import argparse
import glob
import os

from pymcd.mcd import Calculate_MCD


def calculate_average_mcd(ground_truth_dir, synthesized_dir, verbose=True):
    mcd_toolbox = Calculate_MCD(MCD_mode="dtw")

    gt_files = glob.glob(os.path.join(ground_truth_dir, "*.wav"))
    if not gt_files:
        print(f"No WAV files found in {ground_truth_dir}")
        return None

    total_mcd = 0.0
    valid_files_count = 0

    for gt_path in gt_files:
        filename = os.path.basename(gt_path)
        synth_path = os.path.join(synthesized_dir, filename)

        if os.path.exists(synth_path):
            try:
                mcd_value = mcd_toolbox.calculate_mcd(gt_path, synth_path)
                total_mcd += mcd_value
                valid_files_count += 1
                if verbose:
                    print(f"Processed {filename}: MCD = {mcd_value:.2f}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")
        else:
            print(f"Warning: No matching synthesized file found for {filename}")

    if valid_files_count > 0:
        return total_mcd / valid_files_count
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", type=str, required=True)
    parser.add_argument("--synthesized", type=str, required=True)
    parser.add_argument("--quiet", action="store_true", help="Suppress per-file output")
    args = parser.parse_args()

    avg_mcd = calculate_average_mcd(args.ground_truth, args.synthesized, verbose=not args.quiet)

    if avg_mcd is not None:
        print(f"\n>> AVERAGE MCD: {avg_mcd:.2f} dB "
              f"({os.path.basename(args.synthesized.rstrip('/'))})\n")
    else:
        print("\n>> No matched file pairs found; could not compute MCD.\n")


if __name__ == "__main__":
    main()
