#!/usr/bin/env python3
"""
Generate zero-shot synthesized audio using VoxCPM2 (base pretrained model,
voice-cloning mode), matching filenames with the ground_truth set for MCD
comparison.

IMPORTANT: load_denoiser=False is set explicitly, and model.generate() is
called with only (text, prompt_wav_path, prompt_text) -- matching
generate_finetuned.py exactly. An earlier version of this script passed an
extra reference_wav_path argument and left the denoiser at its default
(enabled), which made zero-shot and fine-tuned outputs pipeline-inconsistent
and invalidated early MCD comparisons. See docs/BUGS.md.
"""

import soundfile as sf
import argparse
import logging
import json
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-list", type=str, required=True)
    parser.add_argument("--ref-audio", type=str, required=True)
    parser.add_argument("--ref-text", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="openbmb/VoxCPM2",
                         help="Hugging Face Hub ID or local path to base VoxCPM2 weights")
    args = parser.parse_args()

    from voxcpm import VoxCPM
    logger.info(f"Loading VoxCPM2 base model (zero-shot, no checkpoint): {args.base_model}")
    model = VoxCPM.from_pretrained(args.base_model, load_denoiser=False)
    logger.info("VoxCPM2 base model loaded")

    with open(args.eval_list, encoding="utf-8") as f:
        eval_entries = json.load(f)
    logger.info(f"Loaded {len(eval_entries)} eval entries")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, entry in enumerate(eval_entries, start=1):
        text = entry["text"]
        gt_filename = os.path.basename(entry["audio_path"])
        out_path = output_dir / gt_filename

        if out_path.exists():
            logger.info(f"--- {i}/{len(eval_entries)}: {gt_filename} (already exists, skipping) ---")
            continue

        logger.info(f"--- {i}/{len(eval_entries)}: {gt_filename} ---")
        try:
            wav = model.generate(
                text=text,
                prompt_wav_path=args.ref_audio,
                prompt_text=args.ref_text,
            )
            sf.write(str(out_path), wav, model.tts_model.sample_rate)
            logger.info(f"Saved: {out_path}")
        except Exception as e:
            logger.error(f"Failed on {gt_filename}: {e}")

    logger.info("All done ✓")


if __name__ == "__main__":
    main()
