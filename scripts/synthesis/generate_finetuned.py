#!/usr/bin/env python3
"""
Generate synthesized audio using a FINE-TUNED VoxCPM2 LoRA checkpoint,
matching filenames with the ground_truth set for MCD comparison.

Uses VoxCPM's native `lora_weights_path` argument to VoxCPM.from_pretrained(),
which loads this project's custom LoRA checkpoint format (lora_config.json +
lora_weights.safetensors) directly -- no `peft` dependency needed. See
docs/BUGS.md for the debugging history behind this.

Pipeline-verified consistent with generate_zeroshot.py: load_denoiser=False,
identical model.generate() arguments, sample rate read dynamically from the
loaded model rather than hardcoded.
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
    parser.add_argument("--base-model", type=str, required=True,
                         help="Path to the base VoxCPM2 model (LoRA weights are applied on top of this)")
    parser.add_argument("--lora-weights-path", type=str, required=True,
                         help="Path to the LoRA checkpoint folder, e.g. .../step_0001500")
    args = parser.parse_args()

    from voxcpm import VoxCPM

    logger.info(f"Loading VoxCPM2 base model with LoRA: {args.lora_weights_path}")
    model = VoxCPM.from_pretrained(
        args.base_model,
        lora_weights_path=args.lora_weights_path,
        load_denoiser=False,
    )
    logger.info("Model loaded (denoiser disabled, LoRA applied)")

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
