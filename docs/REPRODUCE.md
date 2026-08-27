# Reproduction Recipe

Start-to-finish steps to reproduce this project's VoxCPM2 results.

## 1. Environment

```bash
git clone https://github.com/OpenBMB/VoxCPM.git
cd VoxCPM
pip install -e .
pip install -r ../requirements.txt
```

Fine-tuning was run on a Google Colab A100 GPU instance (high-RAM shape).
MCD generation/evaluation was run on an A100 GPU or T4 GPU instance.

## 2. Download base model weights

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="openbmb/VoxCPM2", local_dir="/path/to/pretrained_VoxCPM2")
```

## 3. Data preparation

```bash
python scripts/data_prep/make_voxcpm_manifest.py \
    --root "/path/to/corpus/Female" \
    --out_dir "/path/to/voxcpm_manifests/female_full" \
    --val_ratio 0.1 \
    --ref_audio_ratio 0.4 \
    --text_field normalized_text
```

Produces `train.jsonl` / `val.jsonl` (90/10 split, seed 42, per `--val_ratio 0.1`).
Each entry contains `audio` and `text`, plus `duration` when readable. For a
random `--ref_audio_ratio` fraction of samples (40% in this project), a
`ref_audio` field is also assigned — a different clip from the same
story+speaker group, used as the voice-conditioning reference during
training. This split was verified identical in content to the
`omnivoice-khmer-tts` repo's split of the same source corpus, despite the
two manifests using different filename conventions (see `docs/BUGS.md`).

## 4. Fine-tuning

Edit `configs/train_config_lora.yaml` to point `pretrained_path`,
`train_manifest`, `val_manifest`, `save_path`, and `tensorboard` at your
paths, then:

```bash
bash scripts/train/train.sh /path/to/VoxCPM configs/train_config_lora.yaml
```

Checkpoints are saved every 500 steps (`save_interval`) under `save_path`,
each as a folder (e.g. `step_0001500/`) containing `lora_config.json` and
`lora_weights.safetensors`.

## 5. Build the evaluation set

```bash
python scripts/evaluation/build_eval_list.py \
    --dev-jsonl /path/to/voxcpm_manifests/female_full/val.jsonl \
    --ground-truth-dir /path/to/eval/ground_truth \
    --eval-list-out /path/to/eval/mcd_eval_list.json \
    --target-total 150
```

If sharing one evaluation set with `omnivoice-khmer-tts`, reuse that repo's
`ground_truth` directory and `mcd_eval_list.json` directly — the two
projects' held-out splits were confirmed identical in content.

## 6. Generate synthesized audio

Zero-shot baseline:
```bash
python scripts/synthesis/generate_zeroshot.py \
    --eval-list /path/to/eval/mcd_eval_list.json \
    --ref-audio /path/to/reference_clip.wav \
    --ref-text "<reference transcript>" \
    --base-model /path/to/pretrained_VoxCPM2 \
    --output-dir /path/to/eval/synthesized_zeroshot
```

Fine-tuned checkpoint:
```bash
python scripts/synthesis/generate_finetuned.py \
    --eval-list /path/to/eval/mcd_eval_list.json \
    --ref-audio /path/to/reference_clip.wav \
    --ref-text "<reference transcript>" \
    --base-model /path/to/pretrained_VoxCPM2 \
    --lora-weights-path /path/to/voxcpm_checkpoints/female_full_lora/step_0001500 \
    --output-dir /path/to/eval/synthesized_step1500
```

Repeat per checkpoint to be evaluated.

## 7. Clean the ground-truth directory (if the eval list was ever expanded)

```bash
python scripts/evaluation/clean_ground_truth.py \
    --eval-list /path/to/eval/mcd_eval_list.json \
    --ground-truth-dir /path/to/eval/ground_truth
```

## 8. Compute MCD

```bash
python scripts/evaluation/calculate_mcd.py \
    --ground-truth /path/to/eval/ground_truth \
    --synthesized /path/to/eval/synthesized_step1500
```

Repeat for each configuration (zero-shot and every fine-tuned checkpoint)
against the same ground-truth directory.
