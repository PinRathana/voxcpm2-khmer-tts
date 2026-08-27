# VoxCPM2 Khmer TTS

Fine-tune [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB) — a
diffusion-transformer-based voice-cloning TTS model — on Khmer speech using
LoRA, and evaluate it against its own zero-shot baseline.

## About

Khmer is a low-resource language for TTS: pretrained models rarely support
it out of the box, and high-quality Khmer speech corpora are scarce. This
project fine-tunes VoxCPM2 with LoRA (rank 64) on a single-narrator,
19-hour Khmer corpus and asks two questions:

1. How well does VoxCPM2 synthesize Khmer speech **zero-shot** (no
   Khmer-specific training)?
2. How much does LoRA fine-tuning improve on that baseline, and does the
   checkpoint with the lowest validation loss actually produce the best
   speech?

## Pipeline

```
raw audio + transcripts (story / chapter / speaker / transcript.csv)
        |  make_voxcpm_manifest.py
        v
train.jsonl / val.jsonl  (90/10 split, seed 42)
        |  train.sh  (LoRA, rank 64 / alpha 128)
        v
VoxCPM2 LoRA checkpoints  (every 500 steps, lora_config.json + lora_weights.safetensors)
        |
        +-- build_eval_list.py     -> shared 150-file ground-truth set
        +-- generate_zeroshot.py   -> zero-shot synthesized audio
        +-- generate_finetuned.py  -> per-checkpoint synthesized audio
        |
        v
        calculate_mcd.py  ->  MCD score per checkpoint vs. shared test set
        gradio_demo.py    ->  interactive baseline vs. fine-tuned comparison
```

The **shared 150-file test set** is what makes the zero-shot-vs-fine-tuned
comparison valid: every checkpoint is scored against the *same* held-out
utterances, and — verified in `docs/BUGS.md` §3 — against the
`omnivoice-khmer-tts` repo's identical held-out split too.

## Results summary

| Configuration | Validation Loss | Average MCD (dB) |
|---|---|---|
| Zero-shot (pretrained) | 0.9408 | **6.52 (best)** |
| Fine-tuned, step 1,500 | 0.7441 (lowest logged) | 6.86 |
| Fine-tuned, step 4,999 | 0.7525 | 6.82 |

Lower is better for both columns. Fine-tuned checkpoints achieved
substantially lower validation loss and sounded more natural in informal
listening, yet both scored worse on MCD than the zero-shot baseline —
the checkpoint with the lowest logged loss (step 1,500) was not the best
performer on the objective metric. Pipeline consistency, LoRA loading, and
timing/duration were all independently verified to rule out an evaluation
bug (see docs/BUGS.md §4), so this looks like a genuine case of MCD
diverging from perceived quality rather than a broken measurement. A formal
MOS (Mean Opinion Score) listening study with native Khmer speakers would
be the natural next step to settle which checkpoint is actually better —
this project did not have the resources to run one, so the fine-tuned
checkpoints should not be assumed worse in practice just because they
scored worse on MCD.

## Quickstart

```bash
# 1. Clone this repo and VoxCPM, install both
git clone https://github.com/PinRathana/voxcpm2-khmer-tts.git
cd voxcpm2-khmer-tts
git clone https://github.com/OpenBMB/VoxCPM.git
cd VoxCPM && pip install -e . && cd ..
pip install -r requirements.txt

# 2. Download base weights and build the dataset manifest
python -c "from huggingface_hub import snapshot_download; \
    snapshot_download(repo_id='openbmb/VoxCPM2', local_dir='$DATA_DIR/pretrained_VoxCPM2')"

python scripts/data_prep/make_voxcpm_manifest.py \
    --root "/path/to/corpus/Female" \
    --out_dir "$DATA_DIR/voxcpm_manifests/female_full" \
    --val_ratio 0.1 --ref_audio_ratio 0.4 --text_field normalized_text

# 3. Fine-tune with LoRA
#    (edit configs/train_config_lora.yaml paths first)
bash scripts/train/train.sh VoxCPM configs/train_config_lora.yaml

# 4. Build the evaluation set, synthesize, and score
python scripts/evaluation/build_eval_list.py \
    --dev-jsonl "$DATA_DIR/voxcpm_manifests/female_full/val.jsonl" \
    --ground-truth-dir "$DATA_DIR/eval/ground_truth" \
    --eval-list-out "$DATA_DIR/eval/mcd_eval_list.json"

python scripts/synthesis/generate_finetuned.py \
    --eval-list "$DATA_DIR/eval/mcd_eval_list.json" \
    --ref-audio /path/to/reference_clip.wav --ref-text "<transcript>" \
    --base-model "$DATA_DIR/pretrained_VoxCPM2" \
    --lora-weights-path "$DATA_DIR/voxcpm_checkpoints/female_full_lora/step_0001500" \
    --output-dir "$DATA_DIR/eval/synthesized_step1500"

python scripts/evaluation/calculate_mcd.py \
    --ground-truth "$DATA_DIR/eval/ground_truth" \
    --synthesized "$DATA_DIR/eval/synthesized_step1500"
```

`$DATA_DIR` is wherever you want base weights, checkpoints, manifests, and
evaluation artifacts stored (e.g. a Google Drive-mounted path in Colab). See
[`docs/REPRODUCE.md`](docs/REPRODUCE.md) for every step, every flag
explained, and how to reuse `omnivoice-khmer-tts`'s ground-truth set. To try
it interactively: `python scripts/demo/gradio_demo.py`.

## Configuration

| File | Purpose |
|---|---|
| `configs/train_config_lora.yaml` | LoRA rank/alpha/targets, learning rate, batch size, manifest and checkpoint paths |

Key hyperparameters actually used in this project: LoRA rank `64`, alpha
`128`, applied to attention projections (q/k/v/o) in both the
language-model and diffusion-transformer towers; learning rate `1e-4`;
checkpoints saved every 500 steps. Full details in Section 4.2 of the
accompanying technical report.

## Model and dataset at a glance

- Base model: `openbmb/VoxCPM2`
- Fine-tuning: LoRA, rank 64 / alpha 128, attention projections only
  (fusion/projection layers not adapted)
- Dataset: single-narrator (female) Khmer corpus, 11,746 clips, 19.03 hours, 10 stories
- Split: 90% train / 10% val, random seed 42

## Repository layout

```
voxcpm2-khmer-tts/
├── configs/            LoRA training config
├── scripts/
│   ├── data_prep/      raw corpus -> train/val JSONL manifests
│   ├── train/           training launch wrapper
│   ├── synthesis/       zero-shot and fine-tuned (LoRA) checkpoint generation
│   ├── evaluation/      MCD scoring, eval-set construction, cleanup
│   └── demo/            Gradio side-by-side baseline vs. fine-tuned demo
└── docs/                reproduction recipe, bugs found and fixed
```

## Documentation

- [`docs/REPRODUCE.md`](docs/REPRODUCE.md) — exact reproduction recipe, start to finish, every flag explained.
- [`docs/BUGS.md`](docs/BUGS.md) — issues found during development (custom LoRA checkpoint format, denoiser/pipeline inconsistency, split-overlap verification) and the fine-tuned-vs-zero-shot MCD finding, with the investigation that ruled out pipeline error.

## Requirements

- A CUDA GPU is required for fine-tuning and speech synthesis. Evaluation-set
  construction and MCD scoring run on CPU. This project used a Google Colab
  T4 instance for fine-tuning and an A100 instance for batch MCD generation.
- See `requirements.txt` for pinned package versions (extracted from the
  actual environment used, including the exact VoxCPM commit hash this
  project was built against).

## License

[INFORMATION NEEDED — confirm license before publishing]
