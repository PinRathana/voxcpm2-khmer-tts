# Bugs Found and Fixed

## 1. LoRA checkpoint loading failure via standard PEFT

**Problem:** Loading a VoxCPM2 LoRA checkpoint with the standard Hugging
Face `peft` library (`PeftModel.from_pretrained`) failed with
`"Can't find 'adapter_config.json'"`.

**Cause:** This project's VoxCPM2 fine-tuning pipeline saves LoRA weights
in a custom format (`lora_config.json` + `lora_weights.safetensors`, with
`base_lm.*` / `base_dit.*`-prefixed parameter keys) rather than the standard
PEFT adapter format `peft` expects.

**Solution:** `VoxCPM.from_pretrained()` accepts a native
`lora_weights_path` argument that correctly loads this custom checkpoint
format internally — no `peft` dependency needed. Loading was verified
directly: all 384 saved LoRA parameters loaded successfully with none
skipped, and the adapted model's output was confirmed to differ
substantially from the un-adapted base model's output (mean absolute
waveform difference 0.050, max 0.671, on a shared test sentence).

**Status:** Resolved.

## 2. Inconsistent denoiser and generation arguments between zero-shot and fine-tuned scripts

**Problem:** Early MCD results for fine-tuned checkpoints appeared
implausible relative to informal listening impressions (fine-tuned audio
sounded better but scored worse).

**Cause:** The fine-tuned generation script omitted the `load_denoiser`
argument and so defaulted to `enable_denoiser=True` (routing output through
an auxiliary 16kHz denoising model), while the zero-shot script explicitly
set `load_denoiser=False`. Separately, the zero-shot script passed an extra
`reference_wav_path` argument to `model.generate()` not present in the
fine-tuned script.

**Solution:** Both `generate_zeroshot.py` and `generate_finetuned.py` in
this repo call `model.generate()` with identical arguments (`text`,
`prompt_wav_path`, `prompt_text` only) and both explicitly set
`load_denoiser=False`, matching the un-denoised ground-truth audio.

**Status:** Resolved.

## 3. Apparent zero overlap between OmniVoice and VoxCPM2 held-out splits

**Problem:** A direct filename comparison between this repo's `val.jsonl`
and the `omnivoice-khmer-tts` repo's `dev.jsonl` held-out sets showed 0
overlap on a sampled 150-file evaluation set, suggesting the two models
might have been evaluated on non-equivalent held-out data.

**Cause:** The two manifests use incompatible filename conventions for the
same underlying recordings — this repo's manifest preserves the corpus's
nested story/chapter/chunk folder structure with short filenames (e.g.
`SB_C_0043.wav`), while OmniVoice's manifest flattens this into one long
filename (e.g. `8-Soben_Kmean_Thnai_Bagnchob__Chapter_03__SB_C__SB_C_0043.wav`).
A naive `os.path.basename()` comparison could never match these two
conventions.

**Solution:** Reconstructing a common ID from each manifest's path
convention confirmed both training sets (10,572 / 10,572) and both
held-out sets (1,174 / 1,174) overlap 100% — the two models share an
identical split.

**Status:** Resolved.

## 4. Fine-tuned checkpoints scored worse than zero-shot on MCD

**Problem:** After correcting the pipeline inconsistencies in bug #2,
fine-tuned checkpoints (step 1,500: 6.86 dB; step 4,999: 6.82 dB) still
scored worse than the zero-shot baseline (6.52 dB), despite the fine-tuned
checkpoints showing substantially lower training loss and sounding, in
informal listening, more natural.

**Investigation:** No further pipeline fault was found.
- Duration/timing analysis showed the fine-tuned checkpoint's output
  duration was, if anything, more closely and consistently aligned to
  ground-truth duration than zero-shot (mean synth/gt duration ratio 1.256,
  stdev 0.142, vs. 1.281, stdev 0.190 for zero-shot), ruling out a
  speaking-rate mismatch explanation.
- LoRA loading was independently confirmed correct (bug #1).
- Sample rate, denoiser settings, and `generate()` arguments were confirmed
  identical between scripts (bug #2 fix).

**Most plausible explanation:** MCD, a frame-level spectral-distance metric
measured against one specific reference recording, does not necessarily
track perceived naturalness. The fine-tuned model's more expressive or
varied prosody may diverge further from this particular reference
recording's exact spectral path even while sounding more natural in
general.

**Status:** Open — documented as a genuine finding rather than a resolved
bug. A MOS (Mean Opinion Score) listening study would be needed to
determine whether the fine-tuned checkpoints are in fact perceptually
preferred despite the MCD result.
