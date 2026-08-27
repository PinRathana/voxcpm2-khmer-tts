import gradio as gr
import soundfile as sf
import sys

sys.path.append("/content/VoxCPM/src")  # adjust to your VoxCPM install location
from voxcpm import VoxCPM

# ==============================
# Paths
# ==============================

BASE_MODEL = "openbmb/VoxCPM2"  # or a local snapshot path
LORA_CHECKPOINT = "voxcpm_checkpoints/female_full_lora/step_0001500"  # swap freely

# ==============================
# Load BOTH models once at startup
# ==============================

print("Loading zero-shot (baseline) VoxCPM2 model...")
baseline_model = VoxCPM.from_pretrained(BASE_MODEL, load_denoiser=False)
print("Baseline model loaded ✓")

print("Loading fine-tuned (LoRA) VoxCPM2 model...")
finetuned_model = VoxCPM.from_pretrained(
    BASE_MODEL,
    lora_weights_path=LORA_CHECKPOINT,
    load_denoiser=False,
)
print("Fine-tuned model loaded ✓")


def save_audio(wav, path, sample_rate=48000):
    sf.write(path, wav, sample_rate)
    return path


def generate_comparison(text, ref_audio, ref_text):
    baseline_wav = baseline_model.generate(
        text=text, prompt_wav_path=ref_audio, prompt_text=ref_text,
    )
    baseline_path = save_audio(baseline_wav, "/tmp/voxcpm_baseline_output.wav")

    finetuned_wav = finetuned_model.generate(
        text=text, prompt_wav_path=ref_audio, prompt_text=ref_text,
    )
    finetuned_path = save_audio(finetuned_wav, "/tmp/voxcpm_finetuned_output.wav")

    return baseline_path, finetuned_path


demo = gr.Interface(
    fn=generate_comparison,
    inputs=[
        gr.Textbox(label="Khmer Text to Generate", placeholder="Input Your Text"),
        gr.Audio(label="Reference Voice (upload or record)", type="filepath"),
        gr.Textbox(label="Reference Text (transcript of the reference audio)"),
    ],
    outputs=[
        gr.Audio(label="Baseline (Zero-Shot)"),
        gr.Audio(label="Fine-Tuned (LoRA)"),
    ],
    title="VoxCPM2 Khmer TTS — Baseline vs Fine-Tuned",
    description=(
        "Enter Khmer text and a reference voice sample to compare the original "
        "VoxCPM2 model against the Khmer LoRA fine-tuned version. Note: in this "
        "project's evaluation, the zero-shot baseline scored better on MCD than "
        "the fine-tuned checkpoints -- see docs/BUGS.md."
    ),
)

demo.launch(share=True, debug=True, allowed_paths=["/tmp"])
