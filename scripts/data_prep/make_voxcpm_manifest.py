"""
Convert a Story / Chapter / Speaker corpus (each speaker folder containing a
transcript.csv and its .wav files) into VoxCPM2 JSONL manifests
(train.jsonl / val.jsonl).

Run in Colab, e.g.:
    python make_voxcpm_manifest.py \
        --root "/content/drive/MyDrive/AI Sound Record/sabay-corpus/Female" \
        --out_dir "/content/drive/MyDrive/VoxCPM2_FullDataset/voxcpm_manifests/female_full" \
        --val_ratio 0.1 \
        --ref_audio_ratio 0.4 \
        --text_field normalized_text

This is the script actually used in this project (invoked with
--ref_audio_ratio 0.4 --text_field normalized_text on the full 19.03-hour
female corpus, producing train.jsonl / val.jsonl at a 90/10 split, seed 42).
The resulting split was verified identical in content to OmniVoice's
independently-built split of the same source corpus -- see docs/BUGS.md.
"""

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

try:
    import soundfile as sf
except ImportError:
    sf = None
    print("Warning: soundfile not installed, duration will be omitted. "
          "Run: pip install soundfile", file=sys.stderr)


def slugify(name: str) -> str:
    """'1-Bopha Cheangmai' -> 'bopha_cheangmai'"""
    name = re.sub(r"^\d+[-_]*", "", name)  # strip leading index like "1-"
    name = name.strip().lower()
    name = re.sub(r"[^\w]+", "_", name, flags=re.UNICODE)
    return name.strip("_")


def get_duration(wav_path: Path):
    if sf is None:
        return None
    try:
        info = sf.info(str(wav_path))
        return round(info.frames / info.samplerate, 3)
    except Exception as e:
        print(f"  ! could not read duration for {wav_path}: {e}", file=sys.stderr)
        return None


def collect_samples(root: Path, text_field: str):
    """
    Walk root/<Story>/<Chapter>/<Speaker>/transcript.csv
    Returns a list of dicts, grouped later by (story_slug, speaker_folder) for ref_audio sampling.
    """
    samples = []
    story_dirs = sorted([d for d in root.iterdir() if d.is_dir()])

    for story_dir in story_dirs:
        story_slug = slugify(story_dir.name)
        chapter_dirs = sorted([d for d in story_dir.iterdir() if d.is_dir()])

        for chapter_dir in chapter_dirs:
            speaker_dirs = sorted([d for d in chapter_dir.iterdir() if d.is_dir()])

            for speaker_dir in speaker_dirs:
                csv_path = speaker_dir / "transcript.csv"
                if not csv_path.exists():
                    print(f"  ! no transcript.csv in {speaker_dir}, skipping", file=sys.stderr)
                    continue

                with open(csv_path, "r", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    if text_field not in reader.fieldnames:
                        print(f"  ! '{text_field}' not found in {csv_path} "
                              f"(columns: {reader.fieldnames}), skipping file", file=sys.stderr)
                        continue

                    for row in reader:
                        file_id = row["audio_filename"].strip()
                        text = row[text_field].strip()
                        if not file_id or not text:
                            continue

                        wav_path = speaker_dir / f"{file_id}.wav"
                        if not wav_path.exists():
                            print(f"  ! missing wav: {wav_path}", file=sys.stderr)
                            continue

                        unique_id = f"{story_slug}__{file_id}"
                        group_key = f"{story_slug}__{speaker_dir.name}"  # for ref_audio sampling

                        samples.append({
                            "unique_id": unique_id,
                            "audio": str(wav_path),
                            "text": text,
                            "group_key": group_key,
                            "duration": get_duration(wav_path),
                        })

    return samples


def assign_ref_audio(samples, ref_audio_ratio: float, seed: int = 42):
    """Randomly assign ref_audio to a fraction of samples, sampled from the same group_key."""
    rng = random.Random(seed)

    by_group = {}
    for s in samples:
        by_group.setdefault(s["group_key"], []).append(s)

    for s in samples:
        if rng.random() < ref_audio_ratio:
            group = by_group[s["group_key"]]
            candidates = [c for c in group if c["unique_id"] != s["unique_id"]]
            if candidates:
                s["ref_audio"] = rng.choice(candidates)["audio"]

    return samples


def write_jsonl(samples, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            entry = {"audio": s["audio"], "text": s["text"]}
            if s.get("duration") is not None:
                entry["duration"] = s["duration"]
            if s.get("ref_audio"):
                entry["ref_audio"] = s["ref_audio"]
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Path to the corpus root (Story/Chapter/Speaker structure)")
    parser.add_argument("--out_dir", required=True, help="Where to write train.jsonl / val.jsonl")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--ref_audio_ratio", type=float, default=0.4)
    parser.add_argument("--text_field", default="normalized_text",
                         choices=["normalized_text", "raw_text"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)

    print(f"Scanning {root} ...")
    samples = collect_samples(root, args.text_field)
    print(f"Found {len(samples)} valid (audio, text) pairs.")

    if not samples:
        print("No samples found, check --root and folder structure.", file=sys.stderr)
        sys.exit(1)

    samples = assign_ref_audio(samples, args.ref_audio_ratio, seed=args.seed)

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    n_val = max(1, int(len(samples) * args.val_ratio))
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    write_jsonl(train_samples, out_dir / "train.jsonl")
    write_jsonl(val_samples, out_dir / "val.jsonl")

    n_with_ref = sum(1 for s in samples if s.get("ref_audio"))
    total_duration = sum(s["duration"] for s in samples if s.get("duration") is not None)

    print(f"\nDone.")
    print(f"  train.jsonl: {len(train_samples)} samples -> {out_dir / 'train.jsonl'}")
    print(f"  val.jsonl:   {len(val_samples)} samples -> {out_dir / 'val.jsonl'}")
    print(f"  samples with ref_audio: {n_with_ref} ({n_with_ref/len(samples)*100:.1f}%)")
    if total_duration:
        print(f"  total duration: {total_duration/3600:.2f} hours")


if __name__ == "__main__":
    main()
