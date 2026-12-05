"""Fine-tune a decision judge with OneJev while preserving its attention/readout configuration."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def settings(base, train, media_root, steps, seed, epochs=1):
    """The settings that identify a fine-tuning run (a finished run with other settings is an error)."""
    s = dict(
        base=base,
        train=str(Path(train).resolve()),
        media_root=str(Path(media_root).resolve()),
        train_sha256=hashlib.sha256(Path(train).read_bytes()).hexdigest(),
        steps=steps,
        seed=seed,
        lr=1e-4,
        rows_per_step=16,
        lora_r=32,
        lora_alpha=64,
    )
    if epochs != 1:
        s["epochs"] = epochs  # absent for the original one-pass runs, so their records still match
    return s


def training_command(python, model, train, media_root, out, steps, seed, attention, epochs=1):
    """The OneJev `train.sft` command line, keeping the base model's attention and readout."""
    out = Path(out).resolve()
    # fmt: off
    return [
        python, "-m", "train.sft",
        "--model", model,
        "--train", str(Path(train).resolve()),
        "--multimodal",
        "--media-root", str(Path(media_root).resolve()),
        "--name", "sft",
        "--runs-dir", str(out),
        "--lr", "1e-4",
        "--epochs", str(epochs),
        "--max-len", "4096",
        "--batch-tokens", "16384",
        "--max-rows", "16",
        "--accum-rows", "16",
        "--lora-r", "32",
        "--lora-alpha", "64",
        "--max-steps", str(steps),
        "--seed", str(seed),
        "--log-every", "10",
        "--save-every", "10000",
        "--merge",
        "--merged-dir", str(out / "merged"),
        "--lora-autocast",
        "--attention", attention,
        "--readout", "slot_lm",
    ]
    # fmt: on


def completed(out, expected):
    """True if `out` holds a finished run with exactly these settings."""
    out = Path(out)
    marker = out / "finetune_config.json"
    if not marker.exists():
        return False
    cfg = json.loads(marker.read_text())
    if cfg["settings"] != expected:
        raise ValueError("Joey fine-tuning settings/data changed; use a fresh JOEY_FT_DIR")
    if not (out / "merged/config.json").is_file() or not any((out / "merged").glob("*.safetensors")):
        raise ValueError("Joey completion record exists but merged model files are missing")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--media-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--onejev", required=True)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="passes over the rows; --steps caps the total "
        "(OneJev stops at the end of the last epoch, so small row sets need several)",
    )
    a = ap.parse_args()

    if a.steps <= 0:
        ap.error("--steps must be positive")
    expected = settings(a.base, a.train, a.media_root, a.steps, a.seed, a.epochs)
    if completed(a.out, expected):
        print(f"exists: {a.out}/merged (matching fine-tuning settings)")
        return

    from qev.mm_engine import local_model_dir
    from qev.readout import ReadoutConfig

    base = Path(local_model_dir(a.base)).resolve()
    readout = ReadoutConfig.load(base)
    if readout.readout != "slot_lm":
        raise SystemExit(
            "This fine-tuner expects Joey's slot_lm readout; a trained pointer head needs separate initialization"
        )

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    command = training_command(
        sys.executable, str(base), a.train, a.media_root, out, a.steps, a.seed, readout.attention, a.epochs
    )
    print(f"Joey fine-tuning: attention={readout.attention}, readout={readout.readout}, steps={a.steps}", flush=True)
    subprocess.run(command, cwd=Path(a.onejev).resolve(), check=True)

    merged = out / "merged"
    if not (merged / "config.json").is_file() or not any(merged.glob("*.safetensors")):
        raise RuntimeError("OneJev finished without a merged model")
    readout.save(merged)
    # The fine-tuned model has no fitted calibration: use temperature 1, not stale base-model temperatures.
    if (merged / "calibration.json").exists():
        raise RuntimeError("Unexpected calibration.json in merged model; use a fresh JOEY_FT_DIR")

    marker = dict(
        settings=expected,
        base_snapshot=str(base),
        attention=readout.attention,
        readout=readout.readout,
        calibration="none",
        command=command,
    )
    (out / "finetune_config.json").write_text(json.dumps(marker, indent=2) + "\n")
    print(f"saved {merged}", flush=True)


if __name__ == "__main__":
    main()
