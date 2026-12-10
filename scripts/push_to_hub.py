"""Upload a trained model and its model card to the Hugging Face Hub.

    huggingface-cli login            # once, with a write token
    python scripts/push_to_hub.py --model runs/clean/breastdetectnet/seed0/best.keras \
        --run-dir runs/clean/breastdetectnet/seed0 --repo YOUR_HF_USERNAME/breastdetectnet
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to best.keras")
    ap.add_argument("--run-dir", required=True, help="Run folder with metrics.json, plots, splits.csv")
    ap.add_argument("--repo", required=True, help="e.g. your-username/breastdetectnet")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(args.model, tmp / "breastdetectnet.keras")
        shutil.copy(ROOT / "MODEL_CARD.md", tmp / "README.md")  # the Hub shows README.md as the card
        for name in ("metrics.json", "confusion_matrix.png", "training_curves.png", "splits.csv", "config_used.json"):
            if (Path(args.run_dir) / name).exists():
                shutil.copy(Path(args.run_dir) / name, tmp / name)
        api.upload_folder(folder_path=tmp, repo_id=args.repo, repo_type="model",
                          commit_message="Upload BreastDetectNet weights and model card")
    print(f"Done: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
