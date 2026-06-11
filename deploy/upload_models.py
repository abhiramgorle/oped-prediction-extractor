"""
One-time script: upload the 3 ensemble checkpoints to Hugging Face Hub.

Steps:
  1. pip install huggingface_hub
  2. huggingface-cli login   (or set HF_TOKEN env var)
  3. Edit YOUR_HF_USERNAME below
  4. python upload_models.py
  5. Update config.py with the same model IDs
"""

YOUR_HF_USERNAME = "Abhiram9491"   # ← fill in before running

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os, sys

# Adjust these paths if running from outside the repo root
MODEL_MAP = {
    "models/freeze_3_bestloss":          f"{YOUR_HF_USERNAME}/prediction-bert-freeze3-bestloss",
    "models/freeze_3_bestf1":            f"{YOUR_HF_USERNAME}/prediction-bert-freeze3-bestf1",
    "models/best_checkpoint_bestf10.76": f"{YOUR_HF_USERNAME}/prediction-bert-bestf10.76",
}



for local_path, hf_id in MODEL_MAP.items():
    if not os.path.isdir(local_path):
        print(f"SKIP {local_path} — directory not found")
        continue
    print(f"\nUploading {local_path} → {hf_id} ...")
    tok = AutoTokenizer.from_pretrained(local_path)
    mdl = AutoModelForSequenceClassification.from_pretrained(local_path)
    tok.push_to_hub(hf_id, private=True)
    mdl.push_to_hub(hf_id, private=True)
    print(f"  Done → https://huggingface.co/{hf_id}")

print("\nAll models uploaded. Update HF_MODEL_IDS in config.py to match.")
