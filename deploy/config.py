"""
Central configuration — edit HF_MODEL_IDS after running upload_models.py
"""

HF_MODEL_IDS = [
    "Abhiram9491/prediction-bert-freeze3-bestloss",
    "Abhiram9491/prediction-bert-freeze3-bestf1",
    "Abhiram9491/prediction-bert-bestf10.76",
]

THRESHOLD   = 0.20   # pre-tuned on val set, β=2 recall-optimised
MAX_LEN     = 128
BATCH_SIZE  = 8

API_BASE        = "https://api.ai.it.ufl.edu"
PRIMARY_MODEL   = "gpt-5"
EMBEDDING_MODEL = "nomic-embed-text-v1.5"
CLAUDE_MODEL   = "claude-4-sonnet"
GEMINI_MODEL   = "gemini-2.5-pro"

LLM_OPTIONS = {
    "GPT-5":          "gpt-5",
    "Gemini 2.5 Pro": "gemini-2.5-pro",
}

# Shown in the Model Performance tab — update if you retrain
MODEL_STATS = {
    "BERT Ensemble":    "3 × DeBERTa-v3-small",
    "Test F1":          0.7222,
    "Recall":           0.857,
    "Precision":        0.532,
    "Threshold":        0.20,
    "Beta (tuning)":    2.0,
    "Training sentences": "~2,800",
    "Outlets covered":  "Breitbart, NYT, WSJ, DailyKos, Townhall",
    "Note": "Recall-optimised: model accepts more false positives to avoid missing real predictions",
}
