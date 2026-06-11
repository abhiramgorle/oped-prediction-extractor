"""
LLM enrichment pipeline.
BERT identifies predictions; this module only enriches confirmed sentences:
  - deadline estimation + verifiability/certainty scores
  - grading (if deadline has passed)
  - Claude + Gemini cross-verification
"""

import json
import re
import os
import pathlib
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from dotenv import load_dotenv

# Load .env first, then fall back to .env.example (for local dev without a .env file)
_HERE = pathlib.Path(__file__).parent
load_dotenv(_HERE / ".env")
load_dotenv(_HERE / ".env.example", override=False)

from config import API_BASE, PRIMARY_MODEL, CLAUDE_MODEL, GEMINI_MODEL


def _get_client() -> OpenAI:
    """Always read the API key fresh so env changes after import are picked up."""
    api_key = os.getenv("navigator_api", "")
    if not api_key:
        raise RuntimeError(
            "navigator_api key not found. "
            "Set it in deploy/.env or in Hugging Face Spaces → Settings → Secrets."
        )
    return OpenAI(api_key=api_key, base_url=API_BASE)


def _safe_json(text: str, default):
    try:
        text = text.strip()
        text = ''.join(c for c in text if ord(c) >= 32 or c in '\t\n\r')
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            text = match.group()
        return json.loads(text)
    except Exception:
        return default


# ── Enrichment (date + verifiability + certainty) ────────────────────────────

_ENRICH_SYSTEM = """
You are a prediction analyst. A sentence has already been identified as a verifiable
prediction by a fine-tuned classifier. Your job is NOT to re-judge whether it is a
prediction — it is. A surrounding context excerpt from the article is provided to help
you understand the topic and timeframe. Your job is to estimate:

1. deadline_estimate: When can this prediction be verified? Give a concrete YYYY-MM-DD.
   - If a timeframe is mentioned (e.g. "by next year", "within 6 months"), convert it.
   - If no timeframe is given, estimate within 5 years from the article year.
   - NEVER output "UNKNOWN".

2. deadline_confidence (1-5): How confident are you in that date?
   1 = pure guess, 5 = explicit date stated in the text.

3. verifiability_score (1-5): How easily can this be fact-checked?
   1 = very hard (vague), 5 = very easy (specific, measurable).

4. certainty_score (1-5): How strongly worded is the prediction?
   1 = hedged ("might"), 5 = definitive ("will definitely").

5. falsifiable_event: Restate the prediction as a single, binary, time-bound claim that
   can be scored TRUE or FALSE with no ambiguity. No hedging ("might", "could"), no
   conditional clauses — one clean declarative sentence.
   Example: "Japan will transfer ≥$550 billion USD to U.S.-controlled investment vehicles by 2028-12-31."

6. success_condition: Precisely define what outcome makes this prediction TRUE.
   Use thresholds, named events, or measurable criteria where possible.
   Example: "Japan completes transfer of ≥$550 billion USD to the designated U.S. investment vehicles."

7. failure_condition: Precisely define what outcome makes this prediction FALSE.
   Example: "Japan transfers <$550 billion USD, or the deal collapses before any transfer."

8. attributed_to: Who made this prediction?
   - If the prediction is a direct quote or paraphrase from a named person, analyst,
     official, or institution OTHER than the article author, output their name and role
     (e.g. "Andy Laperriere, analyst at Piper Sandler" or "Treasury Secretary Scott Bessent").
   - If it is the article author's own assertion, output "Article Author".

Respond ONLY with valid JSON:
{
  "deadline_estimate": "YYYY-MM-DD",
  "deadline_confidence": 1,
  "verifiability_score": 1,
  "certainty_score": 1,
  "falsifiable_event": "...",
  "success_condition": "...",
  "failure_condition": "...",
  "attributed_to": "..."
}
"""


def enrich_prediction(sentence: str, article_year: int,
                      context: str = "", model: str = PRIMARY_MODEL) -> dict:
    default = {
        "deadline_estimate":   f"{article_year + 3}-12-31",
        "deadline_confidence": 1,
        "verifiability_score": 1,
        "certainty_score":     1,
        "falsifiable_event":   "",
        "success_condition":   "",
        "failure_condition":   "",
        "attributed_to":       "",
    }
    user_msg = f"Article year: {article_year}"
    if context:
        user_msg += f"\n\nContext:\n{context}"
    user_msg += f"\n\nPrediction: \"{sentence}\""
    try:
        resp = _get_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _ENRICH_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            response_format={"type": "json_object"},
        )
        return _safe_json(resp.choices[0].message.content, default)
    except Exception as e:
        print(f"[LLM ERROR] enrich_prediction failed: {e}")
        default["deadline_estimate"] = f"ERROR: {e}"
        return default


# ── Grading ───────────────────────────────────────────────────────────────────

_GRADE_SYSTEM = """
You are a fact-checker. Grade the accuracy of this prediction using your knowledge.
A surrounding context excerpt from the article is provided to help you understand
the topic and what the prediction refers to.
- "TRUE": clearly came to pass
- "FALSE": clearly did not come to pass
- "PARTIALLY_TRUE": mixed or partially fulfilled
- "UNVERIFIABLE": cannot determine with available knowledge

Respond ONLY with valid JSON:
{
    "grading": "TRUE" | "FALSE" | "PARTIALLY_TRUE" | "UNVERIFIABLE",
    "grading_justification": "brief summary of what happened"
}
"""


def grade_prediction(sentence: str, context: str = "",
                     model: str = PRIMARY_MODEL) -> dict:
    default = {"grading": "UNVERIFIABLE", "grading_justification": "Error"}
    user_msg = ""
    if context:
        user_msg += f"Context:\n{context}\n\n"
    user_msg += f'Grade this prediction: "{sentence}"'
    try:
        resp = _get_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _GRADE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            response_format={"type": "json_object"},
        )
        return _safe_json(resp.choices[0].message.content, default)
    except Exception as e:
        print(f"[LLM ERROR] grade_prediction failed: {e}")
        return {"grading": "Error", "grading_justification": str(e)}


# ── Cross-verification ────────────────────────────────────────────────────────

def _verify(sentence: str, grading: str, justification: str,
            model: str, agrees_key: str, context_key: str,
            context: str = "") -> dict:
    system = f"""
You are a secondary fact-checker reviewing another prediction grading.
A surrounding context excerpt from the article is provided to help you understand the topic.
Respond ONLY with valid JSON:
{{
    "{agrees_key}": "YES" | "NO" | "PARTIALLY",
    "{context_key}": "additional information or corrections"
}}
"""
    default = {agrees_key: "Error", context_key: "Error"}
    user_msg = ""
    if context:
        user_msg += f"Context:\n{context}\n\n"
    user_msg += (f'Prediction: "{sentence}"\nGrading: {grading}\n'
                 f'Justification: {justification}\nDo you agree?')
    try:
        resp = _get_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user_msg},
            ],
            response_format={"type": "json_object"},
        )
        return _safe_json(resp.choices[0].message.content, default)
    except Exception as e:
        print(f"[LLM ERROR] verify ({model}) failed: {e}")
        return {agrees_key: "Error", context_key: str(e)}


def verify_grading(sentence: str, grading: str, justification: str,
                   context: str = "") -> tuple[dict, dict]:
    """Run Claude and Gemini verification in parallel. Returns (claude_result, gemini_result)."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_claude  = pool.submit(_verify, sentence, grading, justification,
                                CLAUDE_MODEL,  "claude_agrees",  "claude_context", context)
        f_gemini  = pool.submit(_verify, sentence, grading, justification,
                                GEMINI_MODEL,  "gemini_agrees",  "gemini_context", context)
        return f_claude.result(), f_gemini.result()


# ── Orchestrator ──────────────────────────────────────────────────────────────

def _process_one(pred: dict, article_year: int, current_date: date, model: str) -> dict:
    sentence = pred["sentence"]
    sem_ctx  = pred.get("semantic_context", "")

    row = {
        "Prediction":           sentence,
        "Attributed To":        "",
        "Context":              sem_ctx,
        "BERT Confidence %":    round(pred["ensemble_prob"] * 100, 1),
        "Model Agreement":      f"{sum(1 for p in pred['model_probs'] if p >= 0.20)}/3",
        "Falsifiable Event":    "",
        "Success Condition":    "",
        "Failure Condition":    "",
        "Deadline":             "",
        "Deadline Confidence":  "",
        "Verifiability (1-5)":  "",
        "Certainty (1-5)":      "",
        "Grade":                "Pending (deadline not reached)",
        "Grade Justification":  "",
        "Claude Agrees":        "N/A",
        "Claude Context":       "N/A",
        "Gemini Agrees":        "N/A",
        "Gemini Context":       "N/A",
    }

    enriched = enrich_prediction(sentence, article_year, context=sem_ctx, model=model)
    deadline_str = enriched.get("deadline_estimate", f"{article_year + 3}-12-31")
    row["Attributed To"]       = enriched.get("attributed_to", "")
    row["Falsifiable Event"]   = enriched.get("falsifiable_event", "")
    row["Success Condition"]   = enriched.get("success_condition", "")
    row["Failure Condition"]   = enriched.get("failure_condition", "")
    row["Deadline"]            = deadline_str
    row["Deadline Confidence"] = enriched.get("deadline_confidence", "")
    row["Verifiability (1-5)"] = enriched.get("verifiability_score", "")
    row["Certainty (1-5)"]     = enriched.get("certainty_score", "")

    # Grade only if deadline has passed
    should_grade = True
    try:
        if date.fromisoformat(deadline_str) > current_date:
            should_grade = False
    except ValueError:
        pass

    if should_grade:
        graded = grade_prediction(sentence, context=sem_ctx, model=model)
        row["Grade"]               = graded.get("grading", "Error")
        row["Grade Justification"] = graded.get("grading_justification", "")
        if row["Grade"] not in ("Error", None):
            claude, gemini = verify_grading(
                sentence, row["Grade"], row["Grade Justification"], context=sem_ctx
            )
            row["Claude Agrees"]  = claude.get("claude_agrees", "Error")
            row["Claude Context"] = claude.get("claude_context", "")
            row["Gemini Agrees"]  = gemini.get("gemini_agrees", "Error")
            row["Gemini Context"] = gemini.get("gemini_context", "")

    return row


def enrich_all(predictions: list[dict], article_year: int,
               model: str = PRIMARY_MODEL,
               progress_fn=None) -> list[dict]:
    """
    Enrich all confirmed predictions in parallel (up to 8 workers).
    progress_fn(completed, total) is called after each finishes.
    """
    current_date = date.today()
    results_map  = {}
    total        = len(predictions)

    for i, pred in enumerate(predictions):
        pred["_idx"] = i

    with ThreadPoolExecutor(max_workers=min(8, total)) as pool:
        futures = {
            pool.submit(_process_one, pred, article_year, current_date, model): pred["_idx"]
            for pred in predictions
        }
        completed = 0
        for future in as_completed(futures):
            idx = futures[future]
            results_map[idx] = future.result()
            completed += 1
            if progress_fn:
                progress_fn(completed, total)

    return [results_map[i] for i in range(total) if i in results_map]
