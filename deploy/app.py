"""
Op-Ed Prediction Extractor & Grader
University of Florida — Journalism & AI Research

Two-stage pipeline:
  Stage 1 — BERT ensemble identifies prediction sentences (fast, free)
  Stage 2 — LLM enriches each: deadline, verifiability, grading
"""

import io
import os
import sys
import tempfile
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

from config import THRESHOLD, LLM_OPTIONS, MODEL_STATS
from predictor import run_ensemble
from llm_pipeline import enrich_all

_SAMPLE_ARTICLE = """President Trump moves so fast and announces so much that it's hard to sort the real from the hype. Cases in point are the invest-in-America promises that foreign governments have made as part of Mr. Trump's trade deals. They're so large they're unlikely to happen, and they raise serious questions about American governance and the power of the purse.

Mr. Trump heads to South Korea later this month for the annual APEC meetings, and Treasury Secretary Scott Bessent says the Administration is "about to finish up" negotiations over Seoul's promise to invest some $350 billion in the U.S. In return Mr. Trump cut his tariff on South Korea to 15% from 25%. Japan has also agreed to cut the U.S. a $550 billion check in return for a tariff reduction.

This sounds like a success until you examine the details of the memorandum of understanding with Japan. (South Korea's MOU is still being negotiated.) The Japan MOU says the money will be invested in "sectors deemed to advance economic and national security interests," such as metals, energy, artificial intelligence and quantum computing. But these aren't investments by private companies, like TSMC's decision to build a semiconductor plant in Arizona. These are government-to-government investments that will be entirely at the discretion of the U.S. government—meaning the President and his deputies. These are de facto sovereign-wealth funds administered without an appropriation or legislation from Congress.

Andy Laperriere of Piper Sandler detailed the extraordinary terms of the Japan deal in an eye-opening research note last week. The Administration will set up a special-purpose vehicle for each investment to be chosen by and controlled by the President or his preferred manager. Japan will have 45 days to pony up the cash. If Japan refuses, it could be hit with higher tariffs. Tokyo would be a limited partner in this government-equity deal. Japan and the U.S. government will split the profits, if there are any, until an unspecified "deemed allocation amount" is achieved. After that, the U.S. will receive 90% of the profits.

One problem is the sheer magnitude of these promises. Mr. Laperriere says that the $350 billion would amount to 6.5% of South Korea's GDP spread over the three years left in the second Trump term. Japan would have to spend $183 billion a year through 2028 under its MOU, or 4.4% of GDP for each the next three years. Japan's Bank for International Cooperation has only $35 billion in assets. Commerce Secretary Howard Lutnick said last month that Japan will have to "blow up their balance sheet" and borrow heavily to fund its MOU commitments. Nice of him to offer.

Wouldn't Japan and South Korea be better off spending more on defense as Mr. Trump has been urging? Japan spends 1.8% of GDP annually on defense, and South Korea 2.3%. They have pledged two to three times as much to Mr. Trump's funds. Where are they going to come up with the money? Japanese and South Korean officials answer to voters and legislators. It's hard to believe that Japan's new Prime Minister, running a minority government, will write these checks to a foreign government on these terms. All the more so given the opportunities for misallocated investment and corruption that so much money represents. The political pressure will be enormous on Messrs. Lutnick and Bessent to invest in ventures run by political friends of the President and GOP.

***

There is no American precedent we can recall for giving hundreds of billions of dollars to the President to invest however he sees fit—and all with money raised by using arbitrary tariffs to coerce allies to ante up, or else. Recall how Republicans derided the Biden Environmental Protection Agency's green-energy money as a "slush fund." At least that money was appropriated by Congress.

Japan and South Korea may be betting that the Supreme Court will strike down Mr. Trump's unilateral tariffs, in which case the pressure to pay hundreds of billions of dollars might ease. But Mr. Trump could still use other tariff authorities to extort them. If a Democratic President were doing this, Republicans would be crying foul and holding hearings, and rightly so. Sooner or later the Trump investment funds will get the same scrutiny, which they deserve."""

_TABLE_CSS = """
#predictions_table table {
    table-layout: fixed;
    min-width: 100%;
}
#predictions_table th,
#predictions_table td {
    width: 130px;
    max-width: 130px;
    word-break: break-word;
    overflow-wrap: break-word;
    white-space: normal !important;
    vertical-align: top;
    padding: 4px 8px;
    font-size: 0.82em;
}
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def render_highlighted_article(sentence_results: list[dict]) -> str:
    parts = []
    for r in sentence_results:
        sent = r["sentence"].replace("<", "&lt;").replace(">", "&gt;")
        if r["is_prediction"]:
            pct = round(r["ensemble_prob"] * 100)
            parts.append(
                f'<mark style="background:#fff3cd;border-radius:3px;padding:1px 3px">'
                f'<strong style="color:#000000;">{sent}</strong>'
                f'<sup style="color:#000000;font-size:0.75em;margin-left:4px">{pct}%</sup>'
                f'</mark>'
            )
        else:
            parts.append(sent)
    return "<p>" + " ".join(parts) + "</p>"


def build_excel(bert_rows: list[dict], enriched_rows: list[dict]) -> str:
    path = os.path.join(tempfile.gettempdir(), "predictions_output.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        if enriched_rows:
            pd.DataFrame(enriched_rows).to_excel(writer, sheet_name="Predictions", index=False)
        all_rows = [{
            "sentence":      r["sentence"],
            "ensemble_prob": round(r["ensemble_prob"], 4),
            "is_prediction": r["is_prediction"],
            "model_1_prob":  round(r["model_probs"][0], 4) if r["model_probs"] else "",
            "model_2_prob":  round(r["model_probs"][1], 4) if len(r["model_probs"]) > 1 else "",
            "model_3_prob":  round(r["model_probs"][2], 4) if len(r["model_probs"]) > 2 else "",
        } for r in bert_rows]
        pd.DataFrame(all_rows).to_excel(writer, sheet_name="All Sentences", index=False)
    return path


def build_confidence_plot(bert_rows: list[dict]) -> pd.DataFrame:
    buckets = ["20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    counts  = [0] * len(buckets)
    for r in bert_rows:
        if not r["is_prediction"]:
            continue
        p = r["ensemble_prob"] * 100
        idx = min(int((p - 20) // 10), len(buckets) - 1)
        if idx >= 0:
            counts[idx] += 1
    return pd.DataFrame({"Confidence Range": buckets, "Count": counts})


def build_grade_plot(enriched_rows: list[dict]) -> pd.DataFrame:
    grade_counts: dict[str, int] = {}
    for row in enriched_rows:
        g = row.get("Grade", "Pending")
        grade_counts[g] = grade_counts.get(g, 0) + 1
    labels = list(grade_counts.keys())
    values = list(grade_counts.values())
    return pd.DataFrame({"Grade": labels, "Count": values})


# ── Core analysis function ────────────────────────────────────────────────────

def analyze(article_text: str, year: int, threshold: float,
            llm_choice: str, progress=gr.Progress(track_tqdm=False)):

    if not article_text or not article_text.strip():
        raise gr.Error("Please paste an article before clicking Analyze.")

    # ── Stage 1: BERT ensemble ─────────────────────────────────────────────────
    progress(0, desc="Stage 1 — Running BERT ensemble...")
    results = run_ensemble(article_text, threshold)

    if not results:
        raise gr.Error("No sentences could be extracted from this text.")

    predictions = [r for r in results if r["is_prediction"]]
    n_sents     = len(results)
    n_preds     = len(predictions)
    pred_pct    = round(n_preds / n_sents * 100, 1) if n_sents else 0
    avg_conf    = round(np.mean([r["ensemble_prob"] for r in predictions]) * 100, 1) if predictions else 0.0
    high_conf   = sum(1 for r in predictions if r["ensemble_prob"] >= 0.70)

    article_html   = render_highlighted_article(results)
    conf_plot_data = build_confidence_plot(results)

    # Yield Stage 1 output immediately so UI updates before LLM starts
    yield (
        gr.update(visible=True),   # metrics_row
        n_sents, n_preds, pred_pct, avg_conf, high_conf,
        article_html,
        gr.DataFrame(value=None),  # results table (not ready yet)
        None,                      # excel file (not ready yet)
        gr.BarPlot(value=conf_plot_data, x="Confidence Range", y="Count",
                   title="BERT Confidence Distribution"),
        gr.BarPlot(value=None),    # grade plot (not ready yet)
    )

    if not predictions:
        yield (
            gr.update(visible=True),
            n_sents, 0, 0.0, 0.0, 0,
            article_html,
            gr.DataFrame(value=pd.DataFrame(columns=["No predictions found"])),
            None,
            gr.BarPlot(value=conf_plot_data, x="Confidence Range", y="Count",
                       title="BERT Confidence Distribution"),
            gr.BarPlot(value=pd.DataFrame({"Grade": ["None"], "Count": [0]}),
                       x="Grade", y="Count", title="Grading Breakdown"),
        )
        return

    # ── Stage 2: LLM enrichment ────────────────────────────────────────────────
    llm_model   = LLM_OPTIONS.get(llm_choice, "gpt-5")
    enriched    = []
    completed   = [0]

    def on_progress(done, total):
        completed[0] = done
        progress(done / total, desc=f"Stage 2 — Enriching predictions ({done}/{total})...")

    enriched = enrich_all(predictions, int(year), model=llm_model, progress_fn=on_progress)
    grade_plot_data = build_grade_plot(enriched)

    excel_path = build_excel(results, enriched)

    yield (
        gr.update(visible=True),
        n_sents, n_preds, pred_pct, avg_conf, high_conf,
        article_html,
        pd.DataFrame(enriched),
        excel_path,
        gr.BarPlot(value=conf_plot_data, x="Confidence Range", y="Count",
                   title="BERT Confidence Distribution"),
        gr.BarPlot(value=grade_plot_data, x="Grade", y="Count",
                   title="Grading Breakdown"),
    )


# ── Gradio UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(theme=gr.themes.Soft(), title="Op-Ed Prediction Extractor", css=_TABLE_CSS) as demo:

    gr.Markdown(
        "## Op-Ed Prediction Extractor & Grader\n"
        "*University of Florida — Journalism & AI Research*\n\n"
        "Paste an op-ed article. The BERT ensemble identifies sentences that are verifiable "
        "predictions, then the LLM estimates deadlines and grades them."
    )

    # Input
    with gr.Row():
        with gr.Column(scale=3):
            article_box = gr.Textbox(
                label="Paste article text",
                placeholder="Paste the full op-ed article here...",
                lines=12,
            )
            sample_btn = gr.Button("Use Sample Article", size="sm", variant="secondary")
        with gr.Column(scale=1):
            year_dd   = gr.Dropdown(
                choices=[2026, 2025, 2024, 2023, 2022, 2021, 2020],
                value=2025,
                label="Article year",
            )
            thresh_sl = gr.Slider(
                minimum=0.10, maximum=0.80, value=0.50, step=0.05,
                label="BERT confidence threshold",
                info="Lower the score to get more predictions (including less certain ones); raise it to get fewer, higher-confidence predictions. Default is 0.50 based on validation tuning.",
            )
            llm_dd    = gr.Dropdown(
                choices=list(LLM_OPTIONS.keys()),
                value=list(LLM_OPTIONS.keys())[0],
                label="Enrichment LLM",
            )
            analyze_btn = gr.Button("Analyze Article", variant="primary", size="lg")

    # Summary metrics (hidden until analysis runs)
    with gr.Row(visible=False) as metrics_row:
        m_sents = gr.Number(label="Sentences analyzed",        precision=0)
        m_preds = gr.Number(label="Predictions found",         precision=0)
        m_pct   = gr.Number(label="Prediction rate %",         precision=1)
        m_conf  = gr.Number(label="Avg BERT confidence %",     precision=1)
        m_high  = gr.Number(label="High-confidence ≥70%",      precision=0)

    # Results
    with gr.Tabs():
        with gr.Tab("Highlighted Article"):
            article_html = gr.HTML(
                value="<p style='color:#888'>Results will appear here after analysis.</p>"
            )

        with gr.Tab("Predictions Table"):
            results_df = gr.DataFrame(wrap=True, elem_id="predictions_table", max_height=500)
            dl_file    = gr.File(label="Download Excel", visible=True)

        with gr.Tab("Analytics"):
            with gr.Row():
                conf_plot  = gr.BarPlot(
                    x="Confidence Range", y="Count",
                    title="BERT Confidence Distribution",
                    x_title="Confidence bucket", y_title="# predictions",
                )
                grade_plot = gr.BarPlot(
                    x="Grade", y="Count",
                    title="Grading Breakdown",
                    x_title="Grade", y_title="# predictions",
                    color="Grade",
                )

        with gr.Tab("Model Performance"):
            gr.JSON(value=MODEL_STATS, label="BERT Ensemble — benchmark on held-out test set")

    # Wire up
    outputs = [
        metrics_row,
        m_sents, m_preds, m_pct, m_conf, m_high,
        article_html,
        results_df,
        dl_file,
        conf_plot,
        grade_plot,
    ]

    sample_btn.click(fn=lambda: _SAMPLE_ARTICLE, outputs=article_box)

    analyze_btn.click(
        fn=analyze,
        inputs=[article_box, year_dd, thresh_sl, llm_dd],
        outputs=outputs,
    )


if __name__ == "__main__":
    demo.queue().launch(share=False)
