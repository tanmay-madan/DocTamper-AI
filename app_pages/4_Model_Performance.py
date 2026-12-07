import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import settings
from config.model_config import CASIA, available_versions, get_doctamper_config
from services.metrics import (casia_format_breakdown, casia_metrics, casia_roc_data, doctamper_history,
                              doctamper_metrics, doctamper_threshold_sweep, doctamper_verdict, v2_figures)
from services.visualization import (binary_confusion_fig, confusion_matrix_fig, line_chart, metric_bars, roc_figure,
                                    styled)
from ui.components import banner, footer, metric_row, page_header, section
from ui.state import init_state

init_state()

page_header("📊", "Model Performance",
            "Verified metrics from the recovery files. Nothing on this page is estimated or simulated.")

cm = casia_metrics()
cfg = get_doctamper_config()
dm = doctamper_metrics()
hist = doctamper_history()
tab2, tab1 = st.tabs([f"Primary · DocTamper U-Net ({cfg.version.upper()} active)", "Supplementary · CASIA Dual-Stream CNN"])

# ======================= CASIA =======================
with tab1:
    st.caption(f"Source: `{cm['source']}` · best epoch {cm.get('best_epoch')} · best validation F1 "
               f"{cm.get('best_validation_f1', 0):.4f} (validation set, used for checkpoint selection).")
    section("Held-out TEST set (n = 2,004)")
    metric_row([
        ("Accuracy", f"{cm['test_accuracy'] * 100:.2f}%", "test", "blue"),
        ("Precision", f"{cm['test_precision'] * 100:.2f}%", "Tampered = positive", "cyan"),
        ("Recall", f"{cm['test_recall'] * 100:.2f}%", "Tampered = positive", "violet"),
        ("F1 score", f"{cm['test_f1'] * 100:.2f}%", "test", "green"),
        ("ROC-AUC", f"{cm['test_roc_auc'] * 100:.2f}%", "test", "amber"),
    ])
    a, b = st.columns(2)
    with a:
        st.plotly_chart(confusion_matrix_fig(cm["confusion_matrix"], list(CASIA.class_names)), width="stretch")
    with b:
        st.plotly_chart(metric_bars({"Accuracy": cm["test_accuracy"], "Precision": cm["test_precision"],
                                     "Recall": cm["test_recall"], "F1": cm["test_f1"], "ROC-AUC": cm["test_roc_auc"]},
                                    "Test-set metrics"), width="stretch")

    section("Class-wise performance (derived from the verified confusion matrix)")
    d = cm["derived"]
    df = pd.DataFrame([{"class": c, "precision": d[c]["precision"], "recall": d[c]["recall"], "f1": d[c]["f1"],
                        "support": d[c]["support"]} for c in ("Authentic", "Tampered")])
    x, y = st.columns([1, 1])
    with x:
        st.dataframe(df.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}"}),
                     hide_index=True, width="stretch")
        st.caption(f"Specificity {d['specificity']:.4f} · false-positive rate {d['false_positive_rate']:.4f} "
                   f"(181 authentic images flagged) · false-negative rate {d['false_negative_rate']:.4f}.")
    with y:
        fig = go.Figure()
        for metric_name, color in [("precision", settings.COLORS["blue"]), ("recall", settings.COLORS["cyan"]),
                                   ("f1", settings.COLORS["violet"])]:
            fig.add_trace(go.Bar(name=metric_name, x=df["class"], y=df[metric_name] * 100, marker_color=color,
                                 text=[f"{v * 100:.1f}" for v in df[metric_name]], textposition="outside"))
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, 110], title="%")
        st.plotly_chart(styled(fig, "Per-class metrics", 320), width="stretch")

    section("ROC curve")
    roc = casia_roc_data()
    if roc:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"Dual-Stream CNN (AUC {roc['auc']:.4f})",
                                 line=dict(color=settings.COLORS["cyan"], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="#64748B")))
        fig.update_xaxes(title="False positive rate"); fig.update_yaxes(title="True positive rate")
        st.plotly_chart(styled(fig, f"ROC · CASIA test set (n={roc.get('n')})", 420), width="stretch")
    else:
        banner("ROC curve not shown: per-image test scores were not saved in the recovery ZIP. Run "
               "`python evaluation/evaluate_casia.py` on Kaggle (with the CASIA dataset attached) to create "
               "`evaluation/results/casia_test_roc.json`; the curve then appears here automatically.", "info", "ℹ️")

    section("Dataset caveat · compression format vs label")
    fc = json.loads((settings.METRICS_DIR / "casia_split_format_counts.json").read_text())
    rows = [{"split": s, "format": f, "Authentic": v.get("Authentic", 0), "Tampered": v.get("Tampered", 0)}
            for s, d_ in fc["counts"].items() for f, v in d_.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("From the saved split CSVs. Every TIFF (lossless) image is Tampered and no Authentic image is TIFF, so the "
               "classifier may partly rely on compression traces. CASIA images are natural photographs, not documents.")
    fb = casia_format_breakdown()
    if fb:
        st.dataframe(pd.DataFrame(fb["rows"]), hide_index=True, width="stretch")
        st.caption("Per-format test accuracy (from evaluation/evaluate_casia.py).")

# ======================= DocTamper =======================
with tab2:
    versions = available_versions()
    ver = st.radio("Version", versions, index=versions.index(cfg.version), horizontal=True,
                   format_func=lambda v: v.upper() + (" (active)" if v == cfg.version else "")) if len(versions) > 1 else cfg.version
    vcfg = get_doctamper_config(ver)
    dm = doctamper_metrics(ver)
    hist = doctamper_history(ver)
    test = dm.get("held_out_test_metrics", {})
    if dm.get("smoke_test"):
        banner("These V2 files come from a smoke-test run (tiny fake data). Install the real Kaggle V2 output.", "err", "⛔")
    st.caption(f"Source: `{dm['source']}` · {vcfg.name} · threshold {vcfg.threshold:.2f} ({vcfg.threshold_source})")
    for n in vcfg.notes:
        st.caption("• " + n)

    # ---- document verdict (V2) ----
    verdict = doctamper_verdict(ver)
    if verdict and verdict.get("test", {}).get("accuracy") is not None:
        vt, vv = verdict["test"], verdict.get("validation", {})
        section(f"Document verdict · held-out TEST patches (n = {vt['n']:,}: {vt['n_tampered']:,} tampered / {vt['n_clean']:,} clean)")
        metric_row([
            ("Accuracy", f"{vt['accuracy'] * 100:.2f}%", f"balanced {vt['balanced_accuracy'] * 100:.2f}%", "green"),
            ("Precision", f"{vt['precision'] * 100:.2f}%", "Suspicious = positive", "cyan"),
            ("Recall", f"{vt['recall'] * 100:.2f}%", "Suspicious = positive", "violet"),
            ("F1", f"{vt['f1'] * 100:.2f}%", "test", "blue"),
            ("ROC-AUC", f"{vt['auc'] * 100:.2f}%", f"val AUC {vv.get('auc', 0) * 100:.2f}%", "amber"),
        ])
        a, b = st.columns(2)
        with a:
            curves = {}
            for name, k, d in (("validation", "roc_validation", vv), ("test", "roc_test", vt)):
                if verdict.get(k, {}).get("fpr"):
                    curves[name] = (verdict[k]["fpr"], verdict[k]["tpr"], d.get("auc", 0))
            if curves:
                st.plotly_chart(roc_figure(curves, "Patch verdict ROC"), width="stretch")
        with b:
            st.plotly_chart(binary_confusion_fig(vt["confusion_matrix"], ["Clean", "Tampered"],
                                                 f"Test confusion matrix @ threshold {vt['threshold']:.3f}"), width="stretch")
        st.caption(verdict.get("label_definition", "") + " Threshold chosen on validation (Youden J); test used once.")
    elif ver == "v1":
        banner("V1 has no verdict head, so there are no document-verdict metrics. They appear here after V2 is installed.",
               "info", "ℹ️")

    # ---- pixel metrics ----
    if test:
        section(f"Pixel localization · held-out TEST set (n = {test.get('test_samples', 0):,}, threshold {test.get('threshold')})")
        metric_row([
            ("Dice", f"{test['test_dice'] * 100:.2f}%", "mean per image", "violet"),
            ("IoU", f"{test['test_iou'] * 100:.2f}%", "mean per image", "blue"),
            ("Pixel precision", f"{test['pixel_precision'] * 100:.2f}%", "pooled over all pixels", "cyan"),
            ("Pixel recall", f"{test['pixel_recall'] * 100:.2f}%", "pooled over all pixels", "green"),
            ("Threshold", f"{test['threshold']:.2f}", "chosen on validation", "amber"),
        ])
        a, b = st.columns(2)
        with a:
            st.plotly_chart(metric_bars({"Dice": test["test_dice"], "IoU": test["test_iou"]}, "Overlap metrics (test)",
                                        [settings.COLORS["violet"], settings.COLORS["blue"]]), width="stretch")
        with b:
            st.plotly_chart(metric_bars({"Pixel precision": test["pixel_precision"], "Pixel recall": test["pixel_recall"]},
                                        "Pixel precision vs recall (test)",
                                        [settings.COLORS["cyan"], settings.COLORS["green"]]), width="stretch")
        tp, fp, fn, tn = test["TP"], test["FP"], test["FN"], test["TN"]
        st.dataframe(pd.DataFrame({"": ["Predicted tampered", "Predicted clean"],
                                   "Truly tampered": [f"{tp:,}", f"{fn:,}"], "Truly clean": [f"{fp:,}", f"{tn:,}"]}),
                     hide_index=True, width="stretch")
        st.caption(f"Pixel confusion over all {tp + fp + fn + tn:,} test pixels: "
                   f"{fp / max(tp, 1):.1f} false-positive pixels per true-positive pixel.")

    # ---- V1 vs V2 ----
    v1t = doctamper_metrics("v1").get("held_out_test_metrics", {})
    v2m = doctamper_metrics("v2") if "v2" in versions else {}
    v2t = v2m.get("held_out_test_metrics", {})
    if v2t:
        section("V1 vs V2")
        rows = [{"metric": k, "V1 (test)": v1t.get(f, 0), "V2 (test)": v2t.get(f, 0)}
                for k, f in (("Dice", "test_dice"), ("IoU", "test_iou"), ("Pixel precision", "pixel_precision"),
                             ("Pixel recall", "pixel_recall"))]
        cmp_df = pd.DataFrame(rows)
        fig = go.Figure()
        fig.add_trace(go.Bar(name=f"V1 · t={v1t.get('threshold')} · n={v1t.get('test_samples', 0):,}", x=cmp_df.metric,
                             y=cmp_df["V1 (test)"] * 100, marker_color="#64748B",
                             text=[f"{v * 100:.1f}" for v in cmp_df["V1 (test)"]], textposition="outside"))
        fig.add_trace(go.Bar(name=f"V2 · t={v2t.get('threshold')} · n={v2t.get('test_samples', 0):,}", x=cmp_df.metric,
                             y=cmp_df["V2 (test)"] * 100, marker_color=settings.COLORS["cyan"],
                             text=[f"{v * 100:.1f}" for v in cmp_df["V2 (test)"]], textposition="outside"))
        fig.update_layout(barmode="group"); fig.update_yaxes(range=[0, 110], title="%")
        st.plotly_chart(styled(fig, "Held-out test: V1 vs V2", 380), width="stretch")
        c = v2m.get("validation_comparison_v1_v2")
        if c:
            st.caption(f"Same {c['n']:,}-image validation set: Dice V1 {c['v1_dice_at_0_8']:.3f} → V2 {c['v2_dice']:.3f}; "
                       f"pixel precision {c['v1_precision_at_0_8']:.3f} → {c['v2_precision']:.3f}; "
                       f"verdict AUC from the V1 heatmap {c['v1_heatmap_verdict_auc'] or 0:.3f} → V2 head {c['v2_verdict_auc'] or 0:.3f}.")
        if v1t.get("test_samples") != v2t.get("test_samples"):
            st.caption("Note: V1 and V2 test sizes differ (TEST_LIMIT was set), so the comparison is indicative.")
        cross = v2m.get("cross_domain") or {}
        if cross:
            st.markdown("**Cross-domain test sets (never seen in training)**")
            st.dataframe(pd.DataFrame([{"set": k, "images": v["n"], "Dice": v["dice"], "IoU": v["iou"],
                                        "pixel precision": v["pixel_precision"], "pixel recall": v["pixel_recall"],
                                        "verdict accuracy": v.get("verdict", {}).get("accuracy"),
                                        "verdict AUC": v.get("verdict", {}).get("auc")} for k, v in cross.items()]),
                         hide_index=True, width="stretch")

    # ---- history ----
    section("Training history")
    if hist is not None and "epoch" in hist.columns:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(line_chart(hist["epoch"], {"Training loss": hist["train_loss"].tolist(),
                                                       "Validation loss": hist["val_loss"].tolist()},
                                       "Training vs validation loss (0.5·weighted BCE + 0.5·Dice loss)", "Epoch", "Loss"),
                            width="stretch")
        with c2:
            st.plotly_chart(line_chart(hist["epoch"], {"Validation Dice @0.5": hist["val_dice_at_0_5"].tolist(),
                                                       "Validation IoU @0.5": hist["val_iou_at_0_5"].tolist()},
                                       "Validation Dice / IoU per epoch (n=500)", "Epoch", "Score"), width="stretch")
        st.caption(f"Best validation Dice @0.5 = {dm.get('best_validation_dice_at_0_5', 0):.4f}. Validation used threshold "
                   "0.5; the test set used the validation-selected threshold 0.8, so the two are not directly comparable.")
    elif hist is not None and "minutes" in hist.columns:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(line_chart(hist["minutes"], {"Total": hist["train_loss"].tolist(),
                                                         "Segmentation": hist["train_seg_loss"].tolist(),
                                                         "Verdict head": hist["train_cls_loss"].tolist()},
                                       "Training loss (time-budgeted run)", "Minutes", "Loss"), width="stretch")
        with c2:
            st.plotly_chart(line_chart(hist["minutes"], {"Val Dice (best thr)": hist["val_dice_at_best"].tolist(),
                                                         "Val IoU (best thr)": hist["val_iou_at_best"].tolist(),
                                                         "Val verdict AUC": hist["val_verdict_auc"].tolist()},
                                       "Validation during training (quick subset)", "Minutes", "Score"), width="stretch")
    else:
        st.info("No training history file for this version.")
    if hist is not None:
        with st.expander("Raw training history"):
            st.dataframe(hist, hide_index=True, width="stretch")

    section("Threshold vs Dice / IoU (validation)")
    sweep = doctamper_threshold_sweep(ver)
    if sweep:
        series = {"Dice": sweep["dice"], "IoU": sweep["iou"]}
        for k in ("pixel_precision", "pixel_recall"):
            if k in sweep:
                series[k.replace("_", " ").title()] = sweep[k]
        fig = line_chart(sweep["threshold"], series, f"Validation threshold sweep (n={sweep.get('n')})", "Threshold", "Score")
        fig.add_vline(x=vcfg.threshold, line_dash="dash", line_color=settings.COLORS["amber"],
                      annotation_text=f"selected {vcfg.threshold:.2f}")
        st.plotly_chart(fig, width="stretch")
    else:
        banner("The V1 threshold sweep was printed in the training notebook but not saved. V2 saves it automatically; "
               "for V1 run `python evaluation/evaluate_doctamper.py --sweep` on Kaggle.", "info", "ℹ️")

    figs = v2_figures() if ver == "v2" else []
    if figs:
        section("Figures exported by the V2 training notebook")
        for f in figs:
            st.image(str(f), caption=f.stem.replace("_", " "), width="stretch")
footer()
