import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services.localization import probability_statistics
from services.postprocessing import PostProcessConfig, component_count, connected_components
from services.report_generator import full_resolution_png
from services.visualization import (COLORMAPS, heatmap_image, mask_image, mask_overlay_image, overlay_image,
                                    probability_histogram, resize_mask, resize_prob, side_by_side_mask_diff, styled)
from ui.components import banner, caption, footer, metric_row, no_result_notice, page_header, section
from ui.results import download_panel
from ui.state import current_record
from ui.state import init_state

init_state()

page_header("🎯", "Localization Studio",
            "Inspect the U-Net probability map. Changing the threshold re-thresholds the stored map; the model is not re-run.")

records = st.session_state.records
if not records:
    no_result_notice()
    footer()
    st.stop()

ids = list(records)[::-1]
cur = st.session_state.current_id if st.session_state.current_id in records else ids[0]
rid = st.selectbox("Analysis", ids, index=ids.index(cur),
                   format_func=lambda i: f"{i} · {records[i].input_info['filename']} · {records[i].timestamp:%H:%M:%S}")
st.session_state.current_id = rid
rec = current_record()
if rec.validation.status != "in_domain":
    banner("This input may be outside the validated document domain. Model predictions should not be interpreted "
           "as reliable forensic conclusions.", "warn")

# ---------------- controls ----------------
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    threshold = c1.slider("Visualization threshold", 0.05, 0.99, float(rec.threshold), 0.01,
                          help=f"Model default {rec.threshold:.2f} (selected on validation data). Changing it does not "
                               "change the model and is not a validated operating point.")
    alpha = c2.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05)
    cmap = c3.selectbox("Colour map", list(COLORMAPS), index=0)
    overlay_kind = c4.radio("Overlay type", ["Heatmap", "Mask"], horizontal=True)
    weight = c4.checkbox("Weight opacity by probability", value=False, disabled=overlay_kind != "Heatmap")
    p1, p2, p3, p4 = st.columns(4)
    pp_on = p1.toggle("Optional post-processing", value=False,
                      help="Applied to a copy of the raw mask. The raw prediction is always kept and shown.")
    open_k = p2.slider("Opening kernel (px)", 0, 15, 3, 1, disabled=not pp_on)
    close_k = p3.slider("Closing kernel (px)", 0, 25, 5, 1, disabled=not pp_on)
    min_area = p4.number_input("Min component area (% of image)", 0.0, 5.0, 0.01, 0.005, format="%.3f",
                               disabled=not pp_on)
pp = PostProcessConfig(pp_on, open_k, close_k, min_area)

if abs(threshold - rec.threshold) > 1e-9:
    banner(f"Threshold {threshold:.2f} differs from the validated default {rec.threshold:.2f}. Statistics below use "
           f"{threshold:.2f}; reported test metrics were measured at {rec.threshold:.2f}.", "info", "ℹ️")

prob = rec.prob
raw = rec.raw_mask(threshold)
post = rec.processed_mask(threshold, pp) if pp_on else raw
size = rec.display_image.size
prob_d = resize_prob(prob, size)
raw_d = resize_mask(raw, size)
post_d = resize_mask(post, size)

# ---------------- statistics ----------------
s_raw = probability_statistics(prob, threshold)
metric_row([
    ("Altered area (raw)", f"{s_raw['altered_area_percent']:.2f}%", f"{s_raw['altered_pixels']:,} px", "red"),
    ("Altered area (post)", f"{100 * post.sum() / post.size:.2f}%" if pp_on else "–",
     f"{int(post.sum()):,} px" if pp_on else "post-processing off", "amber"),
    ("Regions raw / post", f"{component_count(raw)} / {component_count(post) if pp_on else '–'}", "connected components", "violet"),
    ("Probability min / max", f"{s_raw['min_probability']:.3f} / {s_raw['max_probability']:.3f}", f"mean {s_raw['mean_probability']:.3f}", "cyan"),
    ("Total pixels", f"{s_raw['total_pixels']:,}", f"{rec.work_image.width}×{rec.work_image.height}", "blue"),
])

# ---------------- four aligned views ----------------
section("Aligned views")
ov = (overlay_image(rec.display_image, prob_d, alpha, cmap, mask=raw_d, weight_by_probability=weight)
      if overlay_kind == "Heatmap" else mask_overlay_image(rec.display_image, post_d if pp_on else raw_d, alpha))
cols = st.columns(4)
for col, img, label in zip(cols, [rec.display_image, mask_image(raw_d), heatmap_image(prob_d, cmap), ov],
                           ["Original document", f"Raw binary mask @ {threshold:.2f}", f"Probability heatmap ({cmap})",
                            f"{overlay_kind} overlay" + (" (post-processed mask)" if pp_on and overlay_kind == "Mask" else "")]):
    with col:
        st.image(img, width="stretch")
        caption(label)

if pp_on:
    section("Raw vs post-processed mask")
    a, b, c = st.columns(3)
    with a:
        st.image(mask_image(raw_d), width="stretch"); caption("Raw model mask")
    with b:
        st.image(mask_image(post_d), width="stretch"); caption("Post-processed mask")
    with c:
        st.image(side_by_side_mask_diff(raw_d, post_d), width="stretch")
        caption("Difference: grey kept · red removed · green added")

# ---------------- inspection ----------------
section("Probability map inspector & distribution")
left, right = st.columns([1.15, 1])
with left:
    small = resize_prob(prob, (min(700, prob.shape[1]), max(1, round(prob.shape[0] * min(700, prob.shape[1]) / prob.shape[1]))))
    fx = prob.shape[1] / small.shape[1]
    fig = go.Figure(go.Heatmap(z=small, zmin=0, zmax=1, colorscale="Turbo",
                               x=np.arange(small.shape[1]) * fx, y=np.arange(small.shape[0]) * fx,
                               hovertemplate="x=%{x:.0f}, y=%{y:.0f}<br>p=%{z:.3f}<extra></extra>",
                               colorbar=dict(title="p")))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", showgrid=False)
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(styled(fig, "Hover to read pixel probabilities (zoom with box-select)", 520), width="stretch")
with right:
    st.plotly_chart(probability_histogram(prob, threshold), width="stretch")
    q = np.quantile(prob, [0.5, 0.9, 0.99, 0.999])
    st.dataframe(pd.DataFrame({
        "statistic": ["median", "90th pct", "99th pct", "99.9th pct", "pixels ≥ 0.5", f"pixels ≥ {threshold:.2f}"],
        "value": [f"{q[0]:.4f}", f"{q[1]:.4f}", f"{q[2]:.4f}", f"{q[3]:.4f}",
                  f"{100 * (prob >= 0.5).mean():.3f}%", f"{s_raw['altered_area_percent']:.3f}%"],
    }), hide_index=True, width="stretch")

section("Largest flagged regions")
regions = connected_components(post if pp_on else raw, prob, top=15)
if regions:
    st.dataframe(pd.DataFrame(regions)[["rank", "x", "y", "width", "height", "area_pixels", "area_percent",
                                        "mean_probability", "max_probability"]], hide_index=True, width="stretch")
    st.caption(f"Coordinates refer to the analysis image ({rec.work_image.width}×{rec.work_image.height}); "
               f"source: {'post-processed' if pp_on else 'raw'} mask.")
else:
    st.info("No pixel reaches the current threshold.")

download_panel(rec, threshold, alpha, cmap, pp if pp_on else None, key=f"studio_{rid}")
if pp_on:
    st.download_button("Post-processed mask PNG", full_resolution_png(rec, "mask_postprocessed", threshold, pp=pp),
                       f"{rec.report_id}_mask_postprocessed.png", "image/png", on_click="ignore", icon="⬜")
footer()
