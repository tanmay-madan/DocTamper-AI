"""Mask / heatmap / overlay rendering and Plotly figures. All outputs are pixel-aligned."""
from __future__ import annotations

import io

import cv2
import numpy as np
import plotly.graph_objects as go
from PIL import Image

from config.settings import COLORS

COLORMAPS = {
    "TURBO": cv2.COLORMAP_TURBO,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "JET": cv2.COLORMAP_JET,
    "VIRIDIS": cv2.COLORMAP_VIRIDIS,
}


def resize_prob(prob: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Continuous map -> bilinear (or area when shrinking). size = (width, height)."""
    if (prob.shape[1], prob.shape[0]) == size:
        return prob.astype(np.float32)
    interp = cv2.INTER_AREA if size[0] < prob.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(prob.astype(np.float32), size, interpolation=interp)


def resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Binary mask -> NEAREST so it stays binary and aligned."""
    if (mask.shape[1], mask.shape[0]) == size:
        return mask.astype(np.uint8)
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)


def mask_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(((mask > 0) * 255).astype(np.uint8), mode="L")


def heatmap_rgb(prob: np.ndarray, colormap: str = "TURBO") -> np.ndarray:
    """Probability [0,1] -> RGB using a FIXED 0..1 scale (no per-image stretching)."""
    u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, COLORMAPS.get(colormap, cv2.COLORMAP_TURBO))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def heatmap_image(prob: np.ndarray, colormap: str = "TURBO") -> Image.Image:
    return Image.fromarray(heatmap_rgb(prob, colormap))


def overlay_image(image: Image.Image, prob: np.ndarray, alpha: float = 0.45, colormap: str = "TURBO",
                  mask: np.ndarray | None = None, weight_by_probability: bool = False,
                  outline: bool = True) -> Image.Image:
    """Blend heatmap over the document; optionally outline mask regions in white."""
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    h, w = base.shape[:2]
    prob = resize_prob(prob, (w, h))
    heat = heatmap_rgb(prob, colormap).astype(np.float32)
    a = alpha * (prob[..., None] if weight_by_probability else np.ones((h, w, 1), np.float32))
    out = base * (1 - a) + heat * a
    out = np.clip(out, 0, 255).astype(np.uint8)
    if outline and mask is not None:
        m = resize_mask(mask, (w, h))
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = max(1, round(max(h, w) / 600))
        cv2.drawContours(out, contours, -1, (255, 255, 255), thickness)
    return Image.fromarray(out)


def mask_overlay_image(image: Image.Image, mask: np.ndarray, alpha: float = 0.5,
                       color=(239, 68, 68)) -> Image.Image:
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    h, w = base.shape[:2]
    m = resize_mask(mask, (w, h)).astype(bool)
    out = base.copy()
    out[m] = base[m] * (1 - alpha) + np.array(color, np.float32) * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def side_by_side_mask_diff(raw: np.ndarray, post: np.ndarray) -> Image.Image:
    """Grey = kept, red = removed by post-processing, green = added by post-processing."""
    h, w = raw.shape
    out = np.zeros((h, w, 3), np.uint8)
    r, p = raw > 0, post > 0
    out[r & p] = (230, 230, 230)
    out[r & ~p] = (239, 68, 68)
    out[~r & p] = (52, 211, 153)
    return Image.fromarray(out)


def colorbar_image(width: int = 400, height: int = 18, colormap: str = "TURBO") -> Image.Image:
    grad = np.tile(np.linspace(0, 1, width, dtype=np.float32), (height, 1))
    return heatmap_image(grad, colormap)


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def thumbnail(img: Image.Image, side: int = 320) -> Image.Image:
    t = img.copy()
    t.thumbnail((side, side))
    return t


# ---------------- Plotly ----------------
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,26,46,0.6)",
    font=dict(color=COLORS["text"], family="Inter, Segoe UI, sans-serif", size=13),
    margin=dict(l=40, r=20, t=50, b=40),
    xaxis=dict(gridcolor="#22304F", zerolinecolor="#22304F"),
    yaxis=dict(gridcolor="#22304F", zerolinecolor="#22304F"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#16213A"),
)


def styled(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    fig.update_layout(**PLOT_LAYOUT, height=height)
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=15)))
    return fig


def probability_histogram(prob: np.ndarray, threshold: float, bins: int = 50, max_samples: int = 400_000) -> go.Figure:
    flat = prob.ravel()
    if flat.size > max_samples:
        flat = flat[np.random.default_rng(0).choice(flat.size, max_samples, replace=False)]
    counts, edges = np.histogram(flat, bins=bins, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    colors = [COLORS["red"] if c >= threshold else COLORS["blue"] for c in centers]
    fig = go.Figure(go.Bar(x=centers, y=counts, marker_color=colors, width=1 / bins * 0.95,
                           hovertemplate="p=%{x:.2f}<br>pixels=%{y:,}<extra></extra>"))
    fig.add_vline(x=threshold, line_dash="dash", line_color=COLORS["amber"],
                  annotation_text=f"threshold {threshold:.2f}", annotation_font_color=COLORS["amber"])
    fig.update_yaxes(type="log", title="Pixel count (log)")
    fig.update_xaxes(title="Predicted pixel probability", range=[0, 1])
    note = " (random sample of pixels)" if prob.size > max_samples else ""
    return styled(fig, f"Pixel probability distribution{note}")


def class_score_bar(scores: dict[str, float]) -> go.Figure:
    names = list(scores)
    vals = [scores[n] * 100 for n in names]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=[COLORS["green"] if n == "Authentic" else COLORS["red"] for n in names],
        text=[f"{v:.2f}%" for v in vals], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 112], title="Softmax score (%) - not a calibrated probability")
    return styled(fig, "CASIA class scores", height=230)


def confusion_matrix_fig(cm: list[list[int]], labels: list[str]) -> go.Figure:
    z = np.array(cm)
    pct = z / z.sum(axis=1, keepdims=True) * 100
    text = [[f"{z[i, j]:,}<br>({pct[i, j]:.1f}% of row)" for j in range(z.shape[1])] for i in range(z.shape[0])]
    fig = go.Figure(go.Heatmap(z=z, x=[f"Pred {l}" for l in labels], y=[f"True {l}" for l in labels],
                               text=text, texttemplate="%{text}", colorscale=[[0, "#111A2E"], [1, COLORS["blue"]]],
                               showscale=False, hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return styled(fig, "Confusion matrix (CASIA test set, n=2,004)", height=380)


def metric_bars(metrics: dict[str, float], title: str, color: str | None = None) -> go.Figure:
    names = list(metrics)
    vals = [metrics[n] * 100 for n in names]
    palette = [COLORS["blue"], COLORS["cyan"], COLORS["violet"], COLORS["green"], COLORS["amber"]]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=color or palette[: len(names)],
                           text=[f"{v:.2f}%" for v in vals], textposition="outside",
                           hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(range=[0, 110], title="%")
    return styled(fig, title)


def line_chart(x, series: dict[str, list], title: str, xtitle: str, ytitle: str, height: int = 360) -> go.Figure:
    palette = [COLORS["blue"], COLORS["cyan"], COLORS["amber"], COLORS["violet"], COLORS["green"]]
    fig = go.Figure()
    for i, (name, ys) in enumerate(series.items()):
        fig.add_trace(go.Scatter(x=x, y=ys, mode="lines+markers", name=name,
                                 line=dict(color=palette[i % len(palette)], width=2.5)))
    fig.update_xaxes(title=xtitle)
    fig.update_yaxes(title=ytitle)
    return styled(fig, title, height)


def verdict_tiles_image(image: Image.Image, tile_probs: np.ndarray, tile_size: int, analysed_size: tuple[int, int],
                        threshold: float) -> Image.Image:
    """Draw the V2 patch grid on the document: flagged tiles red (opacity ~ probability), others faint."""
    base = np.asarray(image.convert("RGB")).copy()
    h, w = base.shape[:2]
    sx, sy = w / analysed_size[0], h / analysed_size[1]
    overlay = base.astype(np.float32)
    thick = max(1, round(max(h, w) / 500))
    for r in range(tile_probs.shape[0]):
        for c in range(tile_probs.shape[1]):
            p = float(tile_probs[r, c])
            x0, y0 = int(c * tile_size * sx), int(r * tile_size * sy)
            x1, y1 = min(w - 1, int((c + 1) * tile_size * sx) - 1), min(h - 1, int((r + 1) * tile_size * sy) - 1)
            if x0 >= w or y0 >= h:
                continue
            if p >= threshold:
                a = 0.25 + 0.35 * p
                overlay[y0:y1, x0:x1] = overlay[y0:y1, x0:x1] * (1 - a) + np.array([239, 68, 68]) * a
    out = np.clip(overlay, 0, 255).astype(np.uint8)
    for r in range(tile_probs.shape[0]):
        for c in range(tile_probs.shape[1]):
            p = float(tile_probs[r, c])
            x0, y0 = int(c * tile_size * sx), int(r * tile_size * sy)
            x1, y1 = min(w - 1, int((c + 1) * tile_size * sx) - 1), min(h - 1, int((r + 1) * tile_size * sy) - 1)
            if x0 >= w or y0 >= h:
                continue
            color = (239, 68, 68) if p >= threshold else (148, 163, 184)
            cv2.rectangle(out, (x0, y0), (x1, y1), color, thick if p >= threshold else 1)
    return Image.fromarray(out)


def tile_probability_figure(tile_probs: np.ndarray, threshold: float) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=tile_probs, zmin=0, zmax=1, colorscale="Turbo",
                               text=np.round(tile_probs, 2), texttemplate="%{text}",
                               hovertemplate="row %{y}, col %{x}<br>p=%{z:.3f}<extra></extra>",
                               colorbar=dict(title="p")))
    fig.update_yaxes(autorange="reversed", title="tile row")
    fig.update_xaxes(title="tile column")
    return styled(fig, f"Patch verdict probabilities (threshold {threshold:.3f})", 360)


def roc_figure(curves: dict[str, tuple[list, list, float]], title: str) -> go.Figure:
    palette = [COLORS["cyan"], COLORS["amber"], COLORS["violet"]]
    fig = go.Figure()
    for i, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {auc:.3f})",
                                 line=dict(color=palette[i % 3], width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="#64748B")))
    fig.update_xaxes(title="False positive rate", range=[0, 1]); fig.update_yaxes(title="True positive rate", range=[0, 1])
    return styled(fig, title, 400)


def binary_confusion_fig(cm: list[list[int]], labels: list[str], title: str) -> go.Figure:
    fig = confusion_matrix_fig(cm, labels)
    fig.update_layout(title=dict(text=title))
    return fig
