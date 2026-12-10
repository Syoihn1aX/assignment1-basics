"""Depth sweep figures: loss curves, params vs loss, wall time vs loss."""

import math
import re
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

from make_figures import (
    COLORS,
    H,
    MARGIN,
    OUT,
    ROOT,
    W,
    downsample,
    font,
    nice_ticks,
    parse_log,
    plot,
)

# (标签, 日志, 层数, d_model, d_ff, 颜色)
RUNS = [
    ("2 层", "experiments/21_depth_2l/train.log", 2, 512, 1344, COLORS[0]),
    ("4 层（基线）", "experiments/01_ts_40k_16heads/train_ts_40k.log", 4, 512, 1344, COLORS[1]),
    ("6 层", "experiments/22_depth_6l/train.log", 6, 512, 1344, COLORS[3]),
    ("8 层", "experiments/23_depth_8l/train.log", 8, 512, 1344, COLORS[4]),
    ("8 层 × 384（同参数）", "experiments/24_depth8_d384/train.log", 8, 384, 1024, COLORS[5]),
]

VOCAB = 10_000


def param_count(layers, d_model, d_ff, vocab=VOCAB):
    """Embedding + lm head (untied) + per-layer params + final norm."""
    return 2 * vocab * d_model + layers * (4 * d_model**2 + 3 * d_model * d_ff + 2 * d_model) + d_model


def log_span_hours(path: Path):
    if not path.exists():
        return None
    first = last = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
        if m:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            if first is None:
                first = ts
            last = ts
    if first is None or last is None:
        return None
    return (last - first).total_seconds() / 3600.0


def scatter(points, title, xlabel, ylabel, out_path):
    """points: [(x, y, label, color)]"""
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmin == xmax:
        xmax = xmin + 1
    if ymin == ymax:
        ymax = ymin + 1

    padx = (xmax - xmin) * 0.18
    pady = (ymax - ymin) * 0.22
    xmin, xmax = xmin - padx, xmax + padx
    ymin, ymax = ymin - pady, ymax + pady

    def xmap(v):
        return MARGIN["left"] + (v - xmin) / (xmax - xmin) * (W - MARGIN["left"] - MARGIN["right"])

    def ymap(v):
        return MARGIN["top"] + (ymax - v) / (ymax - ymin) * (H - MARGIN["top"] - MARGIN["bottom"])

    for t in nice_ticks(ymin, ymax, 6):
        if t < ymin or t > ymax:
            continue
        y = ymap(t)
        d.line([(MARGIN["left"], y), (W - MARGIN["right"], y)], fill=(225, 225, 225), width=1)
        d.text((MARGIN["left"] - 12, y), f"{t:.2f}", font=font(22), fill=(60, 60, 60), anchor="rm")

    for t in nice_ticks(xmin, xmax, 6):
        if t < xmin or t > xmax:
            continue
        x = xmap(t)
        d.line([(x, MARGIN["top"]), (x, H - MARGIN["bottom"])], fill=(240, 240, 240), width=1)
        d.text((x, H - MARGIN["bottom"] + 14), f"{t:.1f}", font=font(22), fill=(60, 60, 60), anchor="mt")

    d.line([(MARGIN["left"], MARGIN["top"]), (MARGIN["left"], H - MARGIN["bottom"])],
           fill=(30, 30, 30), width=2)
    d.line([(MARGIN["left"], H - MARGIN["bottom"]), (W - MARGIN["right"], H - MARGIN["bottom"])],
           fill=(30, 30, 30), width=2)

    for x, y, label, color, dx, dy, anchor in points:
        cx, cy = xmap(x), ymap(y)
        d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=color)
        d.text((cx + dx, cy + dy), label, font=font(21), fill=(40, 40, 40), anchor=anchor)

    d.text((W // 2, 34), title, font=font(34, bold=True), fill=(20, 20, 20), anchor="mt")
    d.text((W // 2, H - 46), xlabel, font=font(26), fill=(40, 40, 40), anchor="mt")
    d.text((26, H // 2), ylabel, font=font(26), fill=(40, 40, 40), anchor="mm")

    img.save(out_path)
    return out_path


def main():
    summary = []
    series = []

    for label, rel, layers, d_model, d_ff, color in RUNS:
        path = ROOT / rel
        rows = parse_log(path)
        evals = [(r["step"], r["valid_loss"]) for r in rows if "valid_loss" in r]
        if not evals:
            print(f"[skip] {label}: {path} 没有 valid_loss")
            continue
        final = evals[-1][1]
        best = min(v for _, v in evals)
        hours = log_span_hours(path)
        grad = [r["raw_grad_norm"] for r in rows if "raw_grad_norm" in r]
        params = param_count(layers, d_model, d_ff)
        summary.append({
            "label": label,
            "layers": layers,
            "d_model": d_model,
            "params": params / 1e6,
            "final": final,
            "best": best,
            "ppl": math.exp(final),
            "hours": hours,
            "max_grad": max(grad) if grad else float("nan"),
            "color": color,
        })
        series.append((label, downsample(evals, 250), color))

    if not summary:
        print("没有任何可用的日志")
        return

    print(f"{'run':<22}{'L':>3}{'d':>6}{'params(M)':>11}{'valid':>8}{'best':>8}{'ppl':>8}{'hours':>8}{'maxGN':>9}")
    for s in summary:
        hours = s["hours"] if s["hours"] is not None else float("nan")
        print(f"{s['label']:<22}{s['layers']:>3}{s['d_model']:>6}{s['params']:>11.1f}"
              f"{s['final']:>8.4f}{s['best']:>8.4f}{s['ppl']:>8.2f}{hours:>8.2f}{s['max_grad']:>9.2f}")

    if len(series) >= 2:
        plot(series, "模型深度：验证损失随训练步数",
             "step", "valid loss", OUT / "fig12_depth_loss_curves.png", x_int=True)

    poi = {
        "2 层": (0, -34, "mm"),
        "4 层（基线）": (16, 22, "lm"),
        "6 层": (0, -34, "mm"),
        "8 层": (-12, -26, "rm"),
        "8 层 × 384（同参数）": (-14, -6, "rm"),
    }
    params_points = [
        (s["params"], s["final"], f"{s['label']} {s['params']:.1f}M", s["color"], *poi.get(s["label"], (0, -34, "mm")))
        for s in summary
    ]
    scatter(params_points, "深度 vs 宽度：参数量与验证损失",
            "参数量（百万）", "最终 valid loss", OUT / "fig13_depth_params_vs_loss.png")

    toi = {
        "2 层": (0, -34, "mm"),
        "4 层（基线）": (0, -34, "mm"),
        "6 层": (-14, 32, "rm"),
        "8 层": (-12, -30, "rm"),
        "8 层 × 384（同参数）": (-14, -38, "rm"),
    }
    time_points = [
        (s["hours"] if s["hours"] is not None else 0.0, s["final"], f"{s['label']}",
         s["color"], *toi.get(s["label"], (0, -34, "mm")))
        for s in summary
    ]
    scatter(time_points, "训练时间与验证损失",
            "训练耗时（小时）", "最终 valid loss", OUT / "fig14_depth_time_vs_loss.png")

    print("\n已生成：fig12_depth_loss_curves / fig13_depth_params_vs_loss / fig14_depth_time_vs_loss")


if __name__ == "__main__":
    main()
