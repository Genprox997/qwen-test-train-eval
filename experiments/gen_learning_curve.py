# -*- coding: utf-8 -*-
"""Regenerate sft_learning_curve.svg with the HONEST FIM numbers (post-fix).

Real data (2026-07-17, FIM mode + fixed extract_body):
  Baseline(0)   = 70.73%   <- highest, the anchor
  ckpt-500      = 57.93%   <- best SFT checkpoint
  ckpt-1000     = 54.88%   <- kept degrading
  ckpt-1500     = 54.27%   <- worst, "the more you train the worse it gets"

This replaces the old (wrong) rising curve that used chat-mode pseudo numbers.
Pure stdlib SVG, no matplotlib needed.
"""

# (name, step, pass@1, passed, note)
DATA = [
    ("Baseline",   0,    70.73, 116, "无 adapter"),
    ("ckpt-500",   500,  57.93, 95,  "SFT 最佳"),
    ("ckpt-1000",  1000, 54.88, 90,  "继续退化"),
    ("ckpt-1500",  1500, 54.27, 89,  "最差"),
]
BASELINE = 70.73

W, H = 760, 470
LEFT, RIGHT, TOP, BOTTOM = 72, 730, 55, 405
YMIN, YMAX = 40, 80
XMIN, XMAX = 0, 1500


def X(s):
    return LEFT + (s - XMIN) / (XMAX - XMIN) * (RIGHT - LEFT)


def Y(v):
    return TOP + (YMAX - v) / (YMAX - YMIN) * (BOTTOM - TOP)


p = []
p.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'font-family="Segoe UI, Arial, sans-serif">')
p.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
p.append(f'<text x="{W/2}" y="28" text-anchor="middle" font-size="16" '
         f'font-weight="bold" fill="#222">SFT pass@1 学习曲线（FIM 真实值，修复后）</text>')

# horizontal grid + y labels
for v in range(YMIN, YMAX + 1, 10):
    y = Y(v)
    p.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{RIGHT}" y2="{y:.1f}" '
             f'stroke="#e6e6e6" stroke-width="1"/>')
    p.append(f'<text x="{LEFT-8}" y="{y+4:.1f}" text-anchor="end" font-size="12" '
             f'fill="#666">{v}%</text>')
# axes
p.append(f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{BOTTOM}" '
         f'stroke="#555" stroke-width="1.5"/>')
p.append(f'<line x1="{LEFT}" y1="{BOTTOM}" x2="{RIGHT}" y2="{BOTTOM}" '
         f'stroke="#555" stroke-width="1.5"/>')
# x labels
for s in [0, 500, 1000, 1500]:
    x = X(s)
    p.append(f'<text x="{x:.1f}" y="{BOTTOM+20:.1f}" text-anchor="middle" '
             f'font-size="12" fill="#666">{s}</text>')
p.append(f'<text x="{(LEFT+RIGHT)/2:.1f}" y="{BOTTOM+42:.1f}" text-anchor="middle" '
         f'font-size="12" fill="#444">训练步数</text>')
p.append(f'<text x="{LEFT-52:.1f}" y="{TOP-14:.1f}" font-size="12" fill="#444">pass@1</text>')

# baseline dashed line
by = Y(BASELINE)
p.append(f'<line x1="{LEFT}" y1="{by:.1f}" x2="{RIGHT}" y2="{by:.1f}" '
         f'stroke="#e23b3b" stroke-width="2" stroke-dasharray="7 5"/>')
p.append(f'<text x="{RIGHT-4:.1f}" y="{by-8:.1f}" text-anchor="end" font-size="12" '
         f'fill="#e23b3b">baseline {BASELINE:.2f}%</text>')

# SFT descending line
pts = [(X(s), Y(v)) for (_, s, v, _, _) in DATA[1:]]
d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
p.append(f'<path d="{d}" fill="none" stroke="#2f6fdb" stroke-width="2.5"/>')

# SFT points + labels
for name, s, v, n, c in DATA[1:]:
    x, y = X(s), Y(v)
    p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#2f6fdb" '
             f'stroke="#fff" stroke-width="1.5"/>')
    dy = -16
    p.append(f'<text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" font-size="11" '
             f'fill="#222">{v:.2f}%</text>')
    p.append(f'<text x="{x:.1f}" y="{y+dy-13:.1f}" text-anchor="middle" font-size="10" '
             f'fill="#2f6fdb">{name}</text>')

p.append(f'<text x="{LEFT}" y="{H-10:.1f}" font-size="11" fill="#888">'
         f'红线=baseline（最高）；蓝线=SFT 单调下降，越训越差（ckpt-500 最优，1500 最差）</text>')
p.append('</svg>')

out = "experiments/sft_learning_curve.svg"
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(p))
print("wrote", out)
