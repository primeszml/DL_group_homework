"""Generate clean Pi0-style neural network architecture schematics:
1. docs/figures/arch_distilbert_pipeline.png  (DistilBERT 6-Layer Encoder + Classification & Temp Scaling)
2. docs/figures/arch_qwen25vl_lora.png        (Qwen2.5-VL-3B 32L ViT + 2x2 Merger + 36L GQA Decoder + LoRA)

Style principles (inspired by OpenPI Pi0 schematic):
- Pure white canvas, crisp orthogonal 90-degree arrows, real residual skip connections
- Soft pastel grouped regions (blue / peach / light-gray / soft-purple attention)
- Tensor shapes beside wires ([B, L, 768], [B, N_v, 2048], etc.) with zero text/line overlap
- Zero walls of prose or unrelated web-deployment text
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _setup_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False


def region(ax, x, y, w, h, fc, ec="none", lw=1.0, radius=0.012, z=1):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#1F2937", tc="#111827",
        size=9.2, weight="medium", lw=1.15, radius=0.008, z=4, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=size, fontweight=weight,
        color=tc, linespacing=1.24, zorder=z + 1,
    )


def plus_node(ax, cx, cy, r=0.012, fc="#FFFFFF", ec="#1F2937", z=6):
    fw, fh = ax.figure.get_size_inches()
    rx = r
    ry = r * (fw / fh)
    c = Ellipse((cx, cy), width=2 * rx, height=2 * ry, facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=z)
    ax.add_patch(c)
    ax.text(cx, cy, "+", ha="center", va="center", fontsize=10.2, fontweight="bold", color=ec, zorder=z + 1)
    return rx, ry


def ortho_arrow(ax, pts, color="#1F2937", lw=1.15, head=True, ls="-", z=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_joinstyle="miter", zorder=z)
    if head:
        ax.annotate(
            "",
            xy=pts[-1],
            xytext=pts[-2],
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.50,head_width=0.27",
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=z,
        )
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, linewidth=lw, linestyle=ls, zorder=z)


def label(ax, x, y, text, size=8.6, weight="normal", color="#111827",
          ha="center", va="center", z=7, bg=None):
    kw = {}
    if bg is not None:
        kw["bbox"] = dict(boxstyle="round,pad=0.14", facecolor=bg, edgecolor="none")
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, fontweight=weight, color=color, linespacing=1.22, zorder=z, **kw)


# ==============================================================================
# 1. DistilBERT Network Architecture (Pi0 Clean Schematic Style)
# ==============================================================================
def build_distilbert_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(13.8, 7.6), dpi=260)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    label(ax, 0.50, 0.945, "DistilBERT Network Architecture (src/baselines/train_distilbert.py)", size=16.0, weight="bold")

    # ---- Left Region: Input & Embeddings (Soft Blue) ----
    region(ax, 0.022, 0.145, 0.252, 0.670, fc="#CFE0FA", ec="none", radius=0.014, z=1)
    label(ax, 0.148, 0.772, "Input & Embedding\n(No Token-Type Emb)", size=10.6, weight="bold")

    label(ax, 0.148, 0.062, "Raw SMS / OCR Text\n(max_len = 128)", size=9.0)
    box(ax, 0.050, 0.175, 0.196, 0.074, "WordPiece Tokenizer\n(vocab = 30,522)", fc="#DCEBFE", size=9.0)
    ortho_arrow(ax, [(0.148, 0.108), (0.148, 0.175)])

    box(ax, 0.038, 0.330, 0.102, 0.082, "Word\nEmbed\n(30522×768)", fc="#DCEBFE", size=8.2)
    box(ax, 0.156, 0.330, 0.102, 0.082, "Position\nEmbed\n(512×768)", fc="#DCEBFE", size=8.2)
    ortho_arrow(ax, [(0.148, 0.249), (0.148, 0.290), (0.089, 0.290), (0.089, 0.330)])
    ortho_arrow(ax, [(0.148, 0.290), (0.207, 0.290), (0.207, 0.330)])
    label(ax, 0.194, 0.268, "[B, L]", size=8.4, color="#374151")

    rx, ry = plus_node(ax, 0.148, 0.478, r=0.012)
    ortho_arrow(ax, [(0.089, 0.412), (0.089, 0.478), (0.148 - rx, 0.478)])
    ortho_arrow(ax, [(0.207, 0.412), (0.207, 0.478), (0.148 + rx, 0.478)])

    box(ax, 0.050, 0.568, 0.196, 0.072, "LayerNorm\n+ Dropout (0.1)", fc="#DCEBFE", size=9.0)
    ortho_arrow(ax, [(0.148, 0.478 + ry), (0.148, 0.568)])

    # ---- Center Container: 6x Transformer Encoder Layers ----
    region(ax, 0.312, 0.105, 0.388, 0.785, fc="#F3F4F6", ec="#94A3B8", lw=1.2, radius=0.014, z=1)
    label(ax, 0.506, 0.858, "6× Transformer Encoder Layers (Full Fine-Tuning)", size=10.2, weight="bold")

    region(ax, 0.332, 0.132, 0.348, 0.692, fc="#DBEAFE", ec="none", radius=0.012, z=2)
    label(ax, 0.506, 0.796, "DistilBERT Encoder (d=768, ffn=3072)", size=9.4, weight="bold", color="#1E3A8A")

    # Wire from Left Embedding to Encoder entry
    ortho_arrow(ax, [(0.148, 0.640), (0.148, 0.678), (0.293, 0.678), (0.293, 0.150), (0.506, 0.150), (0.506, 0.202)])
    label(ax, 0.293, 0.706, "[B, L, 768]", size=8.4, color="#1F2937")

    # Sub-layer 1: Self-Attention
    box(ax, 0.398, 0.202, 0.216, 0.058, "Q / K / V Projections", fc="#EFF6FF", size=9.0)
    box(ax, 0.372, 0.292, 0.268, 0.074, "Multi-Head Self-Attention\n(heads=12, head_dim=64)", fc="#C8B6E2", size=9.0)
    box(ax, 0.398, 0.398, 0.216, 0.054, "Output Projection", fc="#EFF6FF", size=9.0)
    box(ax, 0.398, 0.484, 0.216, 0.050, "Add & LayerNorm", fc="#EFF6FF", size=9.0)

    ortho_arrow(ax, [(0.506, 0.260), (0.506, 0.292)])
    ortho_arrow(ax, [(0.506, 0.366), (0.506, 0.398)])
    ortho_arrow(ax, [(0.506, 0.452), (0.506, 0.484)])
    # Residual 1
    ortho_arrow(ax, [(0.506, 0.176), (0.350, 0.176), (0.350, 0.509), (0.398, 0.509)])

    # Sub-layer 2: FFN
    box(ax, 0.398, 0.568, 0.216, 0.066, "FFN (768 → 3072 → 768)\nGELU + Dropout (0.1)", fc="#EFF6FF", size=8.8)
    box(ax, 0.398, 0.668, 0.216, 0.050, "Add & LayerNorm", fc="#EFF6FF", size=9.0)

    ortho_arrow(ax, [(0.506, 0.534), (0.506, 0.568)])
    ortho_arrow(ax, [(0.506, 0.634), (0.506, 0.668)])
    # Residual 2
    ortho_arrow(ax, [(0.506, 0.550), (0.350, 0.550), (0.350, 0.693), (0.398, 0.693)])

    # ---- Right Region: Classification Head & Calibration (Top-Down flow -> ZERO title crossing!) ----
    region(ax, 0.736, 0.265, 0.242, 0.585, fc="#FDE2C4", ec="none", radius=0.014, z=1)
    label(ax, 0.857, 0.812, "Classification Head\n& Calibration", size=10.5, weight="bold")

    # Clean horizontal wire directly from Encoder top into Slice [CLS]
    ortho_arrow(ax, [(0.506, 0.718), (0.506, 0.742), (0.760, 0.742)])
    label(ax, 0.718, 0.766, "[B, L, 768]", size=8.3, color="#1F2937")

    box(ax, 0.760, 0.714, 0.194, 0.056, "Slice [CLS] Token", fc="#FFF3E0", size=9.0)
    ortho_arrow(ax, [(0.857, 0.714), (0.857, 0.674)])
    label(ax, 0.905, 0.694, "[B, 768]", size=8.2, color="#374151")

    box(ax, 0.760, 0.610, 0.194, 0.064, "pre_classifier\n(768 → 768, ReLU)", fc="#FFF3E0", size=8.8)
    ortho_arrow(ax, [(0.857, 0.610), (0.857, 0.570)])

    box(ax, 0.760, 0.506, 0.194, 0.064, "Dropout (0.2)\n+ classifier (768 → 2)", fc="#FFF3E0", size=8.7)
    ortho_arrow(ax, [(0.857, 0.506), (0.857, 0.464)])
    label(ax, 0.916, 0.485, "Logits [B, 2]", size=8.1, color="#374151")

    box(ax, 0.760, 0.398, 0.194, 0.066, "Temp Scaling (÷ T)\nT = 1.4072 (Val Set)", fc="#FED7AA", ec="#C2410C", lw=1.25, size=8.6, weight="bold")
    ortho_arrow(ax, [(0.857, 0.398), (0.857, 0.354)])

    box(ax, 0.760, 0.302, 0.194, 0.052, "Softmax", fc="#FFF3E0", size=9.0)

    # Clean downward output arrow to P(scam)
    ortho_arrow(ax, [(0.857, 0.302), (0.857, 0.225)])
    label(ax, 0.857, 0.188, "P(scam) [B, 1]\nthr = 0.8436 → Scam / Legit", size=9.1, weight="bold")

    # Compact Pi0-style bottom-right inset box
    region(ax, 0.736, 0.025, 0.242, 0.125, fc="#FFFFFF", ec="#475569", lw=1.0, radius=0.008, z=2)
    label(ax, 0.857, 0.132, "Training & Calibration", size=8.8, weight="bold")
    label(
        ax, 0.750, 0.072,
        "• Loss: CrossEntropy(Logits, y)\n"
        "• Opt: AdamW (lr=5e-5, 2 ep)\n"
        "• Test ECE: 0.0160 (T=1.4072)",
        size=8.0, ha="left", va="center", color="#334155",
    )

    out = OUT_DIR / "arch_distilbert_pipeline.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.18)
    plt.close(fig)
    print("Saved:", out)
    return out


# ==============================================================================
# 2. Qwen2.5-VL-3B + LoRA Network Architecture (Pi0 Clean Schematic Style)
# ==============================================================================
def build_qwen25vl_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(14.8, 8.3), dpi=260)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    label(ax, 0.50, 0.950, "Qwen2.5-VL-3B + LoRA Network Architecture (src/vlm/train_vlm_lora.py)", size=16.0, weight="bold")

    # ---- Left Region: Multimodal Prefix Branch (Frozen, Soft Blue) ----
    region(ax, 0.018, 0.125, 0.304, 0.760, fc="#CFE0FA", ec="none", radius=0.014, z=1)
    label(ax, 0.170, 0.848, "Multimodal Input Branch\n(Frozen Base)", size=10.6, weight="bold")

    label(ax, 0.102, 0.055, "SMS Screenshot\n(440×H, ≤200×28² px)", size=8.6)
    label(ax, 0.256, 0.055, "System + User\nPrompt", size=8.6)

    # Vision sub-column (left)
    box(ax, 0.034, 0.155, 0.136, 0.062, "Conv3D PatchEmbed\n(2×14×14)", fc="#DCEBFE", size=8.3)
    ortho_arrow(ax, [(0.102, 0.095), (0.102, 0.155)])

    # Dynamic ViT sub-container
    region(ax, 0.032, 0.252, 0.140, 0.278, fc="#F3F4F6", ec="#64748B", lw=1.0, radius=0.009, z=2)
    label(ax, 0.102, 0.506, "Dynamic ViT\n(d=1280, H=16)", size=8.3, weight="bold")
    box(ax, 0.042, 0.268, 0.120, 0.054, "Window Attn\n(112px, 2D-RoPE)", fc="#FEF3C7", size=7.8)
    box(ax, 0.042, 0.338, 0.120, 0.054, "Full Attn\n(Global Layout)", fc="#C8B6E2", size=7.8)
    box(ax, 0.042, 0.408, 0.120, 0.056, "RMSNorm +\nSwiGLU (3420)", fc="#EFF6FF", size=7.8)
    ortho_arrow(ax, [(0.102, 0.217), (0.102, 0.252)])
    ortho_arrow(ax, [(0.102, 0.322), (0.102, 0.338)])
    ortho_arrow(ax, [(0.102, 0.392), (0.102, 0.408)])

    # 2x2 Patch Merger MLP
    box(ax, 0.034, 0.585, 0.136, 0.066, "2×2 Patch Merger\nMLP (5120 → 2048)", fc="#DCEBFE", size=8.1)
    ortho_arrow(ax, [(0.102, 0.530), (0.102, 0.585)])
    label(ax, 0.110, 0.557, "[N_p, 1280]", size=7.8, color="#374151", ha="left")

    # Text sub-column (right)
    box(ax, 0.200, 0.155, 0.112, 0.074, "Qwen2.5\nEmbed\n(V=151,936)", fc="#DCEBFE", size=8.2)
    ortho_arrow(ax, [(0.256, 0.095), (0.256, 0.155)])

    # Multimodal Concat
    box(ax, 0.056, 0.715, 0.228, 0.058, "Concat [Vision, Text]", fc="#DCEBFE", size=9.2)
    ortho_arrow(ax, [(0.102, 0.651), (0.102, 0.715)])
    label(ax, 0.110, 0.683, "[B, N_v, 2048]", size=7.8, color="#374151", ha="left")
    ortho_arrow(ax, [(0.256, 0.229), (0.256, 0.715)])
    label(ax, 0.248, 0.440, "[B, L_t, 2048]", size=7.9, color="#374151", ha="right")

    # ---- Center Container: Qwen2.5-3B Decoder Layers + LoRA ----
    region(ax, 0.352, 0.098, 0.398, 0.804, fc="#F3F4F6", ec="#94A3B8", lw=1.2, radius=0.014, z=1)
    label(ax, 0.551, 0.874, "Qwen2.5-3B Decoder Layers + LoRA", size=10.8, weight="bold")

    region(ax, 0.368, 0.120, 0.234, 0.725, fc="#DBEAFE", ec="none", radius=0.011, z=2)
    region(ax, 0.612, 0.120, 0.124, 0.725, fc="#FDE2C4", ec="none", radius=0.011, z=2)
    label(ax, 0.485, 0.822, "Frozen Base (d=2048)", size=9.0, weight="bold", color="#1E3A8A")
    label(ax, 0.674, 0.822, "LoRA (0.98%)", size=9.0, weight="bold", color="#9A3412")

    # Wire from Concat into Decoder entry
    ortho_arrow(ax, [(0.284, 0.744), (0.337, 0.744), (0.337, 0.138), (0.485, 0.138), (0.485, 0.168)])
    label(ax, 0.337, 0.770, "[B, L, 2048]", size=8.1)

    # Attention sub-block
    box(ax, 0.402, 0.168, 0.166, 0.044, "RMSNorm", fc="#EFF6FF", size=8.8)
    box(ax, 0.402, 0.240, 0.166, 0.052, "Q / K / V Projections", fc="#EFF6FF", size=8.7)
    box(ax, 0.622, 0.240, 0.104, 0.052, "LoRA\n(q, k, v)", fc="#FED7AA", ec="#C2410C", lw=1.15, size=8.2, weight="bold")
    rx1, ry1 = plus_node(ax, 0.590, 0.266, r=0.010)
    ortho_arrow(ax, [(0.485, 0.212), (0.485, 0.240)])
    ortho_arrow(ax, [(0.485, 0.225), (0.674, 0.225), (0.674, 0.240)], color="#C2410C", lw=1.05)
    ortho_arrow(ax, [(0.568, 0.266), (0.590 - rx1, 0.266)], head=False)
    ortho_arrow(ax, [(0.622, 0.266), (0.590 + rx1, 0.266)], color="#C2410C", lw=1.05)

    # GQA + mRoPE
    box(ax, 0.390, 0.332, 0.208, 0.068, "Grouped-Query Attn + mRoPE\n(16Q / 2KV, d=128, [16,24,24])", fc="#C8B6E2", size=8.2)
    ortho_arrow(ax, [(0.590, 0.266 + ry1), (0.590, 0.312), (0.485, 0.312), (0.485, 0.332)])

    # O Projection + LoRA(o)
    box(ax, 0.402, 0.432, 0.166, 0.050, "Output Projection", fc="#EFF6FF", size=8.7)
    box(ax, 0.622, 0.432, 0.104, 0.050, "LoRA (o)", fc="#FED7AA", ec="#C2410C", lw=1.15, size=8.2, weight="bold")
    rx2, ry2 = plus_node(ax, 0.590, 0.457, r=0.010)
    ortho_arrow(ax, [(0.485, 0.400), (0.485, 0.432)])
    ortho_arrow(ax, [(0.485, 0.416), (0.674, 0.416), (0.674, 0.432)], color="#C2410C", lw=1.05)
    ortho_arrow(ax, [(0.568, 0.457), (0.590 - rx2, 0.457)], head=False)
    ortho_arrow(ax, [(0.622, 0.457), (0.590 + rx2, 0.457)], color="#C2410C", lw=1.05)

    # Residual 1 join
    rx_r1, ry_r1 = plus_node(ax, 0.485, 0.520, r=0.0105)
    ortho_arrow(ax, [(0.590, 0.457 + ry2), (0.590, 0.520), (0.485 + rx_r1, 0.520)])
    ortho_arrow(ax, [(0.485, 0.150), (0.378, 0.150), (0.378, 0.520), (0.485 - rx_r1, 0.520)])

    # FFN sub-block (generous height for 3 lines!)
    box(ax, 0.402, 0.558, 0.166, 0.044, "RMSNorm", fc="#EFF6FF", size=8.8)
    ortho_arrow(ax, [(0.485, 0.520 + ry_r1), (0.485, 0.558)])

    box(ax, 0.402, 0.632, 0.166, 0.076, "SwiGLU FFN\n(gate / up / down)\n2048 → 11008 → 2048", fc="#EFF6FF", size=8.0)
    box(ax, 0.622, 0.632, 0.104, 0.076, "LoRA\n(gate, up,\ndown)", fc="#FED7AA", ec="#C2410C", lw=1.15, size=8.0, weight="bold")
    rx3, ry3 = plus_node(ax, 0.590, 0.670, r=0.010)
    ortho_arrow(ax, [(0.485, 0.602), (0.485, 0.632)])
    ortho_arrow(ax, [(0.485, 0.617), (0.674, 0.617), (0.674, 0.632)], color="#C2410C", lw=1.05)
    ortho_arrow(ax, [(0.568, 0.670), (0.590 - rx3, 0.670)], head=False)
    ortho_arrow(ax, [(0.622, 0.670), (0.590 + rx3, 0.670)], color="#C2410C", lw=1.05)

    # Residual 2 join
    rx_r2, ry_r2 = plus_node(ax, 0.485, 0.758, r=0.0105)
    ortho_arrow(ax, [(0.590, 0.670 + ry3), (0.590, 0.758), (0.485 + rx_r2, 0.758)])
    ortho_arrow(ax, [(0.485, 0.541), (0.378, 0.541), (0.378, 0.758), (0.485 - rx_r2, 0.758)])

    # ---- Right Column: LM Head + LoRA Inset + SFT Mask Inset ----
    box(ax, 0.785, 0.680, 0.180, 0.048, "RMSNorm", fc="#DCEBFE", size=8.9)
    box(ax, 0.785, 0.758, 0.180, 0.056, "LM Head\n(2048 → 151,936)", fc="#DCEBFE", size=8.7)
    ortho_arrow(ax, [(0.485, 0.758 + ry_r2), (0.485, 0.790), (0.766, 0.790), (0.766, 0.704), (0.785, 0.704)])
    ortho_arrow(ax, [(0.875, 0.728), (0.875, 0.758)])
    ortho_arrow(ax, [(0.875, 0.814), (0.875, 0.860)])
    label(ax, 0.875, 0.896, "Autoregressive JSON\n{\"label\", \"evidence\"}", size=9.1, weight="bold")

    # Inset 1: LoRA Bypass Schematic (middle-right)
    region(ax, 0.774, 0.352, 0.208, 0.285, fc="#FFF7ED", ec="#C2410C", lw=1.1, radius=0.010, z=2)
    label(ax, 0.878, 0.614, "LoRA Module (r=16, α=32)", size=8.9, weight="bold", color="#9A3412")
    label(ax, 0.878, 0.373, "Input h", size=8.2)
    box(ax, 0.788, 0.445, 0.068, 0.072, "W0\n(Frozen)", fc="#DBEAFE", size=7.9)
    box(ax, 0.874, 0.410, 0.094, 0.042, "A (d_in→16)", fc="#FED7AA", ec="#C2410C", size=7.7)
    box(ax, 0.874, 0.478, 0.094, 0.042, "B (16→d_out)", fc="#FED7AA", ec="#C2410C", size=7.7)
    rxl, ryl = plus_node(ax, 0.878, 0.568, r=0.010)
    ortho_arrow(ax, [(0.878, 0.386), (0.878, 0.398), (0.822, 0.398), (0.822, 0.445)])
    ortho_arrow(ax, [(0.878, 0.398), (0.921, 0.398), (0.921, 0.410)], color="#C2410C")
    ortho_arrow(ax, [(0.921, 0.452), (0.921, 0.478)], color="#C2410C")
    ortho_arrow(ax, [(0.822, 0.517), (0.822, 0.568), (0.878 - rxl, 0.568)])
    ortho_arrow(ax, [(0.921, 0.520), (0.921, 0.568), (0.878 + rxl, 0.568)], color="#C2410C")
    label(ax, 0.948, 0.544, "×2.0", size=7.8, weight="bold", color="#C2410C")

    # Inset 2: Pi0-style Causal & SFT Loss Mask Grid (bottom-right, generous spacing)
    region(ax, 0.774, 0.095, 0.208, 0.228, fc="#FFFFFF", ec="#475569", lw=1.0, radius=0.008, z=2)
    label(ax, 0.878, 0.303, "Causal Attn & Loss Mask", size=8.8, weight="bold")
    gx0, gy0, cs = 0.836, 0.165, 0.031
    cols = ["Vis", "Prm", "Out"]
    colors = [
        ["#93C5FD", "#FFFFFF", "#FFFFFF"],
        ["#93C5FD", "#BFDBFE", "#FFFFFF"],
        ["#93C5FD", "#BFDBFE", "#FDBA74"],
    ]
    for r_i in range(3):
        label(ax, gx0 - 0.022, gy0 + (2 - r_i) * cs + cs / 2, cols[r_i], size=7.4, color="#334155")
        label(ax, gx0 + r_i * cs + cs / 2, gy0 + 3 * cs + 0.012, cols[r_i], size=7.4, color="#334155")
        for c_i in range(3):
            rect = Rectangle(
                (gx0 + c_i * cs, gy0 + (2 - r_i) * cs), cs, cs,
                facecolor=colors[r_i][c_i], edgecolor="#475569", linewidth=0.8, zorder=4
            )
            ax.add_patch(rect)
    ax.add_patch(Rectangle((0.786, 0.132), 0.014, 0.014, facecolor="#93C5FD", edgecolor="#475569", lw=0.7, zorder=4))
    label(ax, 0.806, 0.139, "Context only (label = -100)", size=7.2, ha="left", color="#334155")
    ax.add_patch(Rectangle((0.786, 0.109), 0.014, 0.014, facecolor="#FDBA74", edgecolor="#475569", lw=0.7, zorder=4))
    label(ax, 0.806, 0.116, "Target JSON (Causal CE Loss)", size=7.2, ha="left", color="#9A3412", weight="bold")

    out = OUT_DIR / "arch_qwen25vl_lora.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.18)
    plt.close(fig)
    print("Saved:", out)
    return out


# ==============================================================================
# 3. Hashed n-gram + Logistic Regression Pipeline (Clean Matching Style)
# ==============================================================================
def build_ngram_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(13.0, 6.2), dpi=260)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    label(ax, 0.50, 0.935, "Hashed n-gram + Logistic Regression Architecture (src/baselines/train_ngram.py)", size=15.0, weight="bold")

    # ---- Left Region: Text Normalization & Multi-Granularity n-grams ----
    region(ax, 0.025, 0.145, 0.285, 0.700, fc="#CFE0FA", ec="none", radius=0.014, z=1)
    label(ax, 0.1675, 0.800, "1. Text Normalization & n-grams", size=10.4, weight="bold")

    label(ax, 0.1675, 0.065, "Raw SMS Text", size=9.4, weight="bold")
    box(ax, 0.055, 0.190, 0.225, 0.105, "Normalize Text\nlowercase, [0-9] → 0\ncollapse whitespace", fc="#DCEBFE", size=8.8)
    ortho_arrow(ax, [(0.1675, 0.105), (0.1675, 0.190)])

    box(ax, 0.055, 0.380, 0.225, 0.090, "Char 3 / 4 / 5-grams\n(prefix: c:)", fc="#FFFFFF", size=8.8)
    box(ax, 0.055, 0.505, 0.225, 0.088, "Word Unigrams\n(prefix: w:)", fc="#FFFFFF", size=8.8)
    box(ax, 0.055, 0.628, 0.225, 0.088, "Word Bigrams\n(prefix: b:)", fc="#FFFFFF", size=8.8)

    # Branch from Normalize into the 3 boxes
    ortho_arrow(ax, [(0.1675, 0.295), (0.1675, 0.340), (0.042, 0.340), (0.042, 0.672), (0.055, 0.672)])
    ortho_arrow(ax, [(0.042, 0.549), (0.055, 0.549)])
    ortho_arrow(ax, [(0.042, 0.425), (0.055, 0.425)])

    # ---- Center Region: Feature Hashing & Length Normalization ----
    region(ax, 0.355, 0.145, 0.290, 0.700, fc="#F3F4F6", ec="#94A3B8", lw=1.15, radius=0.014, z=1)
    label(ax, 0.500, 0.800, "2. Feature Hashing (No Vocab)", size=10.4, weight="bold")

    box(ax, 0.382, 0.590, 0.236, 0.125, "32-bit FNV-1a Hash\nmod 2¹⁸ (262,144 dims)\nfixed bucket indices", fc="#DBEAFE", size=8.9)
    box(ax, 0.382, 0.410, 0.236, 0.115, "Set Deduplication\nbinary presence per SMS\nF(x) = unique bucket IDs", fc="#FFFFFF", size=8.8)
    box(ax, 0.382, 0.215, 0.236, 0.125, "L2 Length Normalization\nweight = 1 / √|F(x)|\nsparse vector x ∈ R²⁶²¹⁴⁴", fc="#EFF6FF", size=8.8)

    # Merge 3 n-gram outputs into FNV-1a Hash
    ortho_arrow(ax, [(0.280, 0.672), (0.332, 0.672), (0.332, 0.652), (0.382, 0.652)])
    ortho_arrow(ax, [(0.280, 0.549), (0.332, 0.549), (0.332, 0.652)], head=False)
    ortho_arrow(ax, [(0.280, 0.425), (0.332, 0.425), (0.332, 0.549)], head=False)

    ortho_arrow(ax, [(0.500, 0.590), (0.500, 0.525)])
    ortho_arrow(ax, [(0.500, 0.410), (0.500, 0.340)])

    # ---- Right Region: Linear Layer + Sigmoid ----
    region(ax, 0.690, 0.240, 0.285, 0.605, fc="#FDE2C4", ec="none", radius=0.014, z=1)
    label(ax, 0.8325, 0.800, "3. Linear Classifier", size=10.4, weight="bold")

    box(ax, 0.718, 0.590, 0.229, 0.145, "Linear Layer (wᵀx + b)\n262,144 → 1\n(implemented via sparse\nEmbeddingBag lookup)", fc="#FED7AA", ec="#C2410C", lw=1.2, size=8.6, weight="bold")
    box(ax, 0.718, 0.435, 0.229, 0.088, "Sigmoid Activation\nP(scam) = σ(z)", fc="#FFF3E0", size=8.9)
    box(ax, 0.718, 0.285, 0.229, 0.088, "Val Threshold (97% Recall)\nP(scam) ≥ 0.6497 → Scam", fc="#FFF3E0", size=8.6)

    # Wire from L2 norm into Linear Layer
    ortho_arrow(ax, [(0.618, 0.277), (0.668, 0.277), (0.668, 0.662), (0.718, 0.662)])
    ortho_arrow(ax, [(0.8325, 0.590), (0.8325, 0.523)])
    ortho_arrow(ax, [(0.8325, 0.435), (0.8325, 0.373)])

    # Bottom-right training metadata card
    region(ax, 0.690, 0.045, 0.285, 0.155, fc="#FFFFFF", ec="#475569", lw=1.0, radius=0.008, z=2)
    label(ax, 0.8325, 0.175, "Training & Footprint", size=8.9, weight="bold")
    label(
        ax, 0.706, 0.102,
        "• Loss: Binary Cross-Entropy (BCE)\n"
        "• Opt: Adam (lr=0.05, wd=1e-6, 12 ep)\n"
        "• Size: ~1.1 MB | CPU latency < 1 ms",
        size=8.1, ha="left", va="center", color="#334155",
    )

    out = OUT_DIR / "arch_ngram_pipeline.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.18)
    plt.close(fig)
    print("Saved:", out)
    return out


def main() -> None:
    _setup_fonts()
    build_ngram_diagram()
    build_distilbert_diagram()
    build_qwen25vl_diagram()


if __name__ == "__main__":
    main()
