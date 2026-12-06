"""Generate 3 publication-grade Chinese/English technical architecture diagrams:
1. docs/figures/arch_distilbert_pipeline.png
2. docs/figures/arch_qwen25vl_lora.png
3. docs/figures/arch_web_deployment.png

All layer dimensions, training settings, and web engineering details strictly match:
- checkpoints/distilbert/config.json & src/baselines/train_distilbert.py
- Official Qwen/Qwen2.5-VL-3B-Instruct config.json & src/vlm/train_vlm_lora.py
- web/app.py & web/hf_space/app.py
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _setup_fonts() -> None:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            font_manager.fontManager.addfont(p)
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Droid Sans Fallback",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    fc: str = "#EFF6FF",
    ec: str = "#2563EB",
    title_color: str = "#1E3A8A",
    body_color: str = "#1F2937",
    lw: float = 1.6,
    title_size: float = 10.2,
    body_size: float = 8.4,
    radius: float = 0.012,
    header_bar: bool = False,
    header_fc: str | None = None,
    align: str = "center",
    ls: str = "-",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(box)

    tx = x + (w / 2 if align == "center" else 0.013)

    if header_bar:
        hh = min(0.040, h * 0.28)
        hbar = FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle=f"round,pad=0.003,rounding_size={radius * 0.75}",
            facecolor=header_fc or ec,
            edgecolor=ec,
            linewidth=lw * 0.7,
            zorder=3,
        )
        ax.add_patch(hbar)
        ax.text(
            tx,
            y + h - hh / 2,
            title,
            ha=align,
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
        )
        if body:
            ax.text(
                tx,
                y + (h - hh) / 2,
                body,
                ha=align,
                va="center",
                fontsize=body_size,
                color=body_color,
                linespacing=1.35,
                zorder=4,
            )
    else:
        if body:
            # Top-anchored deterministic layout prevents title/body overlap for any line count
            title_lines = title.count("\n") + 1
            top_pad = min(0.011, h * 0.14)
            title_y = y + h - top_pad
            ax.text(
                tx,
                title_y,
                title,
                ha=align,
                va="top",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                linespacing=1.18,
                zorder=4,
            )
            title_h_est = title_lines * (title_size * 0.00215) + 0.006
            body_top = title_y - title_h_est
            body_mid = (body_top + (y + 0.006)) / 2
            ax.text(
                tx,
                body_mid,
                body,
                ha=align,
                va="center",
                fontsize=body_size,
                color=body_color,
                linespacing=1.32,
                zorder=4,
            )
        else:
            ax.text(
                tx,
                y + h / 2,
                title,
                ha=align,
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                linespacing=1.22,
                zorder=4,
            )


def draw_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#475569",
    lw: float = 1.8,
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.2,head_width=4.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)


def draw_badge(ax, x: float, y: float, w: float, h: float, text: str, fc: str, tc: str = "#FFFFFF", size: float = 8.0):
    b = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.002,rounding_size=0.006",
        facecolor=fc,
        edgecolor="none",
        zorder=6,
    )
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold", color=tc, zorder=7)


def draw_header(ax, title: str, subtitle: str, legend_items: list[tuple[str, str, str]]) -> None:
    banner = FancyBboxPatch(
        (0.012, 0.910),
        0.976,
        0.078,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        facecolor="#0F172A",
        edgecolor="none",
        zorder=1,
    )
    ax.add_patch(banner)
    ax.text(0.026, 0.961, title, ha="left", va="center", fontsize=13.8, fontweight="bold", color="#FFFFFF", zorder=2)
    ax.text(0.026, 0.927, subtitle, ha="left", va="center", fontsize=8.6, color="#CBD5E1", zorder=2)

    # Compact right-aligned legend pills on upper right row only (never touches subtitle!)
    lx = 0.978
    for label, fc, ec in reversed(legend_items):
        # Count CJK vs ASCII width conservatively
        eff_len = sum(1.0 if ord(ch) > 127 else 0.58 for ch in label)
        bw = 0.020 + eff_len * 0.0108
        lx -= bw
        b = FancyBboxPatch(
            (lx, 0.946),
            bw - 0.005,
            0.030,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.3,
            zorder=3,
        )
        ax.add_patch(b)
        ax.text(lx + (bw - 0.005) / 2, 0.961, label, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#0F172A", zorder=4)
        lx -= 0.005


# ==============================================================================
# Diagram 1: DistilBERT Architecture + Training & Web Deployment Modifications
# ==============================================================================
def build_distilbert_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(16.2, 9.7), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    draw_header(
        ax,
        "DistilBERT 网络结构、微调校准与两阶段 OCR / 网页部署改造全景图",
        "基座: distilbert-base-uncased (66M, 6 Layers x 768d x 12 Heads)  |  源码: src/baselines/train_distilbert.py · run_ocr_distilbert.py · web/hf_space/app.py",
        [
            ("官方原版结构", "#EFF6FF", "#2563EB"),
            ("训练与微调改动", "#FFF7ED", "#EA580C"),
            ("网页部署改造", "#ECFDF5", "#059669"),
        ],
    )

    # Left container
    draw_box(
        ax, 0.014, 0.022, 0.566, 0.872,
        "一、DistilBERT 完整前向网络结构与双模态输入路径",
        fc="#FFFFFF", ec="#CBD5E1", lw=1.3, header_bar=True, header_fc="#1E3A8A", title_size=10.6, align="left"
    )

    # Dual inputs
    draw_box(
        ax, 0.030, 0.752, 0.250, 0.088,
        "路线 A · 原始英文短信文本",
        "train 7,608 / val 854 / test 884\n无 OCR 噪声 · 测试集上限对照",
        fc="#EFF6FF", ec="#3B82F6", title_size=9.6, body_size=8.2
    )
    draw_box(
        ax, 0.300, 0.752, 0.264, 0.088,
        "路线 B · 手机截图 -> EasyOCR",
        "CRAFT 文本检测 + CRNN 字符识别\nUI_CHROME_PATTERNS 5 条正则去状态栏",
        fc="#FEF2F2", ec="#DC2626", title_color="#991B1B", title_size=9.6, body_size=8.2
    )
    draw_arrow(ax, 0.155, 0.752, 0.235, 0.718, color="#2563EB")
    draw_arrow(ax, 0.432, 0.752, 0.355, 0.718, color="#DC2626")

    # Tokenizer + Fix
    draw_box(
        ax, 0.030, 0.630, 0.534, 0.084,
        "WordPiece 分词器 (vocab = 30,522 · max_len = 128 · 动态 padding)",
        "[改动1 跨版本兼容] 显式 return_token_type_ids=False + enc.pop('token_type_ids', None)\n修复 transformers 5.x 默认返回 token_type_ids 导致 DistilBERT forward 报错问题",
        fc="#FFF7ED", ec="#EA580C", title_color="#9A3412", title_size=9.5, body_size=8.1
    )
    draw_arrow(ax, 0.297, 0.630, 0.297, 0.600)

    # Embeddings
    draw_box(
        ax, 0.030, 0.520, 0.534, 0.076,
        "Embeddings 层  (输出张量: B x L x 768)",
        "Word Embedding (30522x768) + Positional Embedding (512x768) + LayerNorm + Dropout(0.1)\n注：相比 BERT-base 彻底移除了 Segment (Token-Type) Embeddings 与 Pooler 层",
        fc="#EFF6FF", ec="#2563EB", title_size=9.5, body_size=8.1
    )
    draw_arrow(ax, 0.297, 0.520, 0.297, 0.490)

    # 6 Transformer Encoder Blocks
    draw_box(
        ax, 0.030, 0.278, 0.534, 0.208,
        "6 x Transformer Encoder Blocks（全参数微调 · 蒸馏自 BERT-base 12 层偶数层）",
        fc="#F8FAFC", ec="#2563EB", lw=1.7, header_bar=True, header_fc="#2563EB", title_size=9.5, align="left"
    )
    draw_box(
        ax, 0.046, 0.370, 0.238, 0.068,
        "Multi-Head Self-Attention",
        "12 Heads x 64d = 768 · attn_drop=0.1\nQ/K/V 线性投影 + 残差 + LayerNorm",
        fc="#DBEAFE", ec="#3B82F6", title_size=8.9, body_size=7.8
    )
    draw_arrow(ax, 0.286, 0.404, 0.312, 0.404, color="#2563EB")
    draw_box(
        ax, 0.314, 0.370, 0.234, 0.068,
        "Position-wise FFN",
        "768 -> 3072 (GELU) -> 768\nDropout(0.1) + 残差 + LayerNorm",
        fc="#DBEAFE", ec="#3B82F6", title_size=8.9, body_size=7.8
    )
    draw_box(
        ax, 0.046, 0.290, 0.502, 0.070,
        "知识蒸馏预训练与下游监督微调（Sanh et al., 2019 · 参数量 110M -> 66M, 提速 60%）",
        "预训练三重损失：MLM 掩码建模 + 教师软标签 KL 散度蒸馏 + 隐状态余弦对齐损失\n本项目下游微调：全参更新 6 层 Encoder + 分类头，CrossEntropyLoss (AdamW 5e-5, 2 Ep)",
        fc="#FFF7ED", ec="#F97316", title_color="#9A3412", title_size=8.6, body_size=7.8
    )
    draw_arrow(ax, 0.297, 0.278, 0.297, 0.248)

    # Classification Head
    draw_box(
        ax, 0.030, 0.162, 0.534, 0.082,
        "序列分类头 (DistilBertForSequenceClassification)",
        "取首 token [CLS] 隐向量 h[0] (768)  ->  pre_classifier (768->768) + ReLU + Dropout(0.2)\n->  classifier (768->2)  ->  2 维原始 Logits [z_legit, z_scam]",
        fc="#EFF6FF", ec="#2563EB", title_size=9.5, body_size=8.1
    )
    draw_arrow(ax, 0.297, 0.162, 0.297, 0.132)

    # Temperature Scaling + Threshold Calibration
    draw_box(
        ax, 0.030, 0.036, 0.534, 0.092,
        "[改动2 后处理概率校准与高召回阈值] 冻结权重 · 仅在 854 条真实 val 拟合",
        "LBFGS 温度缩放：p_cal = softmax(logits / T)，拟合最优 T = 1.4072（测试集 10-bin ECE = 0.0160）\n高召回阈值标定：按 val 正样本 Recall >= 97% 锁定 threshold = 0.8436（写入 guard_meta.json 共用）",
        fc="#FFF7ED", ec="#EA580C", lw=1.7, title_color="#9A3412", title_size=9.4, body_size=8.1
    )

    # Right Panel Top: Training modifications
    draw_box(
        ax, 0.598, 0.478, 0.388, 0.416,
        "二、我们在训练与评测阶段做的核心改动",
        fc="#FFFFFF", ec="#FDBA74", lw=1.5, header_bar=True, header_fc="#EA580C", title_size=10.5, align="left"
    )
    train_items = [
        ("1. 全参监督微调对齐防泄漏数据",
         "• 在 7,608 条 train 上以 AdamW(lr=5e-5) + 线性衰减至 0、bs=32、2 Ep 微调\n"
         "• 854 条真实 val 专司校准与选阈值；884 条真实 test 全程单次盲测"),
        ("2. CUDA 升级与 transformers 5.x 兼容修复",
         "• 上游脚本偏 Apple MPS；改造为自动检测 CUDA / MPS / CPU 批处理\n"
         "• 显式剥离 token_type_ids，彻底解决新版分词器 forward 报错"),
        ("3. 温度缩放校准 + 高召回阈值防漏报",
         "• 解决微调 Transformer 概率过自信，测试集 ECE 压低至 0.0160\n"
         "• 纯文本 Test F1 = 94.87% | Recall = 93.15% | FPR = 1.26%"),
        ("4. 构建同权重两阶段 OCR 截图对照基线",
         "• EasyOCR + 5 条 UI_CHROME 正则清洗，沿用完全相同的 T 与 thr\n"
         "• 暴露纯 OCR 级联掉点：Recall 骤降 -7.26% (85.89%, F1 92.21%)"),
    ]
    cy = 0.768
    for t, b in train_items:
        draw_box(ax, 0.612, cy, 0.360, 0.078, t, b, fc="#FFF7ED", ec="#FB923C", title_color="#9A3412", title_size=8.9, body_size=7.8, align="left")
        cy -= 0.091

    # Right Panel Bottom: Web deployment modifications
    draw_box(
        ax, 0.598, 0.022, 0.388, 0.438,
        "三、我们为网页端部署做的工程改造",
        fc="#FFFFFF", ec="#6EE7B7", lw=1.5, header_bar=True, header_fc="#059669", title_size=10.5, align="left"
    )
    web_items = [
        ("1. ZeroGPU 动静分离：纯文本页锁定 CPU 免配额",
         "• Tab 3「粘贴短信检测」在 HF Space 中显式 model.to('cpu')\n"
         "• 66M 轻量模型 CPU 毫秒级响应，不消耗 ZeroGPU 配额、免登录无限次"),
        ("2. 截图对比页按需迁入 CUDA + 全局单例缓存",
         "• Tab 1/Tab 2 在 @spaces.GPU 内动态迁至 GPU 加速 EasyOCR + 分类\n"
         "• 进程级 _CACHE 懒加载常驻，避免每次请求重复加载 236 MB 权重"),
        ("3. 双源免 Token 自动冷启动拉取",
         "• 优先从 HF brightml/checkwithus-checkpoints 同步 distilbert/\n"
         "• 失败自动回退 GitHub Release v1.0-artifacts，杜绝冷启动白屏"),
        ("4. 弥补分类头无证据缺陷：前端 5 类风险标红",
         "• DistilBERT 仅输出标量概率；网页层叠加 5 级风险正则胶囊与 <mark> 标红\n"
         "• 与 VLM 原生高危短语卡片视觉统一，适老化大字号高对比展示"),
    ]
    cy = 0.334
    for t, b in web_items:
        draw_box(ax, 0.612, cy, 0.360, 0.078, t, b, fc="#ECFDF5", ec="#34D399", title_color="#065F46", title_size=8.9, body_size=7.8, align="left")
        cy -= 0.098

    out = OUT_DIR / "arch_distilbert_pipeline.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved:", out)
    return out


# ==============================================================================
# Diagram 2: Qwen2.5-VL-3B-Instruct Architecture + LoRA Tuning & Supervision
# ==============================================================================
def build_qwen25vl_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(16.5, 10.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    draw_header(
        ax,
        "Qwen2.5-VL-3B-Instruct 完整网络结构、LoRA 微调改动与单通 -100 监督机制",
        "基座: Qwen/Qwen2.5-VL-3B-Instruct (32L ViT + 2x2 Merger + 36L Qwen2.5-3B LLM)  |  源码: src/vlm/train_vlm_lora.py · prompts.py · build_vlm_dataset.py",
        [
            ("冻结官方主干", "#EFF6FF", "#2563EB"),
            ("可训练 LoRA / 监督", "#FFF7ED", "#EA580C"),
            ("v1->v2 数据与工程改动", "#F5F3FF", "#7C3AED"),
        ],
    )

    # Left main backbone container
    draw_box(
        ax, 0.014, 0.022, 0.596, 0.872,
        "一、Qwen2.5-VL-3B 三段式多模态架构 + LoRA 注入与单通 -100 掩码监督",
        fc="#FFFFFF", ec="#CBD5E1", lw=1.3, header_bar=True, header_fc="#1E3A8A", title_size=10.6, align="left"
    )

    # Input + Pixel Budget Crop
    draw_box(
        ax, 0.030, 0.770, 0.564, 0.072,
        "输入：手机短信截图 (440 x H RGB) + [改动1 动态分辨率像素裁剪]",
        "AutoProcessor 显式约束 min_pixels = 64x28^2 (50k) ~ max_pixels = 200x28^2 (156.8k)\n保留 440px 小字 URL 1:1 原生清晰度，避免默认上界引发 2x 无意义上采样，大幅压缩显存与耗时",
        fc="#F5F3FF", ec="#7C3AED", title_color="#5B21B6", title_size=9.4, body_size=8.0
    )
    draw_arrow(ax, 0.312, 0.770, 0.312, 0.744)

    # Stage 1: Vision Encoder
    draw_box(
        ax, 0.030, 0.628, 0.564, 0.114,
        "Stage 1 · Native Dynamic-Resolution ViT 视觉编码器  [参数冻结 FROZEN]",
        "Conv3D PatchEmbed (2x14x14, 静态图沿时间维复制) -> 32 层 ViT (hidden=1280, heads=16, SwiGLU=3420, RMSNorm, 2D-RoPE)\n"
        "• 28 层局部 Window Attention (window_size=112px, 即 8x8 patches，线性复杂度防长图显存爆炸)\n"
        "• 仅 4 层全局 Full Attention（官方 config: fullatt_block_indexes = [7, 15, 23, 31]）融合全局排版与上下文",
        fc="#EFF6FF", ec="#2563EB", title_size=9.4, body_size=7.95
    )
    draw_arrow(ax, 0.312, 0.628, 0.312, 0.600)

    # Stage 2: Patch Merger
    draw_box(
        ax, 0.030, 0.526, 0.564, 0.072,
        "Stage 2 · 2x2 Spatial Patch Merger 跨模态投影器  [参数冻结 FROZEN]",
        "将相邻 2x2 个 14x14 视觉 Patch 合并为 1 个视觉 Token（28x28 px / token）\n2 层 MLP 线性映射：1280 x 4 = 5120 -> 5120 (GELU) -> 2048（对齐 LLM 隐空间，视觉序列压缩 4 倍）",
        fc="#EFF6FF", ec="#2563EB", title_size=9.4, body_size=7.95
    )
    draw_arrow(ax, 0.312, 0.526, 0.312, 0.498)

    # Stage 3: Qwen2.5-3B LLM + LoRA
    draw_box(
        ax, 0.030, 0.250, 0.564, 0.246,
        "Stage 3 · Qwen2.5-3B Causal LM 解码器（36 层 · 主权重冻结 + LoRA 旁路可训练）",
        fc="#F8FAFC", ec="#2563EB", lw=1.7, header_bar=True, header_fc="#1D4ED8", title_size=9.5, align="left"
    )
    draw_box(
        ax, 0.044, 0.328, 0.258, 0.122,
        "36 层 Transformer Decoder [冻结]",
        "• hidden=2048, SwiGLU=11008, RMSNorm\n"
        "• GQA 注意力: 16Q / 2KV (head_dim=128)\n"
        "• Multimodal RoPE (mRoPE):\n"
        "  section=[16(T), 24(H), 24(W)], theta=1e6\n"
        "• vocab=151,936 (tie_word_embeddings)",
        fc="#DBEAFE", ec="#3B82F6", title_size=8.8, body_size=7.65, align="left"
    )
    draw_box(
        ax, 0.316, 0.328, 0.264, 0.122,
        "PEFT LoRA 低秩旁路 [仅 0.98% 参数]",
        "• 注入全部 7 类线性层 (W = W0 + a/r * BA)：\n"
        "  Attn: q_proj, k_proj, v_proj, o_proj\n"
        "  MLP : gate_proj, up_proj, down_proj\n"
        "• r=16, alpha=32 (缩放 2.0), dropout=0.05\n"
        "• 权重仅 ~135 MB，保护 3B 世界知识不遗忘",
        fc="#FFF7ED", ec="#EA580C", lw=1.7, title_color="#9A3412", title_size=8.8, body_size=7.65, align="left"
    )
    draw_arrow(ax, 0.302, 0.389, 0.316, 0.389, color="#EA580C", lw=2.0)

    draw_box(
        ax, 0.044, 0.260, 0.536, 0.058,
        "自回归输出层 (LM Head 2048 -> 151,936)  ·  贪心解码 do_sample=False, max_new_tokens=110",
        "输出严格双键 JSON：{\"label\": \"scam\" | \"legit\", \"evidence\": \"2~4 条分号分隔原文高危短语\"}（测试集 100.00% 合规）",
        fc="#EFF6FF", ec="#2563EB", title_size=8.6, body_size=7.8
    )
    draw_arrow(ax, 0.312, 0.250, 0.312, 0.222)

    # Supervision Box
    draw_box(
        ax, 0.030, 0.036, 0.564, 0.184,
        "核心监督方式 · 单通助手独占交叉熵掩码（prepare_training_batch · Single-Pass -100 Masking）",
        fc="#FFFBEB", ec="#D97706", lw=1.7, header_bar=True, header_fc="#D97706", title_size=9.4, align="left"
    )
    sy = 0.118
    sh = 0.052
    draw_box(ax, 0.042, sy, 0.088, sh, "System\nPrompt", "", fc="#E2E8F0", ec="#64748B", title_color="#334155", title_size=7.7, radius=0.006)
    draw_box(ax, 0.135, sy, 0.118, sh, "<|vision|>\n视觉 Tokens", "", fc="#DBEAFE", ec="#3B82F6", title_color="#1E40AF", title_size=7.7, radius=0.006)
    draw_box(ax, 0.258, sy, 0.095, sh, "User Prompt\n+ assistant\\n", "", fc="#E2E8F0", ec="#64748B", title_color="#334155", title_size=7.5, radius=0.006)
    draw_box(ax, 0.360, sy, 0.174, sh, "{\"label\":\"scam\",\n\"evidence\":\"...\"}<|end|>", "", fc="#FEE2E2", ec="#DC2626", lw=1.8, title_color="#991B1B", title_size=7.7, radius=0.006)
    draw_box(ax, 0.539, sy, 0.043, sh, "Pad", "", fc="#E2E8F0", ec="#64748B", title_color="#475569", title_size=7.5, radius=0.006)

    draw_badge(ax, 0.042, 0.086, 0.311, 0.025, "labels[:plen] = -100（不计梯度，零浪费）", "#64748B", size=7.5)
    draw_badge(ax, 0.360, 0.086, 0.174, 0.025, "100% 计算 CrossEntropy Loss", "#DC2626", size=7.5)
    draw_badge(ax, 0.539, 0.086, 0.043, 0.025, "-100", "#64748B", size=7.3)

    ax.text(
        0.044, 0.060,
        "• _find_assistant_start() 定位 <|im_start|>assistant\\n 边界 plen（未命中自动重分词回退）；右填充 pad 同样置 -100\n"
        "• 一次监督联合优化三目标：1) 像素直读抗 OCR 畸变   2) 压低零样本 25.63% 高误报至 1.89%   3) 零幻觉精确抽取原文短语",
        ha="left", va="center", fontsize=7.7, color="#78350F", linespacing=1.35, zorder=5
    )

    # Right Panel: 5 Core Training & Supervision Modifications
    draw_box(
        ax, 0.626, 0.022, 0.360, 0.872,
        "二、我们在训练与微调中做的 5 项关键改动",
        fc="#FFFFFF", ec="#C4B5FD", lw=1.5, header_bar=True, header_fc="#6D28D9", title_size=10.5, align="left"
    )

    mods = [
        ("改动 1 · 监督目标重构（v1 全文 -> v2 精简短语）",
         "• 痛点：v1 上限 160 字，93.7% 短短信被模型整段照抄\n"
         "• 重构：build_vlm_dataset.py 五级原文短语抽取（P1 URL->\n"
         "  P2 金额->P3 威胁->P4 诱导->P5 实体），均长 115->30 字\n"
         "• 效果：FPR 2.83%->1.89%(-33%) · JSON 100% · 提速 3x",
         "#F5F3FF", "#7C3AED", "#5B21B6"),
        ("改动 2 · T4 / L4 硬件精度自适应 + fp32 LoRA 稳态",
         "• 痛点：T4 (SM75) 无硬件 bf16，软件模拟极慢且易梯度溢出\n"
         "• 改动：按 get_device_capability()[0]>=8 切换 L4 bf16 vs\n"
         "  T4 硬件 fp16 + GradScaler；强制 LoRA 权重保持 fp32\n"
         "• 彻底修复 scaler.unscale_() 崩溃（兼容从零与断点续训）",
         "#FFF7ED", "#EA580C", "#9A3412"),
        ("改动 3 · 非重入梯度检查点 + 验证态无损热切换",
         "• 开启 gradient_checkpointing(use_reentrant=False) +\n"
         "  enable_input_require_grads() 修复 PEFT 反传无梯度\n"
         "• 每轮 val 评估自动关闭 grad_ckpt 并开 use_cache=True\n"
         "  批推理加速，finally 块无损恢复训练配置与 right padding",
         "#FFF7ED", "#EA580C", "#9A3412"),
        ("改动 4 · 确定性洗牌 + 每 100 步 Drive 断点续训",
         "• 每轮用 seed + epoch*1009 固定置换顺序，续训零偏移\n"
         "• 每 100 opt_step 持久化 adapter + optimizer + scheduler\n"
         "  + scaler + state.json，应对免费 Colab GPU 定时断连",
         "#EFF6FF", "#2563EB", "#1E3A8A"),
        ("改动 5 · 双配方跨 Epoch 饱和消融与严格 val 早停",
         "• 完整跑通 v1 (5-Epoch) 与 v2 (3-Epoch) 双验证曲线\n"
         "• 两条路线均在 Epoch 2 达峰（Val F1 96.00% / 95.91%）\n"
         "• 线上部署 v2 Best Ep2：Test F1 94.09% · 挽回 21/22 OCR 错",
         "#ECFDF5", "#059669", "#065F46"),
    ]
    cy = 0.708
    for title_m, body_m, fc, ec, tc in mods:
        draw_box(ax, 0.640, cy, 0.332, 0.134, title_m, body_m, fc=fc, ec=ec, title_color=tc, title_size=8.75, body_size=7.65, align="left")
        cy -= 0.167

    out = OUT_DIR / "arch_qwen25vl_lora.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved:", out)
    return out


# ==============================================================================
# Diagram 3: Elder-Friendly Web Deployment Architecture & Modifications
# ==============================================================================
def build_web_deployment_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(16.2, 9.6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    draw_header(
        ax,
        "Check With Us 适老化多模态网页系统部署架构与五大工程改造",
        "线上永久入口: huggingface.co/spaces/brightml/check-with-us (ZeroGPU)  |  本地 & Colab 兜底: web/app.py · notebooks/06_web_demo.ipynb",
        [
            ("适老化前端交互", "#EFF6FF", "#2563EB"),
            ("ZeroGPU / 显存优化", "#FFF7ED", "#EA580C"),
            ("权重引导与容错", "#ECFDF5", "#059669"),
        ],
    )

    # Row 1: Gradio UI Tabs
    draw_box(
        ax, 0.014, 0.722, 0.972, 0.172,
        "一、适老化 Gradio 5 交互层（高对比度红/绿大字号卡片 · 兼容 Gradio 4/5/6 CSS 签名）",
        fc="#FFFFFF", ec="#93C5FD", lw=1.4, header_bar=True, header_fc="#1D4ED8", title_size=10.5, align="left"
    )
    draw_box(
        ax, 0.030, 0.738, 0.298, 0.106,
        "Tab 1 · 短信/聊天截图检测（主力）",
        "• 切换 LoRA VLM v2 / Zero-shot / OCR+DistilBERT\n• 内置 4 张测试集真实样例（含 test_00105 挽回）\n• 输出高危短语胶囊 + 原文 <mark> 标红 + 原始复核框",
        fc="#EFF6FF", ec="#2563EB", title_size=9.1, body_size=7.8, align="left"
    )
    draw_box(
        ax, 0.351, 0.738, 0.298, 0.106,
        "Tab 2 · 三模型同图横向对比",
        "• 单次上传同屏并排运行三套视觉方案：\n  1) OCR+DistilBERT  2) Zero-shot  3) LoRA VLM v2\n• 直观展示两阶段 OCR 漏报如何被端到端 VLM 挽回",
        fc="#EFF6FF", ec="#2563EB", title_size=9.1, body_size=7.8, align="left"
    )
    draw_box(
        ax, 0.672, 0.738, 0.298, 0.106,
        "Tab 3 · 粘贴短信文本检测（免配额）",
        "• 切换 DistilBERT (T=1.4072) 与 n-gram+LR (1MB)\n• 内置 5 条一键体验短信（银行/政府/正常验证码等）\n• HF Space 中锁定 CPU 运行，免登录无限次毫秒响应",
        fc="#ECFDF5", ec="#059669", title_color="#065F46", title_size=9.1, body_size=7.8, align="left"
    )

    draw_arrow(ax, 0.180, 0.722, 0.260, 0.678, color="#EA580C", lw=2.0)
    draw_arrow(ax, 0.500, 0.722, 0.420, 0.678, color="#EA580C", lw=2.0)
    draw_arrow(ax, 0.820, 0.722, 0.820, 0.678, color="#059669", lw=2.0)

    # Row 2 Left: GPU Path
    draw_box(
        ax, 0.014, 0.256, 0.644, 0.422,
        "二、GPU 视觉推理路径与显存/配额核心改造（web/hf_space/app.py & web/app.py）",
        fc="#FFFFFF", ec="#FDBA74", lw=1.5, header_bar=True, header_fc="#EA580C", title_size=10.4, align="left"
    )
    draw_box(
        ax, 0.030, 0.542, 0.612, 0.082,
        "[部署改动1] 顶层 @spaces.GPU 装饰器 + 精准配额预算（修复 ZeroGPU 两大线上报错）",
        "• 严格将 @gpu_decorator 挂在顶层事件函数 check_screenshot_hf(duration=45s) 与 compare_three_models_hf(duration=75s)\n"
        "• 修复早期嵌套子函数装饰导致的 No CUDA GPUs available，并从 180s 压降至 45s/75s 消除匿名 ZeroGPU quota exceeded",
        fc="#FFF7ED", ec="#EA580C", title_color="#9A3412", title_size=9.0, body_size=7.8, align="left"
    )
    draw_arrow(ax, 0.336, 0.542, 0.336, 0.514, color="#EA580C")

    draw_box(
        ax, 0.030, 0.360, 0.612, 0.152,
        "[部署改动2] 单底座共享 PeftModel + disable_adapter() 零额外显存热切换（显存减半！）",
        fc="#FEF2F2", ec="#DC2626", lw=1.7, header_bar=True, header_fc="#DC2626", title_size=9.1, align="left"
    )
    draw_box(
        ax, 0.044, 0.372, 0.252, 0.094,
        "唯一驻留底座 (~6.0 GB)",
        "• Qwen2.5-VL-3B-Instruct\n• HF Space: 原生 bf16 + low_cpu_mem\n  (去除 bitsandbytes 防容器编译冲突)\n• Colab T4: 可选 4-bit NF4 进一步降显存",
        fc="#FFFFFF", ec="#EF4444", title_color="#991B1B", title_size=8.5, body_size=7.45, align="left"
    )
    draw_box(
        ax, 0.314, 0.372, 0.146, 0.094,
        "LoRA 旁路 (~135M)",
        "v2 Best Ep2\nPeftModel 挂载\n默认激活运行",
        fc="#FFF7ED", ec="#F97316", title_color="#9A3412", title_size=8.4, body_size=7.55
    )
    draw_box(
        ax, 0.478, 0.372, 0.152, 0.094,
        "切换 Zero-shot",
        "with model.\ndisable_adapter():\n0 额外显存 · 0 ms",
        fc="#EFF6FF", ec="#2563EB", title_color="#1E40AF", title_size=8.4, body_size=7.55
    )
    draw_arrow(ax, 0.296, 0.419, 0.314, 0.419, color="#DC2626")
    draw_arrow(ax, 0.460, 0.419, 0.478, 0.419, color="#2563EB")

    draw_box(
        ax, 0.030, 0.268, 0.612, 0.078,
        "[部署改动3] 三级稳健 JSON 解析 + VLM 原生高危短语胶囊高亮渲染（_render_result_card）",
        "• parse_vlm_output(): 去围栏 -> 严格 json.loads -> 正则容错 -> 关键词兜底，保障前端永不崩溃\n"
        "• 自动识别 v2 分号分隔短语（如 ANZ; please access; cancelrequest-anz.com/），按 5 类风险标签直出胶囊并正文标红",
        fc="#F5F3FF", ec="#7C3AED", title_color="#5B21B6", title_size=9.0, body_size=7.75, align="left"
    )
    draw_arrow(ax, 0.336, 0.360, 0.336, 0.346, color="#7C3AED")

    # Row 2 Right: CPU Path
    draw_box(
        ax, 0.676, 0.256, 0.310, 0.422,
        "三、CPU 轻量文本推理路径（零 GPU 消耗）",
        fc="#FFFFFF", ec="#6EE7B7", lw=1.5, header_bar=True, header_fc="#059669", title_size=10.2, align="left"
    )
    draw_box(
        ax, 0.690, 0.510, 0.282, 0.114,
        "DistilBERT (CPU 常驻 · 236 MB)",
        "• Tab 3 强制 model.to('cpu') 推理\n"
        "• 复用温度 T=1.4072 与 thr=0.8436\n"
        "• 单条短信 < 40 ms，零 ZeroGPU 扣额\n"
        "• Tab 1/2 OCR 时才按需迁入 CUDA",
        fc="#ECFDF5", ec="#10B981", title_color="#065F46", title_size=8.8, body_size=7.7, align="left"
    )
    draw_box(
        ax, 0.690, 0.384, 0.282, 0.112,
        "n-gram + LR (CPU 常驻 · 1.1 MB)",
        "• 随 Git 仓库直接入库，冷启动零下载\n"
        "• FNV-1a 26 万维哈希查表，< 1 ms 响应\n"
        "• 与 DistilBERT 均叠加前端 5 类标红\n"
        "• 匿名访客也可无限次免费核查文本",
        fc="#ECFDF5", ec="#10B981", title_color="#065F46", title_size=8.8, body_size=7.7, align="left"
    )
    draw_box(
        ax, 0.690, 0.268, 0.282, 0.102,
        "EasyOCR 引擎懒加载缓存",
        "• 首次用到截图 OCR 才加载 EasyOCR\n"
        "• _clean_ocr_lines() 过滤 5 类 UI 壳\n"
        "• 与 VLM/DistilBERT 共享进程级 _CACHE",
        fc="#F0FDF4", ec="#22C55E", title_color="#166534", title_size=8.8, body_size=7.7, align="left"
    )

    # Row 3: Bootstrap & Multi-Channel Delivery
    draw_box(
        ax, 0.014, 0.022, 0.972, 0.216,
        "四、双源零冷启动权重引导、后台预热与三端交付体系（[部署改动4 & 5]）",
        fc="#FFFFFF", ec="#94A3B8", lw=1.4, header_bar=True, header_fc="#334155", title_size=10.4, align="left"
    )
    draw_box(
        ax, 0.030, 0.036, 0.304, 0.146,
        "双源自动权重引导 (bootstrap_checkpoints)",
        "• Priority 1：HF Model Hub 公开仓\n"
        "  brightml/checkwithus-checkpoints\n"
        "• Priority 2：GitHub Release v1.0-artifacts\n"
        "  自动流式下载解压，支持免 Token 拉取\n"
        "• 容错降级：权重缺失时仍可用 Zero-shot",
        fc="#F8FAFC", ec="#475569", title_color="#0F172A", title_size=8.8, body_size=7.7, align="left"
    )
    draw_box(
        ax, 0.351, 0.036, 0.298, 0.146,
        "后台守护线程预热 + 零导入期 CUDA",
        "• 导入阶段严禁触碰 CUDA（ZeroGPU 规范）\n"
        "• 启动后即起 daemon 线程后台执行\n"
        "  snapshot_download('Qwen2.5-VL-3B')\n"
        "• 提前落盘基座权重，显著缩短首位用户\n"
        "  首次点击「开始识别截图」的等待耗时",
        fc="#FFF7ED", ec="#F97316", title_color="#9A3412", title_size=8.8, body_size=7.7, align="left"
    )
    draw_box(
        ax, 0.666, 0.036, 0.304, 0.146,
        "三端统一交付（永久在线 + 兜底 + 本地）",
        "1) HF Space ZeroGPU（永久公开，已上线）：\n"
        "   huggingface.co/spaces/brightml/check-with-us\n"
        "2) Google Colab T4 72h 公网兜底：\n"
        "   notebooks/06_web_demo.ipynb (--share)\n"
        "3) 本地 3 步复现：download_release -> web/app.py",
        fc="#ECFDF5", ec="#059669", title_color="#065F46", title_size=8.8, body_size=7.7, align="left"
    )

    out = OUT_DIR / "arch_web_deployment.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved:", out)
    return out


def main() -> None:
    _setup_fonts()
    build_distilbert_diagram()
    build_qwen25vl_diagram()
    build_web_deployment_diagram()


if __name__ == "__main__":
    main()
