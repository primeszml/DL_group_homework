# `src/data/` — 防泄漏数据拉取、确定性短信截图渲染与 VLM 监督数据构造

本目录负责全流程数据构建，核心解决三个问题：**① 官方防泄漏文本对齐**、**② 零视觉泄漏的确定性手机截图批量渲染**、**③ 零幻觉的 VLM 精简短语监督目标构造（v1 → v2 核心改造）**。

---

## 一、 官方数据拉取与稳定主键对齐（[`download_data.py`](download_data.py)）

- 拉取上游 [builtbyd3v/checkwithus/ml/data](https://github.com/builtbyd3v/checkwithus/tree/main/ml/data) 的 4 份划分并统一清洗列类型（`text`、`label ∈ {"scam", "legit"}`、`scam_type`）：
  - `train.csv`：**7,608 条**（真实样本 + 合成扩充，仅用于模型训练）
  - `val.csv`：**854 条**（100% 真实英文短信，用于阈值标定、温度缩放与 VLM 早停选优）
  - `test.csv`：**884 条**（100% 真实英文短信，单次盲测，全程不参与任何调参）
  - `probe.csv`：**85 条**（独立合成探针集）
- 为每条样本在首列写入确定性主键 `sample_id`（`{split}_{i:05d}`，如 `test_00105`），确保原始文本、渲染截图、OCR 文本、各模型逐条预测与误差归因 100% 精确一一对应。

---

## 二、 确定性防视觉泄漏截图渲染管线（[`render_screenshots.py`](render_screenshots.py)）

由于原开源仓库仅提供纯文本，本项目编写了基于 Pillow 的高保真手机短信截图渲染器，批量生成全部 `9,346` 张图片（7,608 + 854 + 884），遵循三大工程原则：

1. **100% 跨成员像素级确定性（`_deterministic_rng`）**：
   - 使用 `SHA-256(f"{seed}:{sample_id}")` 的前 64 位作为独立随机种子，任意机器运行都会生成完全一致的视觉样式与 884 张统一测试截图。
2. **严格防视觉元数据泄漏（Label-Independent Sampling）**：
   - **UI 主题**（`ios_light` 浅灰气泡、`ios_dark` 深色黑底白字、`android_light` 浅蓝气泡）、**顶部时钟**（`08:00～21:59`）与**虚拟发件号**（美国号码 `+1 (xxx) xxx-xxxx` / 英国手机号 `+44 7xxx xxxxxx` / 5 位短码 `22000～98999`）**完全独立于真实标签 `label` 随机采样**，杜绝 VLM 通过背景色、时间或号码格式走捷径作弊。
3. **动态画布与字符级 URL 折行（零截断）**：
   - 固定手机宽度 `440 px`、正文 `18 px`（行高 `1.42×`）、最小高度 `260 px`；`_wrap_text()` 对超过气泡宽度的长钓鱼 URL 执行字符级折行并动态撑高画布，确保无任何字符截断或溢出；同时完整渲染顶部 `5G 92%` 状态栏、头像圆标、`Text Message · SMS` 与底部输入框，真实复现 OCR 面临的 UI 壳干扰。

---

## 三、 VLM 监督数据构造与 v1 → v2 核心改造（[`build_vlm_dataset.py`](build_vlm_dataset.py)）

本脚本将每张截图映射为一条指令微调 JSONL 记录，核心字段为：
```json
{
  "sample_id": "test_00010",
  "image_path": ".../data/images/test/test_00010.png",
  "label": "scam",
  "evidence": "ANZ; please access; https://cancelrequest-anz.com/",
  "target_json": "{\"label\": \"scam\", \"evidence\": \"ANZ; please access; https://cancelrequest-anz.com/\"}"
}
```

### 1. 为什么做 v1 → v2 监督构造改造？
- **v1 初版问题**：早期 `extract_evidence_span()` 设置 `if len(clean) <= 160: return clean`，但 93.7% 的英文测试短信本身不超过 160 字符，导致 VLM 在微调后将整条短信原文全盘抄录（平均 ~115 字符），前端高亮失去聚焦效果且推理解码偏慢。
- **v2 精简高危短语重构**：彻底移除整句直通规则，设计**确定性原文子串抽取器**，将平均证据长度压缩至 **~30 字符**，且 **100% 保证每条短语均为原短信逐字子串（零幻觉、不编造任何词）**。

### 2. 五级优先级诈骗短语抽取规则（`_extract_scam_phrases`）
按欺诈诊断信息密度从高到低依次匹配正则并记录原文精确跨度 `(start, end, priority, fragment)`：

| 优先级 | 风险线索类别 | 典型命中示例 |
| :---: | :--- | :--- |
| **P1** | 钓鱼 URL / 仿冒域名 / 短链 | `https://tx.vc/r/2OXiY`、`cancelrequest-anz.com/` |
| **P2** | 涉案金额 / 币种 / 免费诱饵 | `£150`、`$6000 payouts`、`500 free texts` |
| **P3** | 紧迫威胁 / 账户冻结 / 法律处罚 | `Final Chance`、`fine`、`arrest`、`account suspended` |
| **P4** | 诱导交互动作 / 索取验证码 | `apply here`、`please access`、`Text YES to 85023`、`Call 0800345 9999` |
| **P5** | 冒充权威实体与高危诈骗场景词 | `ANZ`、`GOV.UK`、`HMRC`、`USPS`、`parcel`、`lottery` |

- **去重与限额策略**：重叠片段优先保留高优先级与更长匹配；严格按优先级顺序选取最多 **`max_phrases = 4`** 条、总长不超过 **`max_chars = 110`**（确保 P1 钓鱼链接与 P2 涉案金额绝不被丢弃），选定后再按原文出现位置排序并以 `; ` 拼接；若极端样本未命中显式正则，则回退至最高信息量短子句（最多 9 词 / 72 字符）。

### 3. 正常样本证据构造（`_extract_legit_phrases`）
- 优先命中良性通知特征（`LEGIT_PHRASE_PATTERNS`，如 `will never call`、`do not share code`、`order confirmed`、`appointment reminder`），最多取 2 条（≤ 64 字符）；
- 普通日常闲聊抽取首条实质短语并裁剪至 **最多 6 词 / 48 字符**（如 `Orh i tot u say she`），防止模型把正常短信训练成「整段复读机」。

---

## 四、 复现命令
```bash
python -m src.data.download_data
python -m src.data.render_screenshots --splits train val test
python -m src.data.build_vlm_dataset --splits train val test
```
