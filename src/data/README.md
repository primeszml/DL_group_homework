# `src/data/` — 数据拉取、确定性手机截图渲染与 VLM 监督数据构造

本目录负责全流程数据准备，核心解决三个问题：**① 公开短信数据对齐**、**② 防视觉泄漏的确定性手机截图批量渲染**、**③ V1 → V2 原图精简短语监督目标构造**。

---

## 一、 官方数据拉取与主键对齐（[`download_data.py`](download_data.py)）

- 拉取上游 [builtbyd3v/checkwithus/ml/data](https://github.com/builtbyd3v/checkwithus/tree/main/ml/data) 的 4 份划分并统一清洗列类型（`text`、`label ∈ {"scam", "legit"}`、`scam_type`）：
  - `train.csv`：**7,608 条**（公开短信 + 455 条合成扩充，仅用于模型训练）
  - `val.csv`：**854 条**（100% 真实短信，用于温度校准、阈值标定与 VLM 早停选优）
  - `test.csv`：**884 条**（100% 真实短信，单次盲测，全程不参与任何调参）
  - `probe.csv`：**85 条**（独立边界探测样本）
- 为每条样本在首列写入确定性主键 `sample_id`（`{split}_{i:05d}`，如 `test_00105`），确保原始文本、渲染截图、OCR 提取文本与全部模型预测逐条精确对齐。

---

## 二、 确定性防视觉泄漏截图渲染（[`render_screenshots.py`](render_screenshots.py)）

原开源仓库仅提供纯文本，本项目编写基于 Pillow 的手机短信截图渲染器，批量生成全部 `9,346` 张图片（7,608 + 854 + 884），遵循三项原则：

1. **跨设备像素级一致（`_deterministic_rng`）**：
   - 使用 `SHA-256(f"{seed}:{sample_id}")` 的前 64 位作为独立随机种子，不同机器重跑均得到完全一致的 884 张测试截图。
2. **严防视觉标签泄漏（独立于标签采样）**：
   - **界面主题**（`ios_light` 浅灰气泡、`ios_dark` 深色黑底白字、`android_light` 浅蓝气泡）、**顶部时钟**（`08:00～21:59`）与**虚拟发件号**（美国号码 `+1 (xxx) xxx-xxxx` / 英国手机号 `+44 7xxx xxxxxx` / 5 位短码 `22000～98999`）均**完全独立于真实标签 `label`** 随机采样，杜绝视觉外观作弊。
3. **动态画布与字符级网址折行（无截断）**：
   - 固定手机宽度 `440 px`、正文 `18 px`（行高 `1.42×`）、最小高度 `260 px`；`_wrap_text()` 对超过气泡宽度的长钓鱼网址做字符级换行并动态撑高画布，同时完整绘制顶部 `5G 92%` 状态栏、头像圆标、`Text Message · SMS` 与底部输入框。

---

## 三、 VLM 监督数据构造与 V1 → V2 迭代（[`build_vlm_dataset.py`](build_vlm_dataset.py)）

本脚本将每张截图映射为一条指令微调 JSONL 记录：
```json
{
  "sample_id": "test_00010",
  "image_path": ".../data/images/test/test_00010.png",
  "label": "scam",
  "evidence": "ANZ; please access; https://cancelrequest-anz.com/",
  "target_json": "{\"label\": \"scam\", \"evidence\": \"ANZ; please access; https://cancelrequest-anz.com/\"}"
}
```

### 1. 为什么从 V1 迭代到 V2？
- **V1 对照版痛点**：初版 `extract_evidence_span()` 对 `len <= 160` 字符的短信整句直通，但 93.7% 的短短信本身不超过 160 字符，导致微调后 VLM 习惯把整条短信完整复述（均长约 115 字符），老人抓不住重点且解码较慢。
- **V2 精简短语重构**：取消整句直通规则，改由确定性规则从原始短信中逐字截取 2～4 条高危短语（均长约 **30 字符**，全部逐字出自原图，不做大模型改写）。

### 2. 诈骗短语抽取顺序（`_extract_scam_phrases`）
按欺诈线索重要程度依次匹配原文精确跨度 `(start, end, priority, fragment)`：

| 顺序 | 风险线索类别 | 典型命中示例 |
| :---: | :--- | :--- |
| **1** | 钓鱼网址 / 仿冒域名 / 短链 | `https://tx.vc/r/2OXiY`、`cancelrequest-anz.com/` |
| **2** | 涉案金额 / 币种 / 免费诱饵 | `£150`、`$6000 payouts`、`500 free texts` |
| **3** | 紧迫威胁 / 账户冻结 / 法律处罚 | `Final Chance`、`fine`、`arrest`、`account suspended` |
| **4** | 诱导交互动作 / 索取验证码 | `apply here`、`please access`、`Text YES to 85023`、`Call 0800345 9999` |
| **5** | 冒充权威机构与高危场景词 | `ANZ`、`GOV.UK`、`HMRC`、`USPS`、`parcel`、`lottery` |

- **去重与限额**：重叠片段保留顺序更靠前且更长的匹配；最多选取 `max_phrases = 4` 条、总长不超过 `max_chars = 110` 字符，按原文出现顺序以 `; ` 拼接；若个别样本未命中规则，则回退至最高信息量短子句（最多 9 词 / 72 字符）。

### 3. 正常样本依据构造（`_extract_legit_phrases`）
- 优先命中良性通知提示（如 `will never call`、`do not share code`、`order confirmed`），最多取 2 条（≤ 64 字符）；
- 普通日常闲聊仅截取首条实质短语的前 **6 词 / 48 字符**（如 `Orh i tot u say she`），避免正常短信训成整句复读。

---

## 四、 复现命令
```bash
python -m src.data.download_data
python -m src.data.render_screenshots --splits train val test
python -m src.data.build_vlm_dataset --splits train val test
```
