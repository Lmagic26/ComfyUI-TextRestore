# ComfyUI-TextRestore

A ComfyUI node that puts the **original print back on top of a redrawn image** — text, logos, bottle labels —
and matches the new lighting and colour. It composites only the ink layer (with an estimated alpha),
never a rectangular patch, so you don't get a dirty rectangle or a grey halo around the letters.

Zero extra dependencies: uses the `torch` + `opencv` that already ship with ComfyUI, and reuses your existing
`big-lama.pt`. Works with any size difference between the two images (ECC affine alignment, ~0.2 px residual).

---

重绘（img2img / inpaint / 放大重绘）之后，把原图里的文字、logo、瓶身印刷"贴回去"，
并且自动匹配重绘带来的**光影与颜色变化**——只贴文字墨迹层，不贴矩形背景，
所以不会出现"一块脏补丁"或"字周围发灰的方块"。

零新依赖：只用 ComfyUI 自带的 `torch` + `opencv`，复用你已有的 `big-lama.pt`。

---

## 安装

把整个 `ComfyUI-TextRestore` 目录复制到：

```
ComfyUI/custom_nodes/ComfyUI-TextRestore
```

重启 ComfyUI，节点出现在 **TextRestore → Text Restore**。

权重：自动扫描 `models/lama/`、`models/inpaint/` 下的 `*.pt`。
你现有的 `models/lama/big-lama.pt` 直接可用，不用下载任何东西。

---

## 怎么接进你现在的图

```
[原图 O] ─────────────────────┐
                              ├─→ [Text Restore] ─→ [预览 / 保存]
[重绘结果 R] ─────────────────┤       ↑
[MASK（在 R 上画，粗框住文字）]┘       │
                                      │
                          [可选] 放大模型，放在哪一侧见下方"分辨率决策"
```

要点：

1. **遮罩画在重绘图上**，粗粗框住整块文字就行，不需要抠字形。外扩由 `mask_expand` 负责。
2. **不需要把两张图缩到同一尺寸**。节点内部用 ECC 估计仿射变换，自动把原图对齐到重绘图上，
   4320 宽 vs 683 宽的 6 倍差也能稳。
3. **放大放在哪一侧，取决于两张图谁分辨率低**，见下一节。

---

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `original` | — | 原图，带正确文字 |
| `redrawn` | — | 重绘图，文字已乱 |
| `mask` | — | 画在 redrawn 上的遮罩 |
| `lama_model` | big-lama.pt | 去字模型 |
| `mask_expand` | 4 | 遮罩外扩像素。**别设 10 以上**，会吞掉文字外合法的暗部/高光 |
| `mask_feather` | 2 | 遮罩羽化 |
| `relight` | tone | `tone`=拟合 O→R 的逐通道色调曲线（默认，适合调色/去灰类精修）/ `exact`=逐像素底板比值（适合换光）/ `ratio`=低频比值（更平滑，会有极淡光环）/ `global`=全图增益 / `off`=不校正 |
| `color_strength` | 0.25 | 只保留多少**色彩**偏移（亮度偏移始终全量）。两张图白平衡不同时调小，避免白字发绿/发蓝 |
| `alpha_gain` | 0.0 | 把 α 往 0/1 推，让实心色块被"替换"而不是"混合"。**图案 / 彩色 logo 建议 0.3–0.5**；纯文字保持 0，否则边缘会变硬 |
| `align` | true | ECC 对齐，关掉就退化成等比缩放（不推荐） |
| `speck_clean` | false | 尝试去掉原图里粘在字边的灰尘点。**默认关**：实测"净含量:30ml"里冒号的两点（3×3、3×4）和灰尘在像素上完全同形，开启会一并删掉标点。只有在确认画面里没有小标点、且灰尘确实碍眼时才开 |
| `device` | auto | |

输出：`image`（合成图）、`alpha`（解出来的文字透明度，可直接接预览看质量）、`plate`（重绘图的干净底板）。

**验收方法**：把 `alpha` 接到预览。字形应该是实心白、边缘干净、周围噪点没有被识别成字。
如果 alpha 里出现了原图的脏点/噪点，调大 `mask_expand` 或换更大的 `relight` 前的降噪。

### 内置护栏

下面几种情况会在 ComfyUI 控制台打印提示（不中断执行）：

| 情况 | 提示内容 |
|---|---|
| 遮罩是空的 | `mask is empty -> returning the redrawn image unchanged` |
| 遮罩覆盖 > 60% | 输出会被底板主导，建议把遮罩收到印刷区 |
| 原图与重绘图在遮罩内几乎相同 | 接错线了（节点是把**原图**的印刷贴到**重绘图**上） |
| ECC 配准失败 | 回退到等比缩放，并提示两张图可能不是同一张画面 |

---

## 算法（为什么这样能做对）

记 `O`=原图，`R`=重绘图，`M`=遮罩，`B`=去字后的底板。

1. **对齐**：把 O 和 R 都缩到 ≤1024，在归一化灰度上跑 `cv2.findTransformECC(MOTION_AFFINE)`，
   遮罩区（乱码区）不参与。实测残差 0.2px。再按比例放大矩阵，只对 O 做一次重采样。
   （踩过的坑：用梯度幅值做 ECC 会崩；用 `MOTION_EUCLIDEAN` 拟合不了重绘带来的 5% 缩放漂移。）
2. **双底板**：`B_R = LaMa(R, M)`，`B_O = LaMa(O, M)`。LaMa 只跑遮罩外扩区域，省显存。
3. **解墨层**：`D = O - B_O`，`α = guided_filter(clip(|D|/τ))`，`F = B_O + D/α`。
   这一步把"文字墨迹"和"文字底下的表面"分离开——这是不产生方块的根因。
   `τ` 用遮罩内 |D| 的 95 分位、并至少高于环带噪声 6 倍，所以原图的噪点不会被当成字。
4. **打光**：`K = B_R / B_O`（两块底板逐像素、逐通道之比）。因为两块底板都已经没有字，
   `K·B_O ≡ B_R`，所以 α→0 的地方合成结果严丝合缝地落回 `B_R`，**数学上不可能出现光环或方块**。
   （踩过的坑：用低频平滑比值 `ratio` 时没有这个恒等式，每个字周围会留一圈 `α·(K·B_O − B_R)` 的淡影。）
   逐像素比值的色彩部分按 `color_strength` 衰减：两张图白平衡不同时，全量搬会把近白的字染成绿色。
5. **合成**：`out = B_R·(1-α) + α·K·F`，全部在**线性光**下做。在 sRGB 里做加减和均值是色偏的主要来源。

---

## 分辨率决策：放大放在哪一侧

**规则：修复的清晰度上限 = min(原图分辨率, 重绘图分辨率)。谁小，就在谁那一层做合成。**

| 原图 | 重绘图 | 合成位置 | 原因 |
|---|---|---|---|
| 4320 | 683 | **先放大，再合成** | 上限被重绘图锁死在 683，直接在它上面贴等于扔掉 6 倍信息 |
| 1024 | 1440 | **先合成，再放大** | 上限是原图的 1024，放大不产生新信息；在 1024 上做还省显存和时间 |

第二条来自实测：小分辨率原图先迁移、再用传统放大器放大，效果明显好于反过来。

⚠️ 一个前提：**放大器不能是扩散类**。合成完的像素如果再经过 denoise > 0.3 的放大（SUPIR、SeedVR、
带重绘的 latent upscale），模型会把它当噪声抹掉或者重新幻觉一遍字形，等于白做。
传统放大（ESRGAN、4x-UltraSharp、LANCZOS）安全，字只会越放越硬。

规则一句话：**没有任何扩散 pass 可以从合成后的文字上过。**

---

## 实测

**真实样例**（原图 1024x1376 干净版 + 重绘 1440x1920，中文"紫米玻色因精华液 / 净含量:30ml"乱码，英文完好）：

- ECC 把 1.4 倍尺寸差、轻微位移的重绘对齐到原图，残差肉眼不可见；
- 输出中文笔画与原图一致，整图看没有方框、没有色带（`real_final_overview.png` / `real_final_100.png`）；
- 遮罩自动检测 bbox 覆盖 1.6% 面积即可。

**合成方式对照**（1200x1000 合成图，`bg_diff` 越小越不脏，`ink` 越大字越实）：

| 做法 | bg_diff | ink |
|---|---|---|
| 矩形整块贴回（现状 A） | 0.0156 | 0.365 |
| 高频叠加（≈ 图像细节迁移，现状 B） | 0.0076 | 0.184 |
| 本节点 | **0.0065** | **0.374** |

---

## 已知限制

- 重绘**改变了文字底下的物体**（比如加了遮挡、换了瓶型）时，贴回会穿帮，这是物理上无解的。
- 连续纹理（布料印花、木纹、渐变网点）跨遮挡区接不上，需要 PatchMatch，本节点不做。
- 发光字/霓虹/浮雕/玻璃上的反光字，比值打光会偏；可以试 `relight=off` 后手工调，或者把 `mask_expand` 调大让底板多留一点。
- 4320x6480 这类超大图：LaMa 只跑遮罩外扩区，但解墨层与合成目前是整图 float32，
  峰值约 2GB。显存/内存不够时把 `device` 设成 `cpu`（很慢）。
- 只处理"贴回已有文字"。要换文案/换字体请用扩散模型重绘，这个节点管的是"别把已有的字弄坏"。
