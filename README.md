# ComfyUI-TextRestore

A ComfyUI custom node that transfers the original print — text, logos, product labels — back onto a
redrawn image, and matches the new lighting and colour. Only the ink layer is composited, with an
alpha mask estimated from the image pair, rather than pasting a rectangular patch; no visible
rectangle or grey halo appears around the lettering.

The node depends only on the `torch` and `opencv` already bundled with ComfyUI, and reuses an
existing `big-lama.pt`. The two input images may differ in size or aspect ratio: alignment is solved
internally with ECC affine registration.

重绘（img2img、inpaint、放大重绘）之后，把原图中的文字、logo、瓶身印刷贴回重绘图，并自动匹配
重绘带来的光影与颜色变化。节点只合成文字墨迹层，不合成矩形区域，因此不会出现补丁状色块或
文字周围的灰边。

全流程仅使用 ComfyUI 自带的 `torch` 与 `opencv`，并复用已有的 `big-lama.pt`。原图与重绘图
尺寸可以不同，节点内部通过 ECC 求解仿射变换完成对齐。

---

## 安装

将 `ComfyUI-TextRestore` 目录放入 ComfyUI 的 `custom_nodes`：

```
ComfyUI/custom_nodes/ComfyUI-TextRestore
```

重启 ComfyUI，节点位于 `TextRestore → Text Restore`。

节点会自动扫描 `models/lama/` 与 `models/inpaint/` 下的全部 `*.pt` 文件作为去字模型。若已有
`models/lama/big-lama.pt`，可直接选用，无需额外下载。

---

## 使用方法

节点接收三路图像输入：

| 输入 | 说明 |
|---|---|
| `original` | 含有正确文字的原图 |
| `redrawn` | 重绘后的图像，文字区域已失真 |
| `mask` | 在 `redrawn` 上绘制的遮罩，粗框住待修复区域即可 |

遮罩不需要精确勾勒字形，边缘外扩由参数 `mask_expand` 负责。两张输入图像的尺寸与长宽比可以
不一致，无需预先缩放对齐。

输出接预览或保存节点即可。若同时使用放大模型，其位置取决于两张图的分辨率关系，详见
「分辨率与放大顺序」一节。

---

## 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `lama_model` | big-lama.pt | 去字模型 |
| `mask_expand` | 4 | 遮罩外扩像素数，建议不超过 10，过大会侵入文字周围合法的暗部与高光 |
| `mask_feather` | 2 | 遮罩羽化半径 |
| `relight` | tone | 光照匹配方式，见下表 |
| `color_strength` | 0.25 | 色彩偏移的保留比例；亮度偏移始终全量应用。两张图白平衡不同时调低该值 |
| `alpha_gain` | 0.0 | 将 α 推向 0/1，使实心色块被替换而非混合。图案与彩色 logo 建议 0.3–0.5，纯文字保持 0 |
| `align` | true | ECC 对齐；关闭后退化为等比缩放，不建议 |
| `speck_clean` | false | 移除粘在笔画边缘的灰尘点。因小标点与灰尘在像素层面形状相同，开启可能误删标点，默认关闭 |
| `device` | auto | 推理设备 |

`relight` 的取值：

| 取值 | 适用场景 |
|---|---|
| `tone` | 拟合 O→R 的逐通道色调曲线。适用于调色、去灰类精修（默认） |
| `exact` | 逐像素底板比值。适用于光照整体改变的情况 |
| `ratio` | 低频比值，结果更平滑，但可能残留极淡光晕 |
| `global` | 全图统一增益 |
| `off` | 不做光照校正 |

---

## 输出与验收

| 输出 | 说明 |
|---|---|
| `image` | 合成结果 |
| `alpha` | 解算出的文字透明度，可直接接预览用于验收 |
| `plate` | 重绘图去除文字后的底板 |

验收时可将 `alpha` 接入预览。正常情况下字形应为实心、边缘干净，遮罩范围内的原图噪点不应被
判定为文字；若出现噪点被识别的情况，可适当增大 `mask_expand`。

节点在以下几种情况会向控制台输出提示，但不中断执行：

| 情况 | 提示 |
|---|---|
| 遮罩为空 | 原样返回重绘图 |
| 遮罩覆盖率超过 60% | 提示输出将由底板主导，建议收缩遮罩 |
| 原图与重绘图在遮罩内几乎一致 | 提示输入接反，节点是将原图的印刷贴到重绘图上 |
| ECC 配准失败 | 回退为等比缩放，并提示两张图可能不是同一画面 |

---

## 工作原理

记 O 为原图，R 为重绘图，M 为遮罩，B 为去除文字后的底板。

1. **对齐**：将 O 与 R 缩放至长边不超过 1024，在归一化灰度图上运行
   `cv2.findTransformECC(MOTION_AFFINE)`，遮罩内的失真区域不参与计算。实测对齐残差约
   0.2 像素。随后按比例还原变换矩阵，仅对 O 执行一次重采样。

2. **双底板**：分别计算 `B_R = LaMa(R, M)` 与 `B_O = LaMa(O, M)`。LaMa 仅在遮罩外扩后的
   区域内推理，以控制显存占用。

3. **解算墨层**：令 `D = O − B_O`，`α = guided_filter(clip(|D| / τ))`，`F = B_O + D / α`。
   该步骤将文字墨迹与文字下方的表面分离，是避免矩形色块的根本原因。`τ` 取遮罩内 `|D|` 的
   95 分位数，且不低于环带噪声的 6 倍，使原图噪点不会被识别为文字。

4. **光照匹配**：`K = B_R / B_O` 为两块底板逐像素、逐通道的比值；`tone` 模式则拟合 O 到 R
   的逐通道色调曲线。由于两块底板均已不含文字，α 趋近 0 处的合成结果会平滑收敛到 `B_R`，
   因此不会产生光晕或色块。比值中的色彩分量按 `color_strength` 衰减，避免两张图白平衡不同
   时将接近白色的文字染色。

5. **合成**：`out = B_R·(1−α) + α·K·F`，全程在线性光空间完成。在 sRGB 空间直接做加减与
   均值是色偏的主要来源。

---

## 分辨率与放大顺序

修复结果的清晰度上限等于两张输入图像中较低的那个分辨率，因此合成应放在分辨率较低的一侧
进行。

| 原图 | 重绘图 | 合成位置 | 原因 |
|---|---|---|---|
| 4320 | 683 | 先放大，再合成 | 上限受重绘图限制，直接在它上面合成会损失原图信息 |
| 1024 | 1440 | 先合成，再放大 | 上限受原图限制，放大不会产生新信息，且可节省显存与时间 |

需要注意，放大器不应为扩散类模型。合成后的像素若再经过 denoise 大于 0.3 的放大流程，模型会
将其视为噪声抹除或重新生成，导致修复失效。传统放大器（ESRGAN、LANCZOS 等）可以安全使用。

---

## 已知限制

- 重绘改变了文字下方的物体（遮挡、更换瓶型等）时，贴回结果会穿帮，属于物理上无解的情况。
- 连续纹理（布料印花、木纹、渐变网点）跨遮挡区域无法衔接，需 PatchMatch 类方法，本节点不提供。
- 曲面物体（圆柱瓶身等）偏离画面中心的位置会因仿射变换的局限而产生错位。
- 发光字、霓虹、浮雕及玻璃反光上的文字，比值式光照校正会偏；可改用 `relight=off` 后手工调整。
- 超大图像（如 4320×6480）在解算墨层与合成阶段为整图 float32 运算，峰值内存约 2 GB；内存
  不足时可将 `device` 设为 `cpu`，速度会显著下降。
- 本节点仅处理「已有印刷的贴回」，替换文案或更换字体需使用扩散模型重绘。

---

## 许可

MIT License，详见 [LICENSE](LICENSE)。
