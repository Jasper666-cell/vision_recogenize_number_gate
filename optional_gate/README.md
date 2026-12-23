# 选做任务：水下门框识别、测距与水平方位角估计

本目录存放选做任务的全部代码、数据配置、训练权重、评估图表与完整推理视频。

## 一、推理视频与模型权重

- 本地完整推理视频：`optional_gate/results/videos/gate_test_complete.mp4`（由 `test_01_green.webm` 与 `test_02_clear.webm` 两段未参与训练的完整测试录像逐帧推理合并生成，共 989 帧）
- 在线可播放视频链接：https://t.bilibili.com/1284968697902923780?share_source=pc_native
- 模型权重：`optional_gate/weights/best.pt`（训练超参数记录在 `optional_gate/weights/train_args.yaml`）

![门框测距与方位角推理截图](results/figures/gate_inference_demo.jpg)

---

## 二、数据采集、标注范围与分组划分

在 [AquaVision 水下模拟器](https://green-leaf-55cb.ovo-wxy07.workers.dev/) 切换到 `识别门`（前视相机，分辨率 `1280 × 720`，30 FPS），分别在青绿、清水、弱光、浑浊四种水况下控制机器人以不同距离、高度和左右偏角接近或穿过门框，共录制 8 段视频。

与必做任务一致，数据集按视频来源分组划分，同一段视频只进入一个集合：
- `train`：4 段视频（`train_01_green`、`train_02_clear`、`train_03_lowlight`、`train_04_turbid`），共 170 张图（含 14 张无门框背景图），305 个门框标注框。
- `val`：2 段视频（`val_01_green`、`val_02_lowlight`），共 66 张图，156 个门框标注框。
- `test`：2 段视频（`test_01_green`、`test_02_clear`），共 82 张图，181 个门框标注框。

标注约定：模拟器中的门框由上方 `1.5 m × 1.2 m` 的红色矩形框和底部的白色支撑腿组成。题目给出的物理尺寸（宽 `1.5 m`、高 `1.2 m`）对应红色门框本体，因此标注时统一只框选四根红管围成的矩形外框，不包含底部白色支腿，这样检测框的像素宽高 `w`、`h` 才能直接对应 `1.5 m` 和 `1.2 m`。

![门框标注示例](results/figures/gate_label_examples.jpg)

---

## 三、相机内参来源、测距公式与近似假设

### 1. 相机内参来源
模拟器前视相机输出画面尺寸为 $W_{\text{img}} \times H_{\text{img}} = 1280 \times 720$，无镜头畸变，相机光心（主点）位于图像中心：

$$c_x = 640.0\text{ px}, \qquad c_y = 360.0\text{ px}$$

从模拟器前端 `PerspectiveCamera` 的投影设置可知，前视相机水平视场角为 $\text{HFOV} = 80^\circ$（宽高比 $16:9$，正方形像素 $f_x = f_y$）。由此可算出像素焦距：

$$f_x = f_y = \frac{W_{\text{img}} / 2}{\tan(\text{HFOV} / 2)} = \frac{640}{\tan 40^\circ} \approx 762.72\text{ px}$$

### 2. 光轴深度估计与近似假设
已知门框实际宽度 $W = 1.5\text{ m}$、实际高度 $H = 1.2\text{ m}$，检测框在图像中的像素宽度为 $w = x_2 - x_1$，像素高度为 $h = y_2 - y_1$。在门框平面近似与相机光轴垂直（正对相机）的针孔相机模型下，光轴深度 $Z$ 可由宽度或高度估计：

$$Z_w = \frac{f_x \times 1.5}{w}, \qquad Z_h = \frac{f_y \times 1.2}{h}$$

实际水下航行中存在两类常见偏差，推理脚本 `scripts/infer_video.py` 做了对应处理：
1. 水平偏航引起的透视缩短：当相机与门框存在水平偏角 $\psi$ 时，门框在图像里的表观像素宽度会近似按 $\cos\psi$ 变窄，直接用 $Z_w$ 会使估计距离偏大；而前视相机基本保持水平（俯仰与横滚角接近 $0^\circ$），竖直杆的像素高度 $h$ 受水平偏角影响较小。
2. 画面边缘截断：当机器人离门框很近或门框位于视野边缘时，框可能贴近图像左右边界或上下边界，被截断方向的像素尺寸偏小。

因此代码里按框的几何状态分段取值：
- 门框未触及画面边界且宽高比接近正对（$0.95 \le w/h \le 1.45$）时，取 $Z = \frac{1}{2}(Z_w + Z_h)$ 降低单方向框抖动；
- 门框出现明显水平偏斜（$w/h < 0.95$）或触及左右边界时，采用竖直高度计算 $Z = f_y \times 1.2 / h$；
- 门框近距离触及上下边界但左右完整时，采用水平宽度计算 $Z = f_x \times 1.5 / w$。

### 3. 水平方位角计算
记门框检测框中心横坐标为 $u = \frac{x_1 + x_2}{2}$，门框中心相对相机光轴的水平方位角 $\theta$（向右为正，单位为度）为：

$$\theta = \arctan\left(\frac{u - c_x}{f_x}\right) \times \frac{180^\circ}{\pi}$$

当门框中心在画面中线（$u = 640$）右侧时 $\theta > 0^\circ$，在左侧时 $\theta < 0^\circ$。在两段完整测试视频中，测得的深度范围为 `1.19 m ～ 6.80 m`，水平方位角范围为 `-38.2° ～ +39.4°`，与水池尺度和相机 $80^\circ$ 水平视场角相符。

---

## 四、模型训练与独立测试集评估

门框只有单一类别且特征明显，选用轻量的 `yolo11n.pt`，输入尺寸 `imgsz=640`、`batch=16`、`epochs=80`，门框左右对称因此开启水平翻转 `fliplr=0.5`，关闭上下翻转 `flipud=0.0` 与随机擦除 `erasing=0.0`。

### 1. 训练曲线
80 轮训练耗时约 4.5 分钟，验证集 `mAP50` 达到 `0.998`，`mAP50-95` 达到 `0.969`，单帧推理耗时约 `2.0 ms`。

![门框训练曲线](results/figures/gate_training_curves.svg)

### 2. 独立测试集指标
在独立测试集 `test`（82 张图片，共 181 个门框）上的评估结果如下：
- Precision：`0.9980`
- Recall：`0.9834`
- mAP50：`0.9843`
- mAP50–95：`0.9463`
- 按 `conf = 0.35`、`IoU = 0.50` 逐框匹配统计：真实门框 `181` 个，正确检出 `178` 个，漏检 `3` 个，误检 `5` 个（画面中的红色浮球与红色立柱均未造成误检）。

![门框测试集混淆矩阵](results/figures/test_confusion_matrix.svg)

---

## 五、复现命令

在仓库根目录下运行（虚拟环境与必做任务共用 `.venv`）：

```powershell
# 数据集检查与标注示例生成
.\.venv\Scripts\python.exe optional_gate\scripts\check_dataset.py

# 训练门框检测模型
.\.venv\Scripts\python.exe optional_gate\scripts\train.py --model yolo11n.pt --imgsz 640 --epochs 80 --batch 16 --name gates_yolo11n_640

# 独立测试集评估
.\.venv\Scripts\python.exe optional_gate\scripts\evaluate_test.py --imgsz 640 --conf 0.35 --iou 0.50

# 生成带检测框、置信度、深度 Z 与水平角度 theta 的完整推理视频
.\.venv\Scripts\python.exe optional_gate\scripts\infer_video.py --weights optional_gate/weights/best.pt --imgsz 640 --conf 0.35
```
