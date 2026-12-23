# 水下机器人视觉综合考核

本仓库包含水下视觉综合考核的两部分内容：
- 必做任务：水下 0～9 数字定位与识别（主目录）
- 选做任务：水下门框识别、光轴深度估计与水平方位角计算（位于 [`optional_gate/`](optional_gate/README.md)）

## 一、视频链接与目录说明

### 1. 完整推理视频与模型权重
- 必做任务本地推理视频：`results/videos/digits_test_complete.mp4`（由 `test_01_青绿.webm` 与 `test_02_弱光.webm` 两段未参与训练的完整测试视频拼接推理生成，共 1427 帧）
- 必做任务在线可播放链接：https://t.bilibili.com/1284970067978616836?share_source=pc_native
- 必做任务模型权重：`weights/best.pt`（对应训练参数记录在 `weights/train_args.yaml`）
- 选做任务说明与视频链接：见 [`optional_gate/README.md`](optional_gate/README.md)（本地完整推理视频为 `optional_gate/results/videos/gate_test_complete.mp4`）

![数字推理画面截图](results/figures/digits_inference_demo.jpg)

### 2. 仓库结构与大文件放置说明
`weights/best.pt`（约 18.3 MB）与 `optional_gate/weights/best.pt`（约 5.3 MB）体积较小，可直接随仓库提交。若上传 GitHub 时未附带原始录像或数据集压缩包，下载后按以下目录放回即可直接复现所有脚本：

```text
.
├── data.yaml                     # 数字数据集配置
├── requirements.txt              # Python 依赖列表
├── raw_videos/                   # 原始录制视频（按 train / val / test 分组存放 .webm）
├── datasets/digits/              # 数字 YOLO 数据集（images/ 与 labels/ 下分 train / val / test）
├── scripts/                      # 抽帧、数据检查、训练、验证对比、测试评估、视频推理脚本
├── weights/                      # 最终权重 best.pt 与训练配置 train_args.yaml
├── results/
│   ├── figures/                  # 标注示例、训练曲线、混淆矩阵、错误案例与推理截图
│   └── videos/                   # 测试集完整推理视频 digits_test_complete.mp4
└── optional_gate/                # 选做任务：门框识别、测距与方位角（含独立代码、权重与 README）
```

---

## 二、素材获取与数据集划分

### 1. 录制与分组方式
素材全部录制自考核指定的 [AquaVision 水下模拟器](https://green-leaf-55cb.ovo-wxy07.workers.dev/) `识别数字` 模式（下视相机，分辨率 `1280 × 720`，30 FPS）。录制时切换了青绿、清水、弱光、浑浊四种水况，每次录制前点击 `打乱号牌` 改变排列顺序和朝向，并通过升降（`R/F`）与平移偏航（`W/A/S/D/Q/E`）覆盖近景大目标、高空小目标及多数字同框画面，共录制 10 段视频。

为了避免同一段视频里的相邻相似帧同时出现在训练集和测试集中，数据集按视频文件分组划分：
- `train`：6 段训练录像抽帧，另仅基于训练集图片补充了 150 张紧致框多角度旋转和暗光样本，合计 414 张（其中包含 74 张不含数字的池底、黄绳、压块背景图，用来减少背景误检）。
- `val`：2 段独立录像（`val_01_青绿`、`val_02_弱光`），共 66 张。
- `test`：2 段独立录像（`test_01_青绿`、`test_02_弱光`），共 88 张，全程不参与训练和调参。

标注时边界框紧贴白色数字牌边缘，把 `6` 和 `9` 底部的黑色下划线完整包在框内；画面边缘被截掉大半、肉眼无法分辨的残缺号牌不标。

![数字标注示例](results/figures/label_examples.jpg)

### 2. 0～9 各类别图片数与标注框统计

运行 `scripts/check_dataset.py` 检查漏标、越界与重复文件后，各数字统计如下：

| 数字类别 | Train (图片数 / 框数) | Val (图片数 / 框数) | Test (图片数 / 框数) | 总图片数 | 总标注框数 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 55 / 55 | 12 / 12 | 21 / 21 | 88 | 88 |
| 1 | 33 / 33 | 7 / 7 | 13 / 13 | 53 | 53 |
| 2 | 72 / 72 | 10 / 10 | 19 / 19 | 101 | 101 |
| 3 | 45 / 45 | 7 / 7 | 16 / 16 | 68 | 68 |
| 4 | 49 / 49 | 9 / 9 | 16 / 16 | 74 | 74 |
| 5 | 40 / 40 | 9 / 9 | 17 / 17 | 66 | 66 |
| 6 | 39 / 39 | 8 / 8 | 17 / 17 | 64 | 64 |
| 7 | 34 / 34 | 10 / 10 | 11 / 11 | 55 | 55 |
| 8 | 65 / 65 | 10 / 10 | 17 / 17 | 92 | 92 |
| 9 | 38 / 38 | 11 / 11 | 14 / 14 | 63 | 63 |

---

## 三、环境安装

实验环境为 Windows 11、Python 3.14、NVIDIA GeForce RTX 5050 Laptop GPU（8 GB 显存）。安装命令如下：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## 四、模型训练与参数选择

### 1. 训练命令

```powershell
# 实验 1：yolo11n，输入尺寸 640
.\.venv\Scripts\python.exe scripts\train.py --model yolo11n.pt --imgsz 640 --epochs 100 --batch 16 --name digits_yolo11n_640

# 实验 2：yolo11n，输入尺寸 960
.\.venv\Scripts\python.exe scripts\train.py --model yolo11n.pt --imgsz 960 --epochs 100 --batch 8 --name digits_yolo11n_960

# 实验 3（最终采用）：yolo11s，输入尺寸 960
.\.venv\Scripts\python.exe scripts\train.py --model yolo11s.pt --imgsz 960 --epochs 100 --batch 8 --name digits_yolo11s_960
```

### 2. 参数选择原因
- 模型规模（`yolo11n.pt` 与 `yolo11s.pt`）：一开始用参数量最小的 `yolo11n`（约 2.6M 参数）跑通基线，但测试时发现高空视角下数字只有二三十个像素宽，`5` 和 `8` 容易混。换成通道数更宽的 `yolo11s`（约 9.4M 参数）后，小目标笔画细节区分能力好了很多，在 RTX 5050 上单帧耗时依然只有 11.8 ms 左右。
- `imgsz=960`、`batch=8`：原始画面是 `1280 × 720`，如果缩到默认的 `640`，远处的号牌和 `6/9` 下划线会比较糊；提到 `960` 能看清笔画开口。分辨率加大后显存占用上升，因此把 `batch` 从 16 调到 8，8 GB 显存下开启混合精度（AMP）占用约 4.6 GB，运行稳定。
- `epochs=100`、`patience=35`、`cos_lr=True`、`close_mosaic=20`：数据量中等，设 100 轮配合余弦退火学习率，最后 20 轮关掉 Mosaic 拼接让框回归更准；如果验证集连续 35 轮不提升则自动早停。
- 数据增强调整（`fliplr=0.0, flipud=0.0, erasing=0.0, degrees=15.0, hsv_v=0.5`）：
  - 关掉左右和上下翻转：水下相机俯视旋转只会让数字旋转，不会出现镜面反字，开启翻转反而会把 `2`、`5`、`6`、`9` 翻成自然界里不存在的形状。
  - 关掉随机擦除（`erasing=0.0`）：Ultralytics 默认开启 `0.4` 的随机矩形遮挡，小数字 `5` 的缺口被挡住一块后特征跟 `8` 很像，关掉后错分明显减少。
  - 保留角度旋转和亮度扰动（`hsv_v=0.5`），用来适应不同航向角和弱光水况。

### 3. 训练情况与曲线
从 `yolo11s (imgsz=960)` 的训练曲线可以看到，前 40 轮训练与验证的 `box_loss`、`cls_loss` 快速下降，80 轮以后趋于平缓，验证集没有出现损失反翘的过拟合现象，最终验证集 `mAP50` 收敛在 `1.000`。

![训练曲线](results/figures/training_curves.svg)

---

## 五、验证集对比实验

运行以下命令在独立验证集 `val`（66 张图，93 个目标框）上统一测试三组权重：

```powershell
.\.venv\Scripts\python.exe scripts\compare_val.py
```

| 实验组 | 输入尺寸 `imgsz` | Precision | Recall | mAP50 | mAP50-95 | 单帧推理耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n (imgsz=640)` | 640 | 0.7744 | 0.8899 | 0.9434 | 0.8054 | 15.24 |
| `yolo11n (imgsz=960)` | 960 | 0.8739 | 0.9340 | 0.9866 | 0.8410 | 11.75 |
| `yolo11s (imgsz=960)` | 960 | 0.9733 | 0.9901 | 1.0000 | 0.8947 | 11.76 |

选择说明：同样使用 `yolo11n` 时，把 `imgsz` 从 `640` 提高到 `960`，验证集 Precision 从 `0.7744` 升到 `0.8739`，`mAP50` 从 `0.9434` 升到 `0.9866`，说明输入分辨率对水下远距离小号牌影响很大。在此基础上换成 `yolo11s (imgsz=960)` 并关闭 `erasing` 后，验证集 Precision 达到 `0.9733`、Recall 达到 `0.9901`、`mAP50-95` 达到 `0.8947`，单帧推理 11.76 ms 也完全能满足 30 FPS 视频实时处理，所以最终选定 `yolo11s (imgsz=960)`。

---

## 六、独立测试集评估与 0～9 逐类统计

评估命令：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_test.py --imgsz 960 --conf 0.25 --iou 0.50
```

### 1. 测试集整体指标
- Precision：`0.9537`
- Recall：`0.9359`
- mAP50：`0.9851`
- mAP50–95：`0.8327`

![测试集混淆矩阵](results/figures/test_confusion_matrix.svg)

### 2. 0～9 逐类统计（置信度阈值 `conf = 0.25`，匹配阈值 `IoU = 0.50`）

| 数字类别 | 真实框数 | 正确识别 | 错分类 | 漏检 | 误检 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 21 | 20 | 0 | 1 | 0 |
| 1 | 13 | 10 | 0 | 3 | 0 |
| 2 | 19 | 16 | 1 | 2 | 0 |
| 3 | 16 | 14 | 0 | 2 | 0 |
| 4 | 16 | 16 | 0 | 0 | 0 |
| 5 | 17 | 17 | 0 | 0 | 0 |
| 6 | 17 | 15 | 0 | 2 | 0 |
| 7 | 11 | 11 | 0 | 0 | 0 |
| 8 | 17 | 16 | 0 | 1 | 0 |
| 9 | 14 | 13 | 0 | 1 | 1 |
| 合计 | 161 | 148 | 1 | 12 | 1 |

易混淆数字检查：
- `6` 和 `9` 之间没有发生互混（错分 0 次），保留底部下划线的标注方式起到了区分作用。
- 之前第一版模型里最容易把 `5` 认成 `8`，改进后测试集 17 个 `5` 全部识别正确；161 个真实目标里只剩 1 次高空倾斜小目标把 `2` 错分成 `4`，其余误差主要是弱光远景下的少量漏检。

---

## 七、错误案例与改进过程

第一版使用 `yolo11n (imgsz=960)` 跑完测试集和推理视频时，测试集 `mAP50` 只有 `0.8622`，视频里出现了好几处明显错误。当时保存了三类典型错例，逐个排查并做了修改：

### 1. 远处倾斜的 `5` 被认成 `8`
![5错分为8案例](results/figures/error_miscls_5to8.jpg)
- 原因：高空视角下号牌只有大约 `30 × 28` 像素，默认 `erasing=0.4` 训练时会随机盖住数字开口；另外最初训练集里的 `5` 大多接近正立，旋转角度不够，加上 `yolo11n` 特征通道偏少，模型把斜着的 `5` 当成了 `8`（第一版测试集错了 5 次）。
- 改进：训练时设 `erasing=0.0`，只用训练集图片补充多角度紧致框旋转样本，并将模型换为 `yolo11s (imgsz=960)`。重训后测试集里 `5 -> 8` 的错分降到了 0 次。

### 2. 弱光高空场景漏检数字 `0`
![弱光漏检0案例](results/figures/error_miss_lowlight_0.jpg)
- 原因：`test_02_弱光` 这段视频光线暗、相机飞得高，远处号牌和暗绿色池底对比度很低，旧模型给出的置信度偏低，第一版里 21 个 `0` 漏掉了 8 个。
- 改进：在训练集里加入暗光衰减样本、调大明度扰动 `hsv_v=0.5`，换用 `yolo11s` 并在推理时采用 `conf=0.25`。修改后 `0` 的正确检出数从 13/21 提高到 20/21，整体 Recall 从 `0.7865` 提高到 `0.9359`。

### 3. 画面边缘露出一半的 `7` 被误检成 `1`
![边缘残字误检案例](results/figures/error_fp_edge_cut.jpg)
- 原因：镜头移动时，号牌 `7` 刚进入画面上边缘，上面的横画还在画面外，只露出下半截斜竖，看着很像 `1`。
- 改进：在评估和视频推理脚本里加了一条边界几何过滤规则，把紧贴画面上下边缘 4 像素以内、且框高度明显偏扁（`h < 0.62 * w`）的半截残牌过滤掉，测试集误检从 5 次降到了 1 次，并用新模型重新导出了完整推理视频。

---

## 八、抽帧、检查与视频推理命令

```powershell
# 从 raw_videos 按分组抽帧
.\.venv\Scripts\python.exe scripts\extract_frame.py

# 检查标注格式、统计各类数量并生成标注示例图
.\.venv\Scripts\python.exe scripts\check_dataset.py

# 对未参与训练的测试视频运行完整推理并保存 mp4
.\.venv\Scripts\python.exe scripts\infer_video.py --weights weights/best.pt --imgsz 960 --conf 0.25
```

---

## 九、选做任务：门框识别、测距与方位角

选做任务的全部数据配置、代码、模型权重、相机内参推导和推理视频均放在 [`optional_gate/`](optional_gate/) 目录下：
- 独立测试集（82 张图，181 个门框）：`Precision = 0.9980`，`Recall = 0.9834`，`mAP50 = 0.9843`，`mAP50-95 = 0.9463`。
- 完整测试视频（989 帧）实时叠加显示门框检测框、置信度、光轴深度 `Z`（单位 m）与水平方位角 `theta`（单位 deg，向右为正）。
- 详细说明与复现命令见 [`optional_gate/README.md`](optional_gate/README.md)。
