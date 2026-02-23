# 天气图像分类与可视化系统 (Weather Image Classification System)

基于 **PaddlePaddle** 深度学习框架构建的天气图像分类项目。本项目集成了**数据分析**、**模型训练**（支持 ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny）、**模型评估**、**批量预测**以及**Web 可视化演示**（含 Grad-CAM 热力图）全流程功能。

---

## 📂 项目结构

```
project/
├── main.py                 # 项目主入口，控制各功能模块的运行
├── config.py               # 全局配置文件（参数、路径、模型选择）
├── requirements.txt        # 项目依赖库列表
├── data/                   # 数据集目录（需自行准备 train/test/val 数据）
├── models/                 # 模型权重保存目录
├── results/                # 训练日志、评估报告、图表输出目录
└── src/                    # 核心源码目录
    ├── main_controller.py  # 流程控制器
    ├── model.py            # 模型定义 (ResNet, EfficientNet, ConvNeXt)
    ├── train.py            # 训练逻辑
    ├── predict.py          # 预测逻辑
    ├── evaluate.py         # 评估指标计算
    ├── visualize.py        # 图表绘制
    ├── show.py             # Gradio Web 演示应用
    ├── data_loader.py      # 数据加载与增强
    └── infer.py            # 单张图片推理接口
```

## 🚀 快速开始

### 1. 环境准备

确保已安装 Python 3.8+。推荐使用 Anaconda 创建虚拟环境。

```bash
# 安装依赖
pip install -r requirements.txt
```

> **注意**: 如果你有 GPU 环境，请根据你的 CUDA 版本安装对应的 `paddlepaddle-gpu`。

### 2. 数据准备

请将数据集按如下结构整理在 `data/` 目录下：

```
data/
├── train/
│   ├── dew/
│   ├── fogsmog/
│   └── ... (其他类别)
├── val/
│   └── ...
└── test/
    └── ...
```

### 3. 运行项目

所有功能均通过 `main.py` 统一入口调用。

#### 🖥️ 启动 Web 可视化演示 (推荐)

启动基于 Gradio 的交互式网页，支持上传图片进行分类预测，并查看 **Grad-CAM 热力图**（解释模型关注区域）。

```bash
python main.py --mode gradio
```
*   启动后，浏览器会自动打开（默认地址 `http://127.0.0.1:7860`）。
*   支持在网页上实时切换模型（ResNet-50 / EfficientNetV2-S / ConvNeXt-Tiny）。

#### 🏋️‍♂️ 训练模型

一键训练所有支持的模型（ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny），并自动保存最佳权重。

```bash
python main.py --mode train_all
```
*   训练参数（Epochs, Batch Size, Learning Rate）可在 `config.py` 中修改。
*   权重文件将保存在 `models/<model_name>/` 目录下。

#### 📊 模型评估

对已训练的模型进行验证集评估，生成详细指标报告（Accuracy, Precision, Recall, F1-score）和混淆矩阵。

```bash
python main.py --mode evaluation
```
*   评估结果及图表将保存在 `results/` 目录下。

#### 🔮 批量预测

使用当前配置的模型（默认为 ResNet-50）对测试集进行批量预测，并生成提交文件。

```bash
python main.py --mode predict
```
*   可在 `config.py` 中修改 `MODEL_NAME` 来指定使用的模型。

#### 📈 数据集分析

分析数据集的类别分布、图片数量，并生成可视化统计图表。

```bash
python main.py --mode datashow
```

### 4. 默认流程

如果不带任何参数运行，将按顺序执行完整流程：**数据分析 -> 训练 -> 评估 -> 预测**。

```bash
python main.py
```

## ⚙️ 配置说明 (`config.py`)

你可以在 `config.py` 中调整以下核心参数：

*   **`EPOCHS`**: 训练轮数（默认 25）
*   **`LEARNING_RATE`**: 初始学习率
*   **`BATCH_SIZE`**: 批次大小
*   **`MODEL_NAME`**: 默认使用的模型名称
*   **`DATA_AUGMENTATION`**: 数据增强策略（旋转、裁剪、归一化等）

## 🛠️ 支持的模型

本项目内置支持以下三种主流 CNN 架构：

1.  **ResNet-50**: 经典的残差网络，性能稳健（默认基线模型）。
2.  **EfficientNetV2-S**: 谷歌推出的高效网络，参数量小，训练速度快。
3.  **ConvNeXt-Tiny**: Facebook 推出的现代化纯卷积网络，借鉴了 Transformer 的设计理念。

## 📝 许可证

MIT License
