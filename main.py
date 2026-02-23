#!/usr/bin/env python3
"""
主执行文件：在此统一控制整个项目所有功能。
- 训练单模型 / 一键训练三款模型
- 预测、数据集分析与可视化、模型评估报告、Gradio 服务
"""
import warnings
warnings.filterwarnings("ignore")
import os
import sys
import argparse

# 确保项目根目录在路径中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from config import OUTPUT_DIR, EVALUATION_OUTPUT_DIR
from src.main_controller import (
    run_train_one,
    run_train_all,
    run_predict,
    run_datashow,
    run_evaluation,
    run_gradio
)

def main():
    parser = argparse.ArgumentParser(description="项目主控")
    parser.add_argument("--mode", type=str, default="default", 
                        choices=["default", "evaluation", "train_all", "predict", "datashow", "gradio"],
                        help="运行模式")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 默认流程配置 (当 mode=default 时生效)
    ENABLE_DATASHOW = True
    ENABLE_TRAINING = True
    ENABLE_EVALUATION = True
    ENABLE_PREDICTION = True
    ENABLE_GRADIO = False

    # 命令行模式覆盖
    if args.mode == "evaluation":
        ENABLE_DATASHOW = False
        ENABLE_TRAINING = False
        ENABLE_EVALUATION = True
        ENABLE_PREDICTION = False
    elif args.mode == "train_all":
        ENABLE_DATASHOW = False
        ENABLE_TRAINING = True
        ENABLE_EVALUATION = True
        ENABLE_PREDICTION = True
    elif args.mode == "predict":
        ENABLE_DATASHOW = False
        ENABLE_TRAINING = False
        ENABLE_EVALUATION = False
        ENABLE_PREDICTION = True
    elif args.mode == "datashow":
        ENABLE_DATASHOW = True
        ENABLE_TRAINING = False
        ENABLE_EVALUATION = False
        ENABLE_PREDICTION = False
    elif args.mode == "gradio":
        ENABLE_DATASHOW = False
        ENABLE_TRAINING = False
        ENABLE_EVALUATION = False
        ENABLE_PREDICTION = False
        ENABLE_GRADIO = True

    print(f"=== 开始执行任务流程 (模式: {args.mode}) ===")

    if ENABLE_DATASHOW:
        run_datashow()

    if ENABLE_TRAINING:
        run_train_all()

    if ENABLE_EVALUATION:
        run_evaluation()

    if ENABLE_PREDICTION:
        run_predict()

    print("\n=== 流程执行完毕 ===")

    if ENABLE_GRADIO:
        run_gradio()

if __name__ == "__main__":
    main()
