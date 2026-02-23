#!/usr/bin/env python3
"""
模型评估脚本
用于计算模型在验证集或测试集上的各种评估指标
支持单标签和多标签分类
"""

import numpy as np
import paddle
import sys
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    VAL_SIZE, MODEL_NAME
)
from src.model import get_model
from src.data_loader import create_data_loaders

def calculate_singlelabel_metrics(y_true, y_pred):
    """计算单标签分类的各项指标 (使用 sklearn)"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 将预测结果转换为类别索引（取最大概率的类别）
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # 1. 基础指标 (Macro/Micro/Weighted)
    accuracy = float(accuracy_score(y_true, y_pred_classes))
    
    # macro: 宏平均 (不考虑样本不平衡)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred_classes, average='macro', zero_division=0
    )
    
    # micro: 微平均 (考虑总样本量)
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred_classes, average='micro', zero_division=0
    )
    
    # weighted: 加权平均 (考虑样本不平衡)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred_classes, average='weighted', zero_division=0
    )

    # 2. 混淆矩阵
    cm = confusion_matrix(y_true, y_pred_classes)
    
    # 3. 详细分类指标 (classification_report dict)
    # output_dict=True 返回字典格式
    report_dict = classification_report(
        y_true, y_pred_classes, output_dict=True, zero_division=0
    )
    
    # 构建返回值 (确保所有 numpy 类型转为 python 原生类型，便于 JSON 序列化)
    metrics = {
        # 兼容旧代码的键名
        'accuracy': accuracy,
        'precision_macro': float(precision_macro),
        'recall_macro': float(recall_macro),
        'f1_macro': float(f1_macro),
        'precision_micro': float(precision_micro),
        'recall_micro': float(recall_micro),
        'f1_micro': float(f1_micro),
        
        # 新增指标
        'f1_weighted': float(f1_weighted),
        'confusion_matrix': cm.tolist(),  # 转 list
        'class_metrics': report_dict      # 包含每类的 precision, recall, f1-score, support
    }
    
    return metrics

def load_model():
    """加载训练好的模型（get_model 内部会加载最佳/默认权重）"""
    from config import get_model_save_paths
    num_classes = 11
    class_map_path = os.path.join("outputs", "class_to_idx.json")
    if os.path.exists(class_map_path):
        import json
        with open(class_map_path, "r", encoding="utf-8") as f:
            num_classes = len(json.load(f))
    return get_model(MODEL_NAME, num_classes)

def evaluate_model(model, val_loader):
    """评估模型，返回计算好的指标"""
    all_y = []
    all_pred = []
    
    with paddle.no_grad():
        for i, (x, y) in enumerate(val_loader):
            pred = model(x)
            
            # 保存真实标签和预测结果
            all_y.extend(y.numpy().tolist())
            all_pred.extend(pred.numpy().tolist())
    
    # 计算单标签分类指标
    metrics = calculate_singlelabel_metrics(all_y, all_pred)
    
    return metrics

def main():
    print("Evaluate module loaded.")

if __name__ == '__main__':
    main()
