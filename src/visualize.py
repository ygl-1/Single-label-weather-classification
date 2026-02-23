import os
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import random
from typing import Dict, List, Optional

# 输出子目录（中文分类）
SUBDIR_训练与模型 = "训练与模型"
SUBDIR_COMPARISON = "comparison"

def generate_evaluation_report_from_results(
    output_dir: str = "results",
    results_base: str = "results",
    supported_models: Optional[List[str]] = None,
):
    """
    从 results/<model_name>/ 读取各模型的 evaluation_metrics.json 与 training_log.json，
    按深度学习常用评价标准生成表格与图表，保存到 output_dir（默认「results」）。
    """
    try:
        from config import SUPPORTED_MODELS
        supported_models = supported_models or list(SUPPORTED_MODELS)
        out_name = output_dir or "results"
    except ImportError:
        supported_models = supported_models or ["resnet50", "efficientnetv2_s", "convnext_tiny"]
        out_name = output_dir or "results"
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_path = os.path.join(project_root, results_base)
    output_dir = os.path.join(project_root, out_name)
    os.makedirs(output_dir, exist_ok=True)

    model_metrics = {}
    training_logs = {}

    v = Visualizer(output_dir=output_dir)

    # 读取类别映射
    class_names = []
    class_map_path = os.path.join(output_dir, "class_to_idx.json")
    # 如果 results 下没有，尝试去 outputs 找 (兼容旧逻辑)
    if not os.path.exists(class_map_path):
         class_map_path = os.path.join(project_root, "outputs", "class_to_idx.json")
    
    if os.path.exists(class_map_path):
        with open(class_map_path, "r", encoding="utf-8") as f:
            class_to_idx = json.load(f)
        # 按 value 排序获取 key
        class_names = [k for k, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]
    else:
        # 默认 11 类
        class_names = [str(i) for i in range(11)]

    for model_name in supported_models:
        model_dir = os.path.join(results_path, model_name)
        eval_path = os.path.join(model_dir, "evaluation_metrics.json")
        logs_path = os.path.join(model_dir, "training_log.json") # 新文件名
        old_logs_path = os.path.join(model_dir, "training_logs.json") # 旧文件名兼容
        submit_path = os.path.join(model_dir, "submit.json")

        # 1. 处理评估指标
        if os.path.exists(eval_path):
            with open(eval_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            
            # 收集用于对比的指标
            model_metrics[model_name] = {
                "accuracy": m.get("accuracy", 0),
                "macro_f1": m.get("f1_macro", 0),
                "weighted_f1": m.get("f1_weighted", 0),
                "precision": m.get("precision_macro", 0),
                "recall": m.get("recall_macro", 0)
            }

            # 生成单模型详细可视化
            # 1.1 混淆矩阵 (验证集)
            if "confusion_matrix" in m:
                v.plot_confusion_matrix(
                    m["confusion_matrix"], 
                    class_names, 
                    os.path.join(model_dir, "confusion_matrix.png")
                )
            
            # 1.2 混淆矩阵 (测试集)
            if "test_metrics" in m and "confusion_matrix" in m["test_metrics"]:
                v.plot_confusion_matrix(
                    m["test_metrics"]["confusion_matrix"], 
                    class_names, 
                    os.path.join(model_dir, "test_confusion_matrix.png"),
                    title="Confusion Matrix (Test Set)"
                )
            
            # 1.3 类别指标表 (默认使用验证集，或者您可以选择测试集)
            if "class_metrics" in m:
                v.save_class_metrics_csv(
                    m["class_metrics"], 
                    os.path.join(model_dir, "class_metrics.csv")
                )

        # 2. 处理训练日志
        current_log = None
        if os.path.exists(logs_path):
            with open(logs_path, "r", encoding="utf-8") as f:
                current_log = json.load(f)
        elif os.path.exists(old_logs_path):
            with open(old_logs_path, "r", encoding="utf-8") as f:
                current_log = json.load(f)
        
        if current_log:
            training_logs[model_name] = current_log
            # 生成单模型训练曲线 (Loss/Accuracy)
            v.plot_loss_accuracy_curve(
                current_log, 
                os.path.join(model_dir, "loss_accuracy_curve.png")
            )

        # 3. 处理预测样例
        if os.path.exists(submit_path):
            v.save_prediction_samples(
                submit_path, 
                os.path.join(model_dir, "prediction_samples.csv")
            )

    if not model_metrics:
        print("⚠️ 未找到任何模型的评估指标，请先完成训练。")
        return

    # 4. 生成综合对比报告
    v.generate_summary_report(model_metrics, training_logs if training_logs else None)
    print(f"✅ 模型评估报告已生成到: {os.path.abspath(output_dir)}")


class Visualizer:
    """结果可视化类"""
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _path(self, subdir: str, filename: str) -> str:
        p = os.path.join(self.output_dir, subdir, filename)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def plot_confusion_matrix(self, cm: List[List[int]], classes: List[str], save_path: str, title: str = 'Confusion Matrix'):
        """绘制混淆矩阵 (Seaborn heatmap)"""
        cm = np.array(cm)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=classes, yticklabels=classes)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"✅ 混淆矩阵已保存: {save_path}")

    def save_class_metrics_csv(self, class_metrics: Dict, save_path: str):
        """保存分类别指标表 (Class | Precision | Recall | F1 | Support)"""
        rows = []
        for cls, metrics in class_metrics.items():
            if cls in ['accuracy', 'macro avg', 'weighted avg']:
                continue
            rows.append({
                "Class": cls,
                "Precision": metrics.get("precision", 0),
                "Recall": metrics.get("recall", 0),
                "F1-score": metrics.get("f1-score", 0),
                "Support": metrics.get("support", 0)
            })
        df = pd.DataFrame(rows)
        df.to_csv(save_path, index=False)
        print(f"✅ 类别指标表已保存: {save_path}")

    def plot_loss_accuracy_curve(self, logs: Dict[str, List[float]], save_path: str):
        """绘制单模型 Loss/Accuracy 双子图，并保存为两张独立图片"""
        epochs = list(range(1, len(next(iter(logs.values()))) + 1))
        base_dir = os.path.dirname(save_path)
        
        # 1. 绘制 Loss 曲线 (loss_curve.png)
        plt.figure(figsize=(10, 6))
        if 'train_loss' in logs:
            plt.plot(epochs, logs['train_loss'], label='Train Loss', marker='o')
        val_loss = logs.get('val_loss', logs.get('loss', []))
        if val_loss:
            plt.plot(epochs, val_loss, label='Val Loss', marker='o')
            
        plt.title('Training & Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        if len(epochs) <= 10:
             plt.xticks(epochs)
        plt.legend()
        plt.grid(True)
        
        loss_path = os.path.join(base_dir, "loss_curve.png")
        plt.tight_layout()
        plt.savefig(loss_path, dpi=150)
        plt.close()
        print(f"✅ Loss 曲线已保存: {loss_path}")
        
        # 2. 绘制 Accuracy/F1 曲线 (accuracy_curve.png)
        plt.figure(figsize=(10, 6))
        val_acc = logs.get('val_accuracy', logs.get('accuracy', []))
        val_f1 = logs.get('val_f1', logs.get('f1', []))
        
        if val_acc:
            plt.plot(epochs, val_acc, label='Val Accuracy', marker='o')
        if val_f1:
            plt.plot(epochs, val_f1, label='Val F1', marker='o')
            
        plt.title('Validation Metrics')
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        if len(epochs) <= 10:
             plt.xticks(epochs)
        plt.legend()
        plt.grid(True)
        
        acc_path = os.path.join(base_dir, "accuracy_curve.png")
        plt.tight_layout()
        plt.savefig(acc_path, dpi=150)
        plt.close()
        print(f"✅ Accuracy 曲线已保存: {acc_path}")
        
        # 3. 保留原来的 loss_accuracy_curve.png (双子图) 作为汇总
        # ... (如果还需要的话，或者可以直接移除)

    def save_prediction_samples(self, submit_path: str, save_path: str, n_samples: int = 15):
        """随机抽取预测样例保存为 CSV"""
        random.seed(42)
        try:
            with open(submit_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            annotations = data.get("annotations", [])
            if not annotations:
                return
            
            samples = random.sample(annotations, min(n_samples, len(annotations)))
            
            rows = []
            for item in samples:
                rows.append({
                    "Image Name": item.get("filename"),
                    "Predicted Class": item.get("class"),
                    "Confidence": f"{item.get('confidence', 0):.4f}"
                })
            
            df = pd.DataFrame(rows)
            df.to_csv(save_path, index=False)
            print(f"✅ 预测样例已保存: {save_path}")
        except Exception as e:
            print(f"⚠️ 生成预测样例失败: {e}")

    def generate_model_comparison_table(self, model_metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """生成模型横向对比总表"""
        print("📊 生成模型对比总表...")
        df = pd.DataFrame.from_dict(model_metrics, orient='index')
        
        # 统一列名
        rename_map = {
            "accuracy": "Accuracy",
            "macro_f1": "Macro F1",
            "weighted_f1": "Weighted F1",
            "precision": "Precision",
            "recall": "Recall"
        }
        df = df.rename(columns=rename_map)
        
        # 排序
        if 'Macro F1' in df.columns:
            df = df.sort_values(by='Macro F1', ascending=False)
            
        csv_path = self._path(SUBDIR_COMPARISON, "model_metrics_table.csv")
        df.to_csv(csv_path)
        print(f"✅ 模型对比总表已保存: {csv_path}")
        return df

    def generate_summary_report(self, model_metrics: Dict, training_logs: Optional[Dict] = None):
        """生成综合报告"""
        # 1. 生成对比表
        df = self.generate_model_comparison_table(model_metrics)
        
        # 2. 生成 Markdown 报告
        report_path = self._path(SUBDIR_COMPARISON, "summary_report.md")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# 深度学习模型评估报告\n\n")
            f.write("## 1. 模型性能对比\n\n")
            f.write(df.to_markdown())
            f.write("\n\n详细数据见 `model_metrics_table.csv`\n")
