import os
import sys
import json
from config import (
    OUTPUT_DIR, DATASET_ROOT, MODEL_NAME,
    get_model_config, SUPPORTED_MODELS, EVALUATION_OUTPUT_DIR,
)
from src.data_loader import build_samples, create_data_loaders, count_classes, create_test_loader
from src.train import train_model, validate
from src.predict import run_prediction
from src.datashow import DataShow
from src.model import get_model
import paddle

def run_data_load(samples_only=False):
    """加载数据并可选创建数据加载器。返回 (samples, class_names, class_to_idx, num_classes[, train_loader, val_loader])"""
    print("\n[数据] 加载和预处理...")
    samples, class_names, class_to_idx = build_samples(DATASET_ROOT)
    num_classes = len(class_names)
    print(f"   共 {len(samples)} 条，类别: {class_names}，数量: {num_classes}")
    count_classes(class_names, samples)
    if samples_only:
        return samples, class_names, class_to_idx, num_classes
    model_name = MODEL_NAME
    cfg = get_model_config(model_name)
    train_loader, val_loader = create_data_loaders(
        samples, batch_size=cfg["batch_size"], image_size=cfg["image_size"]
    )
    return samples, class_names, class_to_idx, num_classes, train_loader, val_loader


def run_train_one(specified_model=None):
    """训练当前 config 中的单个模型（MODEL_NAME），或通过参数指定的模型。"""
    samples, class_names, class_to_idx, num_classes, train_loader, val_loader = run_data_load()
    
    model_name = specified_model if specified_model else MODEL_NAME
    
    if model_name not in SUPPORTED_MODELS:
        print(f"\n[错误] 模型 '{model_name}' 不在支持列表中。")
        print(f"       支持的模型: {list(SUPPORTED_MODELS.keys()) if hasattr(SUPPORTED_MODELS, 'keys') else list(SUPPORTED_MODELS)}")
        return

    cfg = get_model_config(model_name)
    print(f"\n[训练] 当前模型: {model_name}")
    train_model(
        train_loader, val_loader, num_classes=num_classes, model_name=model_name,
        learning_rate=cfg.get("learning_rate"),
    )
    print("   单模型训练完成")
    return model_name


def run_train_all():
    """一键训练三款模型：ResNet-50、EfficientNetV2-S、ConvNeXt-Tiny。"""
    print("\n[训练] 一键训练三款模型...")
    samples, class_names, class_to_idx, num_classes = run_data_load(samples_only=True)
    for model_name in SUPPORTED_MODELS:
        print("\n" + "=" * 60)
        print(f"  正在训练: {model_name}")
        print("=" * 60)
        cfg = get_model_config(model_name)
        train_loader, val_loader = create_data_loaders(
            samples, batch_size=cfg["batch_size"], image_size=cfg["image_size"]
        )
        train_model(
            train_loader, val_loader, num_classes=num_classes, model_name=model_name,
            learning_rate=cfg.get("learning_rate"),
        )
    print("\n三款模型均已训练完成。")
    return list(SUPPORTED_MODELS)


def run_predict():
    """使用当前 MODEL_NAME 的模型进行预测并生成提交文件。"""
    print("\n[预测] 使用当前配置模型生成提交结果...")
    submit_json = run_prediction()
    print(f"   预测完成，共 {len(submit_json.get('annotations', []))} 条")
    return submit_json


def run_datashow():
    """运行数据集分析与可视化（datashow）。"""
    print("\n[数据展示] 数据集分析与可视化...")
    os.makedirs("datashow", exist_ok=True)
    ds = DataShow(dataset_root=DATASET_ROOT)
    ds.run_analysis()
    print("   数据展示完成")
    return None


def run_evaluation():
    """根据 results/ 下各模型指标，在 results/「模型评估」文件夹生成表格与图表。"""
    print("\n[模型评估] 开始评估流程...")
    
    # 1. 准备数据 (仅需 Val Loader)
    samples, class_names, class_to_idx = build_samples(DATASET_ROOT)
    num_classes = len(class_names)
    
    # 2. 遍历所有模型，重新计算详细指标
    for model_name in SUPPORTED_MODELS:
        print(f"\n>> 正在评估模型: {model_name}")
        try:
            cfg = get_model_config(model_name)
            # 创建 Loader (复用 create_data_loaders，但只关心 val_loader)
            train_loader, val_loader = create_data_loaders(
                samples, batch_size=cfg["batch_size"], image_size=cfg["image_size"]
            )
            # 创建 Test Loader (用于测试集混淆矩阵)
            test_loader = create_test_loader(dataset_root=DATASET_ROOT, batch_size=cfg["batch_size"], image_size=cfg["image_size"])
            
            # 加载最佳模型
            from config import get_model_save_paths
            paths = get_model_save_paths(model_name)
            best_path = paths["best_model_save_path"]
            
            if not os.path.exists(best_path):
                print(f"   ⚠️ 未找到权重文件 {best_path}，跳过此模型。")
                continue
                
            model = get_model(model_name, num_classes, checkpoint_path=best_path)
            criterion = paddle.nn.CrossEntropyLoss()
            
            # --- 验证集评估 ---
            print("   正在计算验证集指标...")
            val_loss, val_metrics = validate(model, val_loader, criterion)
            
            # --- 测试集评估 ---
            print("   正在计算测试集指标...")
            # 注意：测试集通常不计算 Loss，或者仅供参考。validate 函数复用即可。
            test_loss, test_metrics = validate(model, test_loader, criterion)

            # 保存详细指标到 evaluation_metrics.json
            results_dir = os.path.join("results", model_name)
            os.makedirs(results_dir, exist_ok=True)
            eval_path = os.path.join(results_dir, "evaluation_metrics.json")
            
            # 整合指标字典
            # 验证集 metrics 保持在根级 (兼容旧代码)
            final_metrics = val_metrics.copy()
            final_metrics['accuracy'] = val_metrics.get('accuracy', 0.0)
            final_metrics['f1_macro'] = val_metrics.get('f1_macro', 0.0)
            
            # 新增测试集 metrics 字段
            final_metrics['test_metrics'] = test_metrics

            with open(eval_path, 'w', encoding='utf-8') as f:
                json.dump(final_metrics, f, indent=2, ensure_ascii=False)
            print(f"   ✅ 详细评估指标已更新: {eval_path}")
            
        except Exception as e:
            print(f"   ❌ 评估失败: {e}")
            import traceback
            traceback.print_exc()

    # 3. 生成可视化报告
    print("\n>> 生成可视化报告...")
    from src.visualize import generate_evaluation_report_from_results
    generate_evaluation_report_from_results(
        output_dir="results",
        results_base="results",
        supported_models=list(SUPPORTED_MODELS),
    )
    print(f"   输出目录: {os.path.abspath('results')}")
    return None


def run_gradio():
    """启动 Gradio 可视化服务（天气与时间段分类 + Grad-CAM）。"""
    print("\n[Gradio] 启动 Web 服务...")
    from src.show import run
    run()
    return None
