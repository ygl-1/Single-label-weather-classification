import numpy as np
import paddle
import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    EPOCHS, LEARNING_RATE, LOSS_FUNC,
    EVALUATION_METRIC, WEIGHTED_F1_WEIGHT, WEIGHT_DECAY,
    USE_COSINE_DECAY, WARMUP_EPOCHS, WARMUP_START_LR
)
from src.model import create_model
from src.evaluate import calculate_singlelabel_metrics

# 定义损失函数和优化器
def setup_training(model, train_loader=None, base_lr=None):
    criterion = paddle.nn.CrossEntropyLoss()
    lr = base_lr if base_lr is not None else LEARNING_RATE

    optimizer = paddle.optimizer.AdamW(
        parameters=model.parameters(),
        learning_rate=lr,
        weight_decay=WEIGHT_DECAY
    )

    if USE_COSINE_DECAY and train_loader is not None:
        cosine_scheduler = paddle.optimizer.lr.CosineAnnealingDecay(
            learning_rate=lr,
            T_max=EPOCHS
        )
        scheduler = paddle.optimizer.lr.LinearWarmup(
            learning_rate=cosine_scheduler,
            warmup_steps=WARMUP_EPOCHS * len(train_loader),
            start_lr=WARMUP_START_LR,
            end_lr=lr
        )
        optimizer = paddle.optimizer.AdamW(
            parameters=model.parameters(),
            learning_rate=scheduler,
            weight_decay=WEIGHT_DECAY
        )
    return optimizer, criterion

def train_one_epoch(model, train_loader, optimizer, criterion):
    """训练一个epoch"""
    model.train()
    train_loss = []
    
    for i, (x, y) in enumerate(train_loader):
        pred = model(x)
        
        # 单标签分类：确保标签为int64类型，适配CrossEntropyLoss
        y = paddle.cast(y, dtype='int64')
        loss = criterion(pred, y)
        
        train_loss.append(loss.item())
        
        # 反向传播和优化
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        
        # 更新学习率调度器
        if hasattr(optimizer, '_learning_rate') and hasattr(optimizer._learning_rate, 'step'):
            optimizer._learning_rate.step()
    
    return np.mean(train_loss)

def validate(model, val_loader, criterion):
    """验证模型"""
    model.eval()
    val_loss = []
    all_preds = []
    all_labels = []
    
    with paddle.no_grad():
        for i, (x, y) in enumerate(val_loader):
            pred = model(x)
            
            # 单标签分类：转换标签为int64类型，使用CrossEntropyLoss
            y_int = paddle.cast(y, dtype='int64')
            loss = criterion(pred, y_int)
            
            # 保存预测结果和标签，用于计算指标
            all_preds.extend(pred.numpy().tolist())
            all_labels.extend(y.numpy().tolist())
            
            val_loss.append(loss.item())
    
    # 计算评价指标
    metrics = calculate_singlelabel_metrics(all_labels, all_preds)
    
    return (
        np.mean(val_loss), 
        metrics
    )

def train_model(train_loader, val_loader, num_classes, model_name, epochs=EPOCHS, learning_rate=None):
    """训练模型（仅支持 resnet50 / efficientnetv2_s / convnext_tiny）"""
    from config import get_model_save_paths, get_model_config, USE_PRETRAINED

    save_paths = get_model_save_paths(model_name)
    model_save_path = save_paths['model_save_path']
    optimizer_save_path = save_paths['optimizer_save_path']
    best_model_save_path = save_paths['best_model_save_path']
    best_optimizer_save_path = save_paths['best_optimizer_save_path']
    best_metric_log_path = save_paths['best_metric_log_path']
    latest_model_save_path = save_paths['latest_model_save_path']
    latest_optimizer_save_path = save_paths['latest_optimizer_save_path']

    for p in (model_save_path, optimizer_save_path, best_model_save_path,
              best_optimizer_save_path, best_metric_log_path,
              latest_model_save_path, latest_optimizer_save_path):
        os.makedirs(os.path.dirname(p), exist_ok=True)

    # 使用 create_model 创建结构（不加载权重），支持预训练 backbone
    try:
        model = create_model(model_name, num_classes, pretrained=USE_PRETRAINED)
    except Exception as e:
        if USE_PRETRAINED and ("Download" in str(e) or "connect" in str(e).lower()):
            print(f"⚠️ 预训练权重下载失败 ({str(e)})，尝试不使用预训练权重进行训练...")
            model = create_model(model_name, num_classes, pretrained=False)
        else:
            raise e

    cfg = get_model_config(model_name)
    lr = learning_rate if learning_rate is not None else cfg.get('learning_rate', LEARNING_RATE)
    optimizer, criterion = setup_training(model, train_loader, base_lr=lr)
    print(f"   学习率: {lr}")
    
    best_score = 0.0
    best_metrics = None  # 最佳 epoch 的完整指标，用于保存 evaluation_metrics.json
    
    # 原始日志结构：'train_loss', 'val_loss', 'val_accuracy', 'val_f1'
    training_logs = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'val_f1': []
    }
    
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', model_name)
    os.makedirs(results_dir, exist_ok=True)

    for epoch in range(epochs):
        print(f"\n=== Epoch [{epoch+1}/{epochs}] ===")
        
        # 训练
        print("训练中...")
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion
        )
        
        # 验证
        print("验证中...")
        val_loss, metrics = validate(
            model, val_loader, criterion
        )
        
        # 计算评估指标 (注意：evaluate.py 返回的 keys 已经更新)
        accuracy = metrics.get('accuracy', 0.0)
        macro_f1 = metrics.get('f1_macro', 0.0)
        micro_f1 = metrics.get('f1_micro', 0.0)
        
        # 记录训练日志
        training_logs['train_loss'].append(train_loss)
        training_logs['val_loss'].append(val_loss)
        training_logs['val_accuracy'].append(accuracy)
        training_logs['val_f1'].append(macro_f1)
        
        # 根据配置选择评估指标
        if EVALUATION_METRIC == 'micro_f1':
            current_score = micro_f1
        elif EVALUATION_METRIC == 'macro_f1':
            current_score = macro_f1
        elif EVALUATION_METRIC == 'weighted_f1':
            current_score = WEIGHTED_F1_WEIGHT * micro_f1 + (1 - WEIGHTED_F1_WEIGHT) * macro_f1
        else:
            current_score = micro_f1  # 默认使用micro_f1
        
        # 3. 保存 Latest (用于断点续训，每轮都存)
        paddle.save(model.state_dict(), latest_model_save_path)
        paddle.save(optimizer.state_dict(), latest_optimizer_save_path)
        
        # 4. 保存 Best (核心策略)
        if current_score > best_score:
            print(f"🌟 [Epoch {epoch+1}] 发现更优模型!")
            print(f"   评估指标 ({EVALUATION_METRIC}): {best_score:.5f} -> {current_score:.5f}")
            best_score = current_score
            best_metrics = dict(metrics) if metrics else None
            # 保存最佳模型
            paddle.save(model.state_dict(), best_model_save_path)
            paddle.save(optimizer.state_dict(), best_optimizer_save_path)
            print(f"   最佳模型已保存至 {best_model_save_path}")
            
            # 保存原始MODEL_SAVE_PATH以兼容旧代码
            paddle.save(model.state_dict(), model_save_path)
            paddle.save(optimizer.state_dict(), optimizer_save_path)
            
            # (可选) 记录最佳成绩到文本文件，方便以后查看
            with open(best_metric_log_path, 'w', encoding='utf-8') as f:
                f.write(f"Epoch: {epoch+1}\n")
                f.write(f"Train Loss: {train_loss:.5f}\n")
                f.write(f"Val Loss: {val_loss:.5f}\n")
                f.write(f"Evaluation Metric ({EVALUATION_METRIC}): {best_score:.5f}\n")
                if metrics:
                    f.write("\n详细指标:\n")
                    for metric_name, value in metrics.items():
                        # 跳过非数值类型（如 confusion_matrix, class_metrics）
                        if isinstance(value, (int, float)):
                            f.write(f"{metric_name}: {value:.5f}\n")
            print(f"   最佳指标记录已保存至 {best_metric_log_path}")
        else:
            print(f"   [Epoch {epoch+1}] 效果未提升")
            print(f"   评估指标 ({EVALUATION_METRIC}): {current_score:.5f} <= Best: {best_score:.5f}")
            print(f"   跳过保存最佳模型，仅保存最新模型")
        
        # 打印训练信息
        print(f'Loss: {train_loss:.5f}/{val_loss:.5f}')
        
        # 打印评价指标
        if metrics:
            print("评价指标:")
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    print(f'{metric_name}: {value:.5f}')

    # 保存训练曲线与评估指标到 results/<model_name>/，供模型评估报告使用
    import json
    training_logs_path = os.path.join(results_dir, 'training_log.json') # 按照要求改为单数
    with open(training_logs_path, 'w', encoding='utf-8') as f:
        json.dump(training_logs, f, indent=2)
    
    eval_path = os.path.join(results_dir, 'evaluation_metrics.json')
    if best_metrics is not None:
        with open(eval_path, 'w', encoding='utf-8') as f:
            json.dump(best_metrics, f, indent=2, ensure_ascii=False)
            
    return model, training_logs

if __name__ == '__main__':
    from data_loader import load_and_preprocess_data, create_data_loaders
    
    # 加载数据
    train_json, period_dict, weather_dict = load_and_preprocess_data()
    train_loader, val_loader = create_data_loaders(train_json)
    
    # 训练模型
    model = train_model(train_loader, val_loader)
