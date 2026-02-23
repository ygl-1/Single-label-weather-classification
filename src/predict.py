import glob
import json
import pandas as pd
import paddle
import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    TEST_IMAGES_PATH, SUBMIT_PATH, MODEL_NAME,
    OUTPUT_DIR, DATASET_ROOT
)
from src.model import get_model
from src.data_loader import create_test_loader

def load_model():
    """加载训练好的模型（从 config.MODEL_NAME 与 outputs/class_to_idx.json 读入类别数）"""
    class_map_path = os.path.join(OUTPUT_DIR, "class_to_idx.json")
    num_classes = 11
    if os.path.exists(class_map_path):
        with open(class_map_path, "r", encoding="utf-8") as f:
            num_classes = len(json.load(f))
    model = get_model(MODEL_NAME, num_classes)
    print("✅ 模型加载完成")
    return model

def prepare_test_data(image_pattern=TEST_IMAGES_PATH):
    """准备测试数据（仅文件名列表）"""
    test_df = pd.DataFrame({"filename": sorted(glob.glob(image_pattern))})
    return test_df

def predict(model, test_loader):
    """单标签分类预测：返回类别索引列表与概率列表"""
    all_preds = []
    all_probs = []
    with paddle.no_grad():
        for x, _ in test_loader:
            logits = model(x)
            probs = paddle.nn.functional.softmax(logits, axis=1)
            pred_indices = paddle.argmax(logits, axis=1)
            all_preds.extend(pred_indices.numpy().tolist())
            all_probs.extend(probs.numpy().tolist())
    return all_preds, all_probs

def generate_submit(test_df, pred_indices, all_probs, class_names, submit_path=SUBMIT_PATH):
    """根据单标签预测的类别索引与类别名生成提交文件"""
    submit_json = {"annotations": []}
    for idx, row in test_df.iterrows():
        i = pred_indices[idx]
        
        # 提取置信度
        confidence = 0.0
        if idx < len(all_probs):
            confidence = float(all_probs[idx][i])
            
        class_name = class_names[i] if i < len(class_names) else str(i)
        # 若类别名为 "Period_Weather" 形式可解析出 period/weather，否则仅写 class
        parts = class_name.split("_")
        period = parts[0] if len(parts) >= 1 else class_name
        weather = parts[1] if len(parts) >= 2 else ""
        filename = row.filename.replace("\\", "/").split("/")[-1]
        submit_json["annotations"].append({
            "filename": filename,
            "class": class_name,
            "period": period,
            "weather": weather,
            "confidence": confidence  # 新增置信度
        })
    with open(submit_path, "w", encoding="utf-8") as f:
        json.dump(submit_json, f, indent=2, ensure_ascii=False)
        
    # 同时保存到 results/model_name/submit.json (由 config.py 控制的路径可能已经包含了 model_name)
    # 这里额外保存一份到 results/submit.json 作为默认最新的
    simple_path = "results/submit.json"
    with open(simple_path, "w", encoding="utf-8") as f:
        json.dump(submit_json, f, indent=2, ensure_ascii=False)
        
    print(f"预测结果已保存至 {submit_path} 与 {simple_path}")
    return submit_json


def run_prediction():
    """运行完整的预测流程"""
    print("=== 开始测试集预测 ===")
    model = load_model()

    print("\n2. 准备测试数据...")
    # 使用修改后的 create_test_loader，优先从 splits.json 加载
    from config import get_model_config
    cfg = get_model_config(MODEL_NAME)
    image_size = cfg.get("image_size", 224)
    batch_size = cfg.get("batch_size", 32)
    
    try:
        test_loader = create_test_loader(dataset_root=DATASET_ROOT, batch_size=batch_size, image_size=image_size)
        # 从 loader 获取文件名列表，用于生成提交文件
        test_samples = test_loader.dataset.samples
        # test_samples 是 (path, label) 列表
        test_df = pd.DataFrame({"filename": [s[0] for s in test_samples]})
    except Exception as e:
        print(f"无法加载测试集: {e}")
        print("尝试使用默认 glob 方式...")
        test_df = prepare_test_data()
        test_samples = [(row["filename"], 0) for _, row in test_df.iterrows()]
        test_loader = create_test_loader(test_samples, batch_size=batch_size, image_size=image_size)

    print(f"   共 {len(test_df)} 张图像")

    class_map_path = os.path.join(OUTPUT_DIR, "class_to_idx.json")
    if os.path.exists(class_map_path):
        with open(class_map_path, "r", encoding="utf-8") as f:
            class_to_idx = json.load(f)
        class_names = [k for k, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]
    else:
        class_names = [str(i) for i in range(11)]

    print("\n4. 执行预测...")
    all_preds, all_probs = predict(model, test_loader)
    print(f"   预测完成，共 {len(all_preds)} 条")

    print("\n5. 生成提交文件...")
    # 传入 all_probs
    submit_json = generate_submit(test_df, all_preds, all_probs, class_names)
    
    print("\n=== 预测完成 ===")
    return submit_json

if __name__ == '__main__':
    # 运行预测
    submit_json = run_prediction()
    print(f"生成的提交文件包含 {len(submit_json['annotations'])} 条记录")
