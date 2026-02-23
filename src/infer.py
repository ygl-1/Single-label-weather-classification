#!/usr/bin/env python3
"""
单张图片预测脚本
用于使用训练好的模型对单张图片进行预测，返回多标签分类结果
"""

import argparse
import json
from PIL import Image
import paddle
import paddle.vision.transforms as T

import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODEL_NAME, DATA_AUGMENTATION, get_model_config, OUTPUT_DIR
from src.model import get_model
import json
import os

def load_model():
    """加载训练好的模型"""
    class_map_path = os.path.join(OUTPUT_DIR, "class_to_idx.json")
    num_classes = 11
    if os.path.exists(class_map_path):
        with open(class_map_path, "r", encoding="utf-8") as f:
            num_classes = len(json.load(f))
    return get_model(MODEL_NAME, num_classes)

def prepare_image(image_path):
    """准备图片数据"""
    # 打开图片
    img = Image.open(image_path)
    
    # 定义与训练相同的变换
    transform = T.Compose([
        T.Resize(size=(DATA_AUGMENTATION['resize'], DATA_AUGMENTATION['resize'])),
        T.CenterCrop(size=(DATA_AUGMENTATION['crop'], DATA_AUGMENTATION['crop'])),  # 预测时使用中心裁剪
        T.ToTensor(),
        T.Normalize(
            mean=DATA_AUGMENTATION['normalize_mean'],
            std=DATA_AUGMENTATION['normalize_std']
        )
    ])
    
    # 应用变换
    img_tensor = transform(img)
    # 增加批次维度
    img_tensor = img_tensor.unsqueeze(0)
    
    return img_tensor

def predict_image(model, image_path):
    """预测单张图片"""
    # 准备图片
    img_tensor = prepare_image(image_path)
    
    with paddle.no_grad():
        logits = model(img_tensor)
        pred_probs = paddle.nn.functional.softmax(logits, axis=1)
        pred_class = int(paddle.argmax(logits, axis=1).numpy()[0])
    result = {
        "image_path": image_path,
        "class_index": pred_class,
        "probabilities": pred_probs.numpy().tolist()[0],
    }
    
    return result

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='单张图片预测脚本')
    parser.add_argument('image_path', type=str, help='图片路径')
    parser.add_argument('--output', type=str, help='输出结果保存路径（可选）', default=None)
    parser.add_argument('--verbose', action='store_true', help='显示详细预测信息')
    
    args = parser.parse_args()
    
    print(f"=== 开始预测图片: {args.image_path} ===")
    
    # 加载模型
    print("1. 加载模型...")
    model = load_model()
    print("   模型加载完成")
    
    # 预测图片
    print("2. 预测图片...")
    result = predict_image(model, args.image_path)
    
    # 显示结果
    print("3. 预测结果:")
    print(f"   预测标签: {result['predictions']}")
    
    if args.verbose:
        print("\n   详细概率分布:")
        for i, prob in enumerate(result['probabilities']):
            print(f"      标签{i+1}: {prob:.4f}")
    
    # 保存结果
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n4. 结果已保存至: {args.output}")
    
    print("\n=== 预测完成 ===")
    
    return result

if __name__ == '__main__':
    main()