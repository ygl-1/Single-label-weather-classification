"""
模型模块：仅支持三款模型
1. ResNet-50（基线）
2. EfficientNetV2-S（主力）
3. ConvNeXt-Tiny（新一代 CNN）
"""
import sys
import os
import paddle
import paddle.vision.models as models

try:
    from config import PROJECT_DIR, get_model_save_paths, get_model_config
except ImportError:
    # Fallback if config not found (e.g. running script directly)
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(CURRENT_DIR)
    get_model_save_paths = get_model_config = None

from src.custom_models import EfficientNetV2S, ConvNeXtTiny

SUPPORTED_MODELS = ("resnet50", "efficientnetv2_s", "convnext_tiny")

def _get_local_weights_path(model_name):
    """获取本地预训练权重路径"""
    return os.path.join(PROJECT_DIR, "models", model_name, "weights", f"{model_name}.pdparams")

def _load_local_weights(model, model_name, weights_path):
    """加载本地权重，处理形状不匹配"""
    try:
        print(f"📥 发现本地预训练权重: {weights_path}")
        state_dict = paddle.load(weights_path)
        
        # 定义需要忽略的层（分类头）
        ignore_patterns = {
            "resnet50": ["fc.weight", "fc.bias"],
            "efficientnetv2_s": ["classifier.weight", "classifier.bias"],
            "convnext_tiny": ["classifier.weight", "classifier.bias", "head.weight", "head.bias"]
        }
        
        ignore_keys = ignore_patterns.get(model_name, [])
        model_dict = model.state_dict()
        new_state_dict = {}
        
        for k, v in state_dict.items():
            if any(ign in k for ign in ignore_keys):
                continue
                
            if k in model_dict:
                if v.shape == model_dict[k].shape:
                    new_state_dict[k] = v
                else:
                    print(f"⚠️ 跳过形状不匹配的层: {k} (预训练: {v.shape}, 当前: {model_dict[k].shape})")
        
        model.set_state_dict(new_state_dict)
        print("✅ 本地预训练权重加载成功")
        return True
    except Exception as e:
        print(f"❌ 加载本地权重失败: {e}")
        return False

def create_model(model_name, num_classes, pretrained=False):
    """
    仅创建模型结构，不加载权重。用于训练或首次初始化。
    pretrained: 是否加载 ImageNet 预训练（优先尝试本地 models/<name>/weights/ 下的权重）。
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型: {model_name}，支持: {list(SUPPORTED_MODELS)}")

    model = None
    
    # 1. 尝试使用本地权重初始化
    local_weights_path = _get_local_weights_path(model_name)
    use_local = pretrained and os.path.exists(local_weights_path)
    
    # 如果使用本地权重，则初始化时不加载官方权重(pretrained=False)
    init_pretrained = pretrained and not use_local

    # 2. 创建模型骨架
    if model_name == "resnet50":
        model = models.resnet50(pretrained=init_pretrained, num_classes=num_classes)
        
    elif model_name == "efficientnetv2_s":
        if hasattr(models, "efficientnet_v2_s"):
            model = models.efficientnet_v2_s(pretrained=init_pretrained, num_classes=num_classes)
        else:
            if init_pretrained:
                print("⚠️ Paddle内置库未包含 EfficientNetV2-S，使用自定义实现（无官方预训练权重）")
            model = EfficientNetV2S(num_classes=num_classes)

    elif model_name == "convnext_tiny":
        if hasattr(models, "convnext_tiny"):
            try:
                model = models.convnext_tiny(pretrained=init_pretrained, num_classes=num_classes)
            except Exception as e:
                print(f"⚠️ ConvNeXt-Tiny 初始化失败 (可能网络问题): {e}，尝试不使用预训练权重")
                model = models.convnext_tiny(pretrained=False, num_classes=num_classes)
        else:
            if init_pretrained:
                 print("⚠️ Paddle内置库未包含 ConvNeXt-Tiny，使用自定义实现（无官方预训练权重）")
            model = ConvNeXtTiny(num_classes=num_classes)

    # 3. 如果需要且有本地权重，则加载
    if use_local and model:
        _load_local_weights(model, model_name, local_weights_path)

    return model


def get_model(model_name, num_classes, checkpoint_path=None):
    """
    创建模型并加载微调后的权重，用于推理/评估。
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"不支持的模型: {model_name}，支持: {list(SUPPORTED_MODELS)}")

    print(f"📦 初始化模型: {model_name}")
    # 推理时不需要加载 ImageNet 预训练权重，因为我们马上要加载 checkpoint
    model = create_model(model_name, num_classes, pretrained=False)

    # 自动查找 checkpoint
    if not checkpoint_path and get_model_save_paths:
        paths = get_model_save_paths(model_name)
        candidates = [paths["best_model_save_path"], paths["model_save_path"]]
        for p in candidates:
            if os.path.exists(p):
                checkpoint_path = p
                break
    
    if not checkpoint_path:
        raise FileNotFoundError(f"未找到 {model_name} 的权重文件")

    print(f"📥 加载权重: {checkpoint_path}")
    try:
        state = paddle.load(checkpoint_path)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.set_state_dict(state)
        model.eval()
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 权重加载失败: {e}")
        raise e
        
    return model


if __name__ == "__main__":
    print("支持的模型:", list(SUPPORTED_MODELS))
    for name in SUPPORTED_MODELS:
        try:
            m = create_model(name, num_classes=11)
            print(f"  {name}: 创建成功, 参数量可训练")
        except Exception as e:
            print(f"  {name}: {e}")
