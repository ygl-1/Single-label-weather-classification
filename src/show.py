#!/usr/bin/env python3
import gradio as gr
from PIL import Image
import numpy as np
import sys
import os
import paddle
import paddle.nn.functional as F
import cv2
import traceback
import json

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.infer import predict_image
from src.model import get_model
from config import DATA_AUGMENTATION, OUTPUT_DIR, MODEL_NAME

# 仅支持三款模型：ResNet-50 / EfficientNetV2-S / ConvNeXt-Tiny
MODEL_LIST = ['resnet50', 'efficientnetv2_s', 'convnext_tiny']

# 中文名称映射
DISPLAY_NAMES = {
    "dew": "露水 (Dew)",
    "fogsmog": "雾霾 (Fog/Smog)",
    "frost": "霜 (Frost)",
    "glaze": "结冰 (Glaze)",
    "hail": "冰雹 (Hail)",
    "lightning": "闪电 (Lightning)",
    "rain": "雨天 (Rain)",
    "rainbow": "彩虹 (Rainbow)",
    "rime": "雾凇 (Rime)",
    "sandstorm": "沙尘暴 (Sandstorm)",
    "snow": "雪天 (Snow)"
}

# 模型缓存
model_cache = {}
# 类别映射缓存
class_map_cache = None

# --- 核心逻辑类 ---
class GradCAM:
    """Grad-CAM实现类"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        # 只有当target_layer有效时才注册钩子
        if self.target_layer is not None:
            self._register_hooks()
    
    def _register_hooks(self):
        """
        注册钩子：
        Paddle 中无法直接在 Layer 上注册 backward_hook。
        必须在前向传播拿到输出 Tensor 后，在 Tensor 上注册 hook。
        """
        def forward_post_hook(layer, input, output):
            # 1. 获取特征图 (Activations)
            self.activations = output
            
            # 2. 在输出 Tensor 上注册反向传播钩子，捕获梯度
            def backward_hook(grad):
                self.gradients = grad
            
            # 这里的 output 是一个 Tensor/Variable
            output.register_hook(backward_hook)
        
        # 使用 register_forward_post_hook
        handle = self.target_layer.register_forward_post_hook(forward_post_hook)
        self.hook_handles.append(handle)
    
    def __call__(self, x, class_idx):
        """生成Grad-CAM热力图"""
        # 1. 切换到评估模式
        self.model.eval()
        
        # 2. 清空梯度
        self.model.clear_gradients()
        
        # 3. 前向传播
        outputs = self.model(x)
        
        # 4. 构建目标类别的 one-hot 向量用于反向传播
        one_hot = paddle.zeros_like(outputs)
        one_hot[0, class_idx] = 1.0
        
        # 5. 反向传播 (这将触发上面的 backward_hook)
        outputs.backward(grad_tensor=one_hot)
        
        # 6. 检查是否成功捕获
        if self.gradients is None or self.activations is None:
            print("⚠️ 警告: Grad-CAM 未捕获到梯度或激活值！")
            return np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)

        # 7. 检查梯度维度，确保是4维 [B, C, H, W]
        gradients_shape = self.gradients.shape
        activations_shape = self.activations.shape
        # print(f"debug: gradients shape: {gradients_shape}, activations shape: {activations_shape}")
        
        # 如果梯度不是4维，说明目标层不是卷积层，返回原图
        if len(gradients_shape) != 4 or len(activations_shape) != 4:
            print(f"⚠️ 警告: Grad-CAM 目标层输出不是4维张量，无法生成热力图！")
            return np.zeros((x.shape[2], x.shape[3]), dtype=np.float32)

        # 8. 计算权重 (对梯度进行全局平均池化)
        # gradients shape: [1, C, H, W] -> weights shape: [1, C, 1, 1]
        weights = paddle.mean(self.gradients, axis=(2, 3), keepdim=True)
        
        # 9. 加权求和 (weights * activations)
        cam = paddle.sum(weights * self.activations, axis=1, keepdim=True)
        
        # 10. ReLU 激活
        cam = F.relu(cam)
        
        # 11. 上采样到原图尺寸
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # 12. 归一化处理
        cam = cam.numpy()[0, 0]
        cam_min, cam_max = cam.min(), cam.max()
        
        if cam_max - cam_min > 1e-7:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam
    
    def remove_hooks(self):
        """移除 Layer 钩子"""
        for handle in self.hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.hook_handles = []

# --- 辅助函数 ---

def load_class_map():
    """加载类别映射"""
    global class_map_cache
    if class_map_cache is None:
        class_map_path = os.path.join(OUTPUT_DIR, "class_to_idx.json")
        if os.path.exists(class_map_path):
            try:
                with open(class_map_path, "r", encoding="utf-8") as f:
                    class_to_idx = json.load(f)
                    # 反转字典: idx -> class_name
                    class_map_cache = {int(v): k for k, v in class_to_idx.items()}
            except Exception as e:
                print(f"❌ 加载类别映射失败: {e}")
                class_map_cache = {}
        else:
            print(f"⚠️ 未找到类别映射文件: {class_map_path}")
            class_map_cache = {}
    return class_map_cache

def load_selected_model(model_name):
    """加载并缓存模型"""
    if model_name not in model_cache:
        # 确保类别映射已加载，以获取正确的类别数量
        class_map = load_class_map()
        num_classes = len(class_map) if class_map else 11 # 默认11类
        
        print(f"📦 正在加载模型: {model_name} (类别数: {num_classes}) ...")
        try:
            model = get_model(model_name, num_classes)
            model.eval()
            model_cache[model_name] = model
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return None
            
    return model_cache[model_name]

def prepare_image_for_demo(image_path):
    """
    准备图片数据，与训练/推理逻辑保持一致
    Resize(340) -> CenterCrop(256) -> ToTensor -> Normalize
    """
    # 1. 读取图片
    original_img = Image.open(image_path).convert('RGB')
    
    # 2. 定义变换步骤
    # 获取配置参数
    resize_size = DATA_AUGMENTATION.get('resize', 340)
    crop_size = DATA_AUGMENTATION.get('crop', 256)
    mean = DATA_AUGMENTATION.get('normalize_mean', [0.485, 0.456, 0.406])
    std = DATA_AUGMENTATION.get('normalize_std', [0.229, 0.224, 0.225])
    
    # 2.1 Resize
    img_resized = original_img.resize((resize_size, resize_size), Image.BILINEAR)
    
    # 2.2 CenterCrop
    # 手动实现 CenterCrop 以便同时获取用于显示的 PIL Image
    left = (resize_size - crop_size) / 2
    top = (resize_size - crop_size) / 2
    right = (resize_size + crop_size) / 2
    bottom = (resize_size + crop_size) / 2
    display_img = img_resized.crop((left, top, right, bottom))
    
    # 2.3 ToTensor & Normalize
    transform_tensor = paddle.vision.transforms.Compose([
        paddle.vision.transforms.ToTensor(),
        paddle.vision.transforms.Normalize(mean=mean, std=std)
    ])
    
    img_tensor = transform_tensor(display_img)
    img_tensor = img_tensor.unsqueeze(0) # 增加 Batch 维度 [1, C, H, W]
    
    return img_tensor, display_img

def get_target_layer(model, model_name):
    """根据模型名称获取 Grad-CAM 目标卷积层"""
    try:
        if model_name == 'resnet50':
            if hasattr(model, 'layer4'):
                return model.layer4[-1].conv3
        elif model_name == 'efficientnetv2_s':
             # EfficientNetV2-S 结构复杂，通常取最后一个 blocks 的卷积
             # 这里尝试自动查找最后一个 Conv2D
             pass 
        elif model_name == 'convnext_tiny':
             # ConvNeXt 也是类似
             pass
             
        # 通用回退策略：查找模型中最后一个 Conv2D 层
        last_conv = None
        for layer in model.sublayers():
            if isinstance(layer, paddle.nn.Conv2D):
                last_conv = layer
        
        if last_conv is not None:
            return last_conv
            
        raise AttributeError("未找到卷积层")
    except AttributeError as e:
        print(f"❌ 无法找到目标层: {e}")
        return None

def generate_heatmap(img_pil, cam):
    """生成可视化的热力图叠加图"""
    img_np = np.array(img_pil)
    
    # 转换为热力图颜色
    cam = (cam * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # 图像融合
    heatmap = heatmap.astype(np.float32) / 255.0
    img_np = img_np.astype(np.float32) / 255.0
    
    # 叠加 (alpha混合)
    overlay = 0.6 * heatmap + 0.4 * img_np
    overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)
    
    return Image.fromarray(overlay)

# --- 主预测函数 ---

def predict_with_visualization(image_path, model_name):
    """
    预测主流程
    """
    # 1. 空值检查
    if image_path is None:
        return "请上传图片", None, ""
    
    try:
        # 加载模型
        model = load_selected_model(model_name)
        if model is None:
            return f"模型 {model_name} 加载失败，请检查权重文件是否存在。", None, ""
        
        # 准备数据 (同时用于预测和 Grad-CAM)
        img_tensor, display_img = prepare_image_for_demo(image_path)
        
        # -------------------------------------------------
        # 步骤 1: 获取分类结果
        # -------------------------------------------------
        # 这里直接使用 model 进行预测，不复用 infer.py 的 predict_image，
        # 因为我们需要 img_tensor 用于后续的 Grad-CAM，复用的话会导致重复预处理
        with paddle.no_grad():
            logits = model(img_tensor)
            probs = F.softmax(logits, axis=1)
            pred_idx = int(paddle.argmax(logits, axis=1).numpy()[0])
            probabilities = probs.numpy()[0].tolist()
            
        # 获取类别名称
        class_map = load_class_map()
        num_c = len(probabilities)
        
        # 格式化输出
        # 先获取原始英文名，再尝试映射到中文
        raw_name = class_map.get(pred_idx, str(pred_idx))
        display_name = DISPLAY_NAMES.get(raw_name, raw_name)
        
        pred_prob = probabilities[pred_idx]
        
        result_text = f"**预测结果:**\n\n**类别:** {display_name}\n**置信度:** {pred_prob:.2%}"
        
        # 概率分布文本
        prob_text = "**各类别概率 TOP 5:**\n\n"
        # 排序
        probs_with_idx = [(i, p) for i, p in enumerate(probabilities)]
        probs_with_idx.sort(key=lambda x: x[1], reverse=True)
        
        for i, p in probs_with_idx[:5]:
            raw = class_map.get(i, str(i))
            name = DISPLAY_NAMES.get(raw, raw)
            prob_text += f"{name}: {p:.4f}\n"

        # -------------------------------------------------
        # 步骤 2: 生成 Grad-CAM
        # -------------------------------------------------
        heatmap_img = display_img
        target_layer = get_target_layer(model, model_name)
        
        if target_layer is not None:
            grad_cam = GradCAM(model, target_layer)
            try:
                # 注意：这里需要传入 tensor，GradCAM 会再次执行 forward/backward
                cam = grad_cam(img_tensor, pred_idx)
                heatmap_img = generate_heatmap(display_img, cam)
            except Exception as e:
                print(f"⚠️ 热力图生成失败: {e}")
                traceback.print_exc()
            finally:
                grad_cam.remove_hooks()
                
        return result_text, heatmap_img, prob_text

    except Exception as e:
        error_msg = f"发生错误: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        return error_msg, None, ""

# --- Gradio 界面构建 ---

demo = gr.Blocks(title="天气图像分类系统演示")

with demo:
    gr.Markdown("""# 🌤️ 天气图像分类与可视化系统
    本演示系统展示了基于深度学习的天气图像分类模型性能。
    支持 **ResNet-50**, **EfficientNetV2-S**, **ConvNeXt-Tiny** 三种模型切换，并提供 **Grad-CAM** 热力图以解释模型关注区域。
    """)
    
    gr.Markdown("---")
    
    with gr.Row():
        model_selector = gr.Dropdown(
            choices=MODEL_LIST,
            value=MODEL_NAME if MODEL_NAME in MODEL_LIST else MODEL_LIST[0],
            label="选择模型 (Model Selection)"
        )
    
    gr.Markdown("---")
    
    with gr.Row():
        # 左侧：输入
        with gr.Column(scale=1, min_width=350):
            input_image = gr.Image(
                type="filepath",
                label="上传天气图片 (Upload Image)",
                height=350,
                interactive=True
            )
            predict_btn = gr.Button("🔍 开始分析 (Analyze)", variant="primary", size="lg")
        
        # 右侧：输出
        with gr.Column(scale=2, min_width=550):
            result_output = gr.Markdown(label="预测结果")
            with gr.Row():
                heatmap_output = gr.Image(type="pil", label="Grad-CAM 热力图 (Attention Map)", height=300)
                prob_output = gr.Textbox(label="概率分布 (Top-5)", lines=10, interactive=False)
    
    # 事件绑定
    predict_btn.click(
        fn=predict_with_visualization,
        inputs=[input_image, model_selector],
        outputs=[result_output, heatmap_output, prob_output]
    )
    
    # 自动触发预测 (当图片改变时)
    input_image.change(
        fn=predict_with_visualization,
        inputs=[input_image, model_selector],
        outputs=[result_output, heatmap_output, prob_output]
    )
    
    # 切换模型自动刷新
    model_selector.change(
        fn=predict_with_visualization,
        inputs=[input_image, model_selector],
        outputs=[result_output, heatmap_output, prob_output]
    )


def run():
    print("🚀 启动 Gradio Web 服务...")
    demo.launch(
        share=False,    # 如果需要公网访问请设为 True
        inbrowser=True, # 自动在浏览器打开
        show_error=True
    )

if __name__ == "__main__":
    run()
