
import os
import paddle

# 训练配置
EPOCHS = 25
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.05  # AdamW的权重衰减

# 更新路径计算，当前文件位于根目录
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据集配置
DATASET_ROOT = 'data/'
OUTPUT_DIR = 'results/outputs/'

# 训练好的模型与优化器统一存放在根目录下此目录（仅保留三款模型时使用）
CHECKPOINT_DIR = 'models'

# 模型评估报告与图表输出目录
EVALUATION_OUTPUT_DIR = 'results'

# 模型配置 - 仅支持以下三款模型
# 1. ResNet-50（基线） 2. EfficientNetV2-S（主力） 3. ConvNeXt-Tiny（新一代CNN）
SUPPORTED_MODELS = ['resnet50', 'efficientnetv2_s', 'convnext_tiny']
# 当前模型名称（训练/预测时使用）
MODEL_NAME = 'resnet50'
# 是否使用预训练权重
USE_PRETRAINED = True

# 模型特定配置
def get_model_config(model_name):
    """
    获取模型特定配置
    
    Args:
        model_name: 模型名称
        
    Returns:
        dict: 模型配置字典
    """
    configs = {
        'resnet50': {
            'batch_size': 64,
            'learning_rate': 0.001,
            'image_size': 224
        },
        'efficientnetv2_s': {
            'batch_size': 32,
            'learning_rate': 0.0005,
            'image_size': 224
        },
        'convnext_tiny': {
            'batch_size': 32,
            'learning_rate': 0.0005,
            'image_size': 224
        }
    }
    return configs.get(model_name, configs['resnet50'])

# 路径配置
TRAIN_JSON_PATH = 'data/train.json'
TEST_IMAGES_PATH = 'data/test_images/*.jpg'

# 动态模型保存路径生成函数（保存到根目录 checkpoints/ 下）
def get_model_save_paths(model_name):
    """
    获取模型保存路径，统一使用根目录下的 CHECKPOINT_DIR。
    """
    base = os.path.join(PROJECT_DIR, CHECKPOINT_DIR, model_name)
    return {
        'model_save_path': os.path.join(base, 'weights', f'{model_name}.pdparams'),
        'optimizer_save_path': os.path.join(base, 'optimizer', f'{model_name}.pdopt'),
        'best_model_save_path': os.path.join(base, 'weights', f'{model_name}_best_model.pdparams'),
        'best_optimizer_save_path': os.path.join(base, 'optimizer', f'{model_name}_best_optimizer.pdopt'),
        'best_metric_log_path': f'results/{model_name}/best_metric.txt',
        'latest_model_save_path': os.path.join(base, 'weights', f'{model_name}_latest_model.pdparams'),
        'latest_optimizer_save_path': os.path.join(base, 'optimizer', f'{model_name}_latest_optimizer.pdopt'),
        'submit_path': f'results/{model_name}/submit.json'
    }

# 由当前 MODEL_NAME 生成的路径（供 predict/evaluate/infer 等使用）
_paths = get_model_save_paths(MODEL_NAME)
MODEL_SAVE_PATH = _paths['model_save_path']
BEST_MODEL_SAVE_PATH = _paths['best_model_save_path']
SUBMIT_PATH = _paths['submit_path']
BEST_METRIC_LOG_PATH = _paths['best_metric_log_path']

# 损失函数配置
LOSS_FUNC = 'cross_entropy'  # 支持: ['bce_with_logits', 'cross_entropy']
# 评价指标配置
EVAL_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
# 评估指标选择：支持 'micro_f1', 'macro_f1', 'weighted_f1'
# 针对数据不平衡问题，建议根据业务目标选择合适指标
# - micro_f1：适合关注总体准确率的场景
# - macro_f1：适合关注稀有类别的场景
# - weighted_f1：平衡考虑总体和稀有类别的场景
EVALUATION_METRIC = 'macro_f1'  # 选择评估指标，使用macro-average计算
WEIGHTED_F1_WEIGHT = 0.5  # 加权F1中micro_f1的权重，macro_f1权重为1-WEIGHTED_F1_WEIGHT

# 数据配置
IMAGE_RESIZE = 340
IMAGE_CROP = 256
BATCH_SIZE = 64
VAL_SIZE = 500

# 数据增强配置
DATA_AUGMENTATION = {
    'resize': IMAGE_RESIZE,
    'crop': IMAGE_CROP,
    'rotation': 10,
    'horizontal_flip': True,
    'vertical_flip': False,
    'color_jitter': True,
    'random_gray': True,
    'normalize_mean': [0.485, 0.456, 0.406],  # ImageNet标准归一化
    'normalize_std': [0.229, 0.224, 0.225]     # ImageNet标准归一化
}

# Warmup配置
WARMUP_EPOCHS = 5
WARMUP_START_LR = 1e-6

# 学习率调度器配置
USE_COSINE_DECAY = True

# 旧配置兼容，确保现有代码能正常运行
NUM_PERIOD_CLASSES = 5
NUM_WEATHER_CLASSES = 5

# 设备配置
USE_GPU = True
DEVICE = 'gpu:0' if USE_GPU else 'cpu'
paddle.set_device(DEVICE)

