import pandas as pd
import paddle
from PIL import Image
import paddle.vision.transforms as T
from paddle.io import DataLoader, Dataset
import sys
import os
import json
import random
import logging
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    BATCH_SIZE, VAL_SIZE, DATA_AUGMENTATION,
    DATASET_ROOT, OUTPUT_DIR
)

# 配置日志
os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename=os.path.join(OUTPUT_DIR, 'data_loader.log'),
    filemode='w'
)
logger = logging.getLogger(__name__)

class WeatherDataset(Dataset):
    """
    自定义数据集类，只负责加载样本
    """
    def __init__(self, samples, mode='train', image_size=224):
        self.samples = samples
        self.mode = mode
        self.image_size = image_size
        self.transform = self._get_transforms()
        self.corrupted_images = []
    
    def _get_transforms(self):
        """
        根据mode返回不同的数据增强策略
        """
        transforms = []
        
        # 计算预处理尺寸
        resize_size = self.image_size + 32  # 对于224x224，设置为256x256
        crop_size = self.image_size
        
        # 训练集：使用完整的数据增强
        if self.mode == 'train':
            transforms.extend([
                T.Resize(size=(resize_size, resize_size)),
                T.RandomCrop(size=(crop_size, crop_size)),
                T.RandomRotation(DATA_AUGMENTATION['rotation']),
            ])
            
            # 条件添加水平翻转
            if DATA_AUGMENTATION['horizontal_flip']:
                transforms.append(T.RandomHorizontalFlip())
            
            # 条件添加垂直翻转
            if DATA_AUGMENTATION['vertical_flip']:
                transforms.append(T.RandomVerticalFlip())
            
            # 添加颜色抖动
            if 'color_jitter' in DATA_AUGMENTATION and DATA_AUGMENTATION['color_jitter']:
                transforms.append(T.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                ))
            
            # 添加随机灰度（如果支持）
            # 注意：paddle.vision.transforms 可能不支持 RandomGrayscale
            # if 'random_gray' in DATA_AUGMENTATION and DATA_AUGMENTATION['random_gray']:
            #     transforms.append(T.RandomGrayscale(p=0.1))
        
        # 验证集和测试集：只使用Resize和CenterCrop，不使用Random*操作
        else:
            transforms.extend([
                T.Resize(size=(resize_size, resize_size)),
                T.CenterCrop(size=(crop_size, crop_size)),
            ])
        
        # 训练集、验证集和测试集都需要的变换
        transforms.extend([
            T.ToTensor(),
            T.Normalize(
                mean=DATA_AUGMENTATION['normalize_mean'],
                std=DATA_AUGMENTATION['normalize_std']
            )
        ])
        
        return T.Compose(transforms)
    
    def __getitem__(self, idx):
        """
        获取单个样本，包含有限次数的异常重试
        """
        # 最多尝试5次
        for _ in range(5):
            try:
                img_path, label = self.samples[idx]
                # 尝试打开图像，转换为RGB
                img = Image.open(img_path).convert('RGB')
                img = self.transform(img)
                return img, label
            except Exception as e:
                # 异常处理：记录损坏的图像路径，随机选择一个新的样本
                error_msg = f"图像 {img_path} 加载失败: {str(e)}"
                print(f"⚠️  {error_msg}")
                logger.error(error_msg)
                
                # 记录损坏的图像
                if img_path not in self.corrupted_images:
                    self.corrupted_images.append(img_path)
                
                idx = random.randint(0, len(self.samples) - 1)
        
        # 多次尝试失败后抛出异常
        # 保存损坏的图像列表
        if self.corrupted_images:
            corrupted_path = os.path.join(OUTPUT_DIR, 'corrupted_images.json')
            json.dump(self.corrupted_images, open(corrupted_path, 'w'), indent=2, ensure_ascii=False)
            logger.error(f"已保存 {len(self.corrupted_images)} 个损坏的图像路径到 {corrupted_path}")
        
        raise RuntimeError("Too many corrupted images encountered")
    
    def __len__(self):
        return len(self.samples)

def build_samples_from_split(dataset_root, split='train'):
    """
    从指定的分割（train/val/test）构建样本列表
    """
    split_dir = os.path.join(dataset_root, split)
    
    if not os.path.exists(split_dir):
        raise FileNotFoundError(f"分割目录不存在: {split_dir}")
    
    # 获取所有类别目录
    class_names = sorted([
        d for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d))
    ])
    
    if not class_names:
        raise ValueError(f"在 {split_dir} 下未找到任何类别目录")
    
    # 创建类别到索引的映射
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    
    # 只在训练集时保存类别映射（避免重复保存）
    if split == 'train':
        class_map_path = os.path.join(OUTPUT_DIR, "class_to_idx.json")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        json.dump(class_to_idx, open(class_map_path, "w"), indent=2, ensure_ascii=False)
        print(f"类别映射已保存到: {class_map_path}")
    
    # 构建样本列表
    samples = []
    for class_name in class_names:
        class_dir = os.path.join(split_dir, class_name)
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                samples.append(
                    (os.path.join(class_dir, fname), class_to_idx[class_name])
                )
    
    return samples, class_names, class_to_idx

def build_samples(dataset_root):
    """
    构建样本列表（兼容旧接口）
    """
    return _build_samples_no_split(dataset_root)

# Helper functions extracted to module level
def _build_from_paths(paths, dataset_root):
    classes = set()
    for p in paths:
        rel = os.path.relpath(p, dataset_root)
        parts = rel.replace("\\", "/").split("/")
        if parts[0] in ["train", "val", "test"] and len(parts) >= 2:
            classes.add(parts[1])
        elif len(parts) >= 1:
            classes.add(parts[0])
    class_names = sorted(list(classes))
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    samples = []
    for p in paths:
        rel = os.path.relpath(p, dataset_root)
        parts = rel.replace("\\", "/").split("/")
        if parts[0] in ["train", "val", "test"] and len(parts) >= 2:
            cls = parts[1]
        else:
            cls = parts[0] if parts else ""
        if cls in class_to_idx:
            samples.append((p, class_to_idx[cls]))
    return samples, class_names, class_to_idx

def _read_splits_json(json_path, dataset_root):
    if not os.path.exists(json_path):
        return None
    try:
        data = json.load(open(json_path, "r", encoding="utf-8"))
        make_abs = lambda rel: os.path.join(dataset_root, rel)
        train = [make_abs(p) for p in data.get("train", [])]
        val = [make_abs(p) for p in data.get("val", [])]
        test = [make_abs(p) for p in data.get("test", [])]
        return {"train": train, "val": val, "test": test}
    except Exception as e:
        print(f"Error reading splits.json: {e}")
        return None

def _write_splits_json(train_paths, val_paths, test_paths, json_path, dataset_root):
    to_rel = lambda abs_p: os.path.relpath(abs_p, dataset_root).replace("\\", "/")
    payload = {
        "train": [to_rel(p) for p in train_paths],
        "val": [to_rel(p) for p in val_paths],
        "test": [to_rel(p) for p in test_paths],
    }
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    json.dump(payload, open(json_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

def _build_samples_no_split(root):
    class_names = sorted([
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d)) and d not in ["train", "val", "test"]
    ])
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    samples = []
    for c in class_names:
        class_dir = os.path.join(root, c)
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                samples.append((os.path.join(class_dir, fname), class_to_idx[c]))
    return samples, class_names, class_to_idx

def _stratified_split(samples, ratios=(0.7, 0.15, 0.15), seed=42):
    random.seed(seed)
    label_to_samples = {}
    for p, label in samples:
        label_to_samples.setdefault(label, []).append((p, label))
    train, val, test = [], [], []
    for label, lst in label_to_samples.items():
        lst = lst[:]
        random.shuffle(lst)
        n = len(lst)
        n_train = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        n_test = n - n_train - n_val
        train.extend(lst[:n_train])
        val.extend(lst[n_train:n_train + n_val])
        test.extend(lst[n_train + n_val:])
    return train, val, test

def create_data_loaders_three_way(dataset_root, batch_size=BATCH_SIZE, image_size=224):
    """
    创建三向数据加载器（训练集、验证集、测试集）
    
    Args:
        dataset_root: 数据集根目录，应该包含 train/val/test 子目录
        batch_size: 批次大小
        image_size: 图像尺寸
        
    Returns:
        dict: 包含 'train', 'val', 'test' 三个分割的数据加载器
    """
    json_path = os.path.join("data", "splits.json")
    if os.path.exists(json_path):
        splits = _read_splits_json(json_path, dataset_root)
        if splits:
            train_samples, class_names, class_to_idx = _build_from_paths(splits["train"], dataset_root)
            
            # 保存类别映射
            class_map_path = os.path.join(OUTPUT_DIR, "class_to_idx.json")
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            json.dump(class_to_idx, open(class_map_path, "w"), indent=2, ensure_ascii=False)
            print(f"类别映射已保存到: {class_map_path}")
            
            val_samples, _, _ = _build_from_paths(splits["val"], dataset_root)
            test_samples, _, _ = _build_from_paths(splits["test"], dataset_root)
            data_loaders = {}
            for split, samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
                dataset = WeatherDataset(samples, mode=split, image_size=image_size)
                shuffle = (split == "train")
                data_loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=False)
            print(f"train: {len(train_samples)} 个样本")
            print(f"val: {len(val_samples)} 个样本")
            print(f"test: {len(test_samples)} 个样本")
            return data_loaders, class_names, class_to_idx

    has_split_dirs = all(os.path.exists(os.path.join(dataset_root, d)) for d in ["train", "val", "test"])
    if has_split_dirs:
        data_loaders = {}
        all_paths = {"train": [], "val": [], "test": []}
        for split in ["train", "val", "test"]:
            samples, class_names, class_to_idx = build_samples_from_split(dataset_root, split)
            all_paths[split] = [p for p, _ in samples]
            dataset = WeatherDataset(samples, mode=split, image_size=image_size)
            shuffle = (split == "train")
            data_loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=False)
            print(f"{split}: {len(samples)} 个样本")
        _write_splits_json(all_paths["train"], all_paths["val"], all_paths["test"], json_path, dataset_root)
        return data_loaders, class_names, class_to_idx

    samples, class_names, class_to_idx = _build_samples_no_split(dataset_root)
    
    # 保存类别映射
    class_map_path = os.path.join(OUTPUT_DIR, "class_to_idx.json")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    json.dump(class_to_idx, open(class_map_path, "w"), indent=2, ensure_ascii=False)
    print(f"类别映射已保存到: {class_map_path}")
    
    train_samples, val_samples, test_samples = _stratified_split(samples)
    _write_splits_json([p for p, _ in train_samples], [p for p, _ in val_samples], [p for p, _ in test_samples], json_path, dataset_root)
    data_loaders = {}
    for split, samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        dataset = WeatherDataset(samples, mode=split, image_size=image_size)
        shuffle = (split == "train")
        data_loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=False)
    print(f"train: {len(train_samples)} 个样本")
    print(f"val: {len(val_samples)} 个样本")
    print(f"test: {len(test_samples)} 个样本")
    return data_loaders, class_names, class_to_idx

def create_data_loaders(samples, val_size=VAL_SIZE, batch_size=BATCH_SIZE, image_size=224):
    """
    创建数据加载器，外部进行train/val划分（兼容旧代码）
    """
    # 优先检查是否存在 splits.json 固定划分
    json_path = os.path.join("data", "splits.json")
    if os.path.exists(json_path):
        splits = _read_splits_json(json_path, DATASET_ROOT)
        if splits:
            print(f"正在使用固定划分: {json_path}")
            train_paths = splits['train']
            val_paths = splits['val']
            # 将路径转换为 (path, label) 格式
            train_samples, _, _ = _build_from_paths(train_paths, DATASET_ROOT)
            val_samples, _, _ = _build_from_paths(val_paths, DATASET_ROOT)
            
            # 创建数据集
            train_dataset = WeatherDataset(train_samples, mode='train', image_size=image_size)
            val_dataset = WeatherDataset(val_samples, mode='val', image_size=image_size)
            
            # 创建数据加载器
            train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size, 
                shuffle=True,
                num_workers=0,
                drop_last=False
            )
            
            val_loader = DataLoader(
                val_dataset, 
                batch_size=batch_size, 
                shuffle=False,
                num_workers=0,
                drop_last=False
            )
            
            return train_loader, val_loader

    # 手动实现train/val分割，替代sklearn的train_test_split
    # 1. 按类别分组
    class_to_samples = {}
    for sample in samples:
        label = sample[1]
        if label not in class_to_samples:
            class_to_samples[label] = []
        class_to_samples[label].append(sample)
    
    # 2. 对每个类别进行分层抽样
    train_samples = []
    val_samples = []
    
    # 计算每个类别需要分配到验证集的样本数
    for label, class_samples in class_to_samples.items():
        class_val_size = int(len(class_samples) * (val_size / len(samples)))
        class_val_size = max(1, class_val_size)  # 每个类别至少分配1个样本到验证集
        
        # 打乱类别内的样本
        random.shuffle(class_samples)
        
        # 分配到训练集和验证集
        val_samples.extend(class_samples[:class_val_size])
        train_samples.extend(class_samples[class_val_size:])
    
    # 打乱训练集和验证集
    random.shuffle(train_samples)
    random.shuffle(val_samples)
    
    # 限制验证集大小不超过指定值
    if len(val_samples) > val_size:
        val_samples = val_samples[:val_size]
    
    # 创建数据集，分别指定mode和image_size
    train_dataset = WeatherDataset(train_samples, mode='train', image_size=image_size)
    val_dataset = WeatherDataset(val_samples, mode='val', image_size=image_size)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0,
        drop_last=False
    )
    
    return train_loader, val_loader

def create_test_loader(samples=None, dataset_root=DATASET_ROOT, batch_size=BATCH_SIZE, image_size=224):
    """
    创建测试数据加载器
    优先尝试从 data/splits.json 读取测试集
    如果失败，且提供了 samples，则使用 samples
    """
    if samples is None:
        # Try loading from splits.json
        json_path = os.path.join("data", "splits.json")
        splits = _read_splits_json(json_path, dataset_root)
        if splits and splits["test"]:
            print(f"正在从 {json_path} 加载测试集...")
            samples, _, _ = _build_from_paths(splits["test"], dataset_root)
            print(f"成功加载测试集: {len(samples)} 个样本")
        else:
             # Fallback to dataset/test directory if exists
             test_dir = os.path.join(dataset_root, 'test')
             if os.path.exists(test_dir):
                 print(f"正在从 {test_dir} 扫描测试集...")
                 samples, _, _ = build_samples_from_split(dataset_root, 'test')
             else:
                 raise ValueError("未找到测试集数据！请确保 data/splits.json 存在或 dataset/test 目录存在，或者传入 samples 参数。")

    test_dataset = WeatherDataset(samples, mode='val', image_size=image_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return test_loader

def count_classes(class_names, samples):
    """
    统计各个类别的样本数量
    """
    # 初始化计数字典
    class_counts = {c: 0 for c in class_names}
    
    # 统计每个类别的样本数量
    for _, label in samples:
        class_counts[class_names[label]] += 1
    
    # 打印统计结果
    print("   类别样本分布:")
    for c in class_names:
        print(f"     {c}: {class_counts[c]} 个")
    
    return class_counts


if __name__ == '__main__':
    # 测试三向数据加载
    print("=== 测试三向数据加载器 ===")
    data_loaders, class_names, class_to_idx = create_data_loaders_three_way(DATASET_ROOT)
    
    print(f"\n类别信息:")
    print(f"   类别数量: {len(class_names)}")
    print(f"   类别名称: {class_names}")
    print(f"   类别映射: {class_to_idx}")
    
    # 统计每个分割的数据量
    for split, loader in data_loaders.items():
        print(f"\n{split.upper()} 集:")
        print(f"   批次数量: {len(loader)}")
        print(f"   样本总数: {len(loader.dataset)}")
        
        # 获取一个批次的数据进行测试
        sample_imgs, sample_labels = next(iter(loader))
        print(f"   样本图像形状: {sample_imgs.shape}")
        print(f"   样本标签形状: {sample_labels.shape}")
        print(f"   前5个标签: {sample_labels[:5].tolist()}")
    
    print("\n=== 三向数据加载器测试完成 ===")
