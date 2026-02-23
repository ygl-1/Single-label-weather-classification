import os
import json
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import random
from typing import Dict, List, Tuple

class DataAnalyzer:
    """
    数据分析师模块，负责数据统计和分析
    """
    def __init__(self, dataset_root: str):
        """
        初始化数据分析师
        
        Args:
            dataset_root: 数据集根目录路径
        """
        self.dataset_root = dataset_root
        self.class_names = []
        self.class_counts = {}
        self.total_images = 0
        self.corrupted_images = []
    
    def analyze(self) -> Dict:
        """
        分析数据集
        
        Returns:
            Dict: 数据集分析结果
        """
        print(f"开始分析数据集: {self.dataset_root}")
        
        # 扫描类别目录
        self._scan_classes()
        
        # 统计每个类别的图片数量
        self._count_images()
        
        # 检查数据完整性
        self._check_data_integrity()
        
        # 生成分析报告
        report = self._generate_report()
        
        # 保存分析报告
        self._save_report(report)
        
        print("数据集分析完成！")
        return report
    
    def _scan_classes(self):
        """
        扫描数据集目录，获取类别列表
        """
        if not os.path.exists(self.dataset_root):
            raise ValueError(f"数据集目录不存在: {self.dataset_root}")
        
        # 获取所有类别目录
        self.class_names = sorted([
            d for d in os.listdir(self.dataset_root)
            if os.path.isdir(os.path.join(self.dataset_root, d))
        ])
        
        if not self.class_names:
            raise ValueError(f"在 {self.dataset_root} 下未找到任何类别目录")
        
        print(f"发现 {len(self.class_names)} 个类别: {self.class_names}")
    
    def _count_images(self):
        """
        统计每个类别的图片数量
        """
        self.total_images = 0
        self.class_counts = {}
        
        for class_name in self.class_names:
            class_dir = os.path.join(self.dataset_root, class_name)
            image_count = 0
            
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    image_count += 1
            
            self.class_counts[class_name] = image_count
            self.total_images += image_count
            
        print(f"总图片数量: {self.total_images}")
        print("各类别图片数量:")
        for class_name, count in self.class_counts.items():
            percentage = (count / self.total_images) * 100 if self.total_images > 0 else 0
            print(f"  {class_name}: {count} ({percentage:.2f}%)")
    
    def _check_data_integrity(self):
        """
        检查数据完整性，检测损坏的图片
        """
        print("开始检查数据完整性...")
        self.corrupted_images = []
        
        for class_name in self.class_names:
            class_dir = os.path.join(self.dataset_root, class_name)
            
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    img_path = os.path.join(class_dir, fname)
                    
                    try:
                        # 尝试打开图像
                        img = Image.open(img_path)
                        img.verify()  # 验证图像完整性
                    except Exception as e:
                        print(f"⚠️  损坏的图像: {img_path} - {str(e)}")
                        self.corrupted_images.append(img_path)
        
        if self.corrupted_images:
            print(f"发现 {len(self.corrupted_images)} 个损坏的图像")
        else:
            print("所有图像都完好无损")
    
    def _generate_report(self) -> Dict:
        """
        生成数据集分析报告
        
        Returns:
            Dict: 分析报告
        """
        report = {
            "dataset_root": self.dataset_root,
            "total_images": self.total_images,
            "num_classes": len(self.class_names),
            "classes": self.class_names,
            "class_counts": self.class_counts,
            "class_percentages": {},
            "corrupted_images": self.corrupted_images,
            "num_corrupted": len(self.corrupted_images)
        }
        
        # 计算每个类别的百分比
        for class_name, count in self.class_counts.items():
            report["class_percentages"][class_name] = (
                (count / self.total_images) * 100 if self.total_images > 0 else 0
            )
        
        return report
    
    def _save_report(self, report: Dict):
        """
        保存分析报告到文件（输出到 results/datashow/报告/）
        """
        output_dir = os.path.join("results", "datashow")
        report_subdir = os.path.join(output_dir, "报告")
        os.makedirs(report_subdir, exist_ok=True)
        report_path = os.path.join(report_subdir, "数据集分析报告.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"分析报告已保存到: {report_path}")
        if self.corrupted_images:
            corrupted_path = os.path.join(report_subdir, "损坏的图像列表.json")
            with open(corrupted_path, "w", encoding="utf-8") as f:
                json.dump(self.corrupted_images, f, indent=2, ensure_ascii=False)
            print(f"损坏的图像列表已保存到: {corrupted_path}")

class Visualizer:
    """
    数据可视化模块，负责生成数据分布图表
    """
    def __init__(self, analyzer: DataAnalyzer):
        """
        初始化可视化器
        
        Args:
            analyzer: 数据分析师实例
        """
        self.analyzer = analyzer
    
    def plot_distribution(self, save_path: str = None):
        """生成数据分布条形图，保存到 results/datashow/数据分布/数据分布.png"""
        if save_path is None:
            save_path = os.path.join("results", "datashow", "数据分布", "数据分布.png")
        print("生成数据分布条形图...")
        class_names = list(self.analyzer.class_counts.keys())
        counts = list(self.analyzer.class_counts.values())
        total = self.analyzer.total_images
        percentages = [(count / total) * 100 if total > 0 else 0 for count in counts]
        plt.figure(figsize=(15, 9))
        bars = plt.bar(class_names, counts, color='skyblue')
        for bar, count, percentage in zip(bars, counts, percentages):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 5, f"{count}\n({percentage:.1f}%)", ha='center', va='bottom', fontsize=10)
        plt.title('数据集分布', fontsize=16)
        plt.xlabel('类别', fontsize=12)
        plt.ylabel('图片数量', fontsize=13)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"数据分布条形图已保存到: {save_path}")
        
        # 不显示图表（在非交互式环境中）
        # plt.show()
    
    def plot_sample_grid(self, samples_per_class: int = 4, save_path: str = None):
        """生成每个类别的样本图片网格，保存到 results/datashow/数据分布/样本网格.png"""
        if save_path is None:
            save_path = os.path.join("results", "datashow", "数据分布", "样本网格.png")
        print("生成样本图片网格...")
        
        num_classes = len(self.analyzer.class_names)
        
        # 计算网格大小
        cols = min(samples_per_class, 8)
        rows = num_classes
        
        # 设置图表大小
        plt.figure(figsize=(cols * 4, rows * 3.5))
        
        for i, class_name in enumerate(self.analyzer.class_names):
            class_dir = os.path.join(self.analyzer.dataset_root, class_name)
            
            # 获取该类别的所有图像
            images = [
                fname for fname in os.listdir(class_dir)
                if fname.lower().endswith(('.jpg', '.png', '.jpeg'))
            ]
            
            # 随机选择样本
            if len(images) > samples_per_class:
                selected_images = random.sample(images, samples_per_class)
            else:
                selected_images = images
            
            # 显示样本
            for j, img_name in enumerate(selected_images):
                img_path = os.path.join(class_dir, img_name)
                
                try:
                    img = Image.open(img_path)
                    
                    # 计算子图位置
                    ax = plt.subplot(rows, cols, i * cols + j + 1)
                    ax.imshow(img)
                    ax.axis('off')
                    
                    # 在第一个图像上显示类别名称
                    if j == 0:
                        ax.set_title(class_name, fontsize=12, fontweight='bold')
                except Exception as e:
                    print(f"无法显示图像 {img_path}: {str(e)}")
                    ax = plt.subplot(rows, cols, i * cols + j + 1)
                    ax.text(0.5, 0.5, "Error", ha='center', va='center')
                    ax.axis('off')
        
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"样本图片网格已保存到: {save_path}")

class DataShow:
    """
    数据集分析和可视化主类
    """
    def __init__(self, dataset_root: str = "data"):
        """
        初始化 DataShow
        
        Args:
            dataset_root: 数据集根目录路径
        """
        self.dataset_root = dataset_root
        self.analyzer = DataAnalyzer(dataset_root)
        self.visualizer = Visualizer(self.analyzer)
    
    def run_analysis(self):
        """
        运行完整的数据集分析和可视化
        """
        print("开始数据集分析和可视化...")
        
        # 分析数据集
        report = self.analyzer.analyze()
        
        # 生成数据分布图表
        self.visualizer.plot_distribution()
        
        # 生成样本网格
        self.visualizer.plot_sample_grid()
        
        print("数据集分析和可视化完成！")
        return report

if __name__ == "__main__":
    # 运行示例
    datashow = DataShow()
    datashow.run_analysis()
