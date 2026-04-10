#!/usr/bin/env python3
# build_dataset.py - 将 dataset.cpp 采集的海参数据整理为 YOLO 格式（二分类）

import os
import shutil
import random
import sys

def train_test_split(items, train_ratio=0.8):
    """手动实现训练集/验证集分割"""
    random.shuffle(items)
    split_index = int(len(items) * train_ratio)
    return items[:split_index], items[split_index:]

def prepare_yolo_dataset(data_dir, output_dir, train_ratio=0.8, num_classes=2):
    """
    准备 YOLO 格式的海参数据集
    
    Args:
        data_dir: 原始数据目录，应包含 images/ 和 labels/ 子目录
        output_dir: 输出目录，将创建 images/train, images/val, labels/train, labels/val
        train_ratio: 训练集比例
        num_classes: 类别数量（此处应为 2）
    """
    images_dir = os.path.join(data_dir, "images")
    labels_dir = os.path.join(data_dir, "labels")
    
    if not os.path.exists(images_dir):
        print(f"错误: 图像目录不存在: {images_dir}")
        sys.exit(1)
    if not os.path.exists(labels_dir):
        print(f"警告: 标签目录不存在: {labels_dir}，将只处理图像（无标注）")
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(images_dir) 
                   if f.endswith(('.jpg', '.png', '.jpeg'))]
    if not image_files:
        print("错误: 没有找到任何图像文件")
        sys.exit(1)
    
    print(f"找到 {len(image_files)} 张图像")
    
    # 过滤掉没有对应标签文件的图像（可选）
    valid_images = []
    for img_file in image_files:
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(labels_dir, label_file)
        if os.path.exists(label_path):
            # 检查标签内容是否只包含 0 或 1 类（我们需要的二分类）
            with open(label_path, 'r') as f:
                lines = f.readlines()
                if lines:
                    # 获取所有类别ID
                    class_ids = [int(line.split()[0]) for line in lines if line.strip()]
                    # 如果所有类别ID都 < num_classes，则保留
                    if all(cid < num_classes for cid in class_ids):
                        valid_images.append(img_file)
                    else:
                        print(f"跳过 {img_file}: 包含超出 {num_classes-1} 的类别ID")
                else:
                    # 空标签文件，跳过
                    print(f"跳过 {img_file}: 标签文件为空")
        else:
            print(f"跳过 {img_file}: 缺少对应标签文件")
    
    if not valid_images:
        print("错误: 没有找到有效（标签符合二分类）的图像")
        sys.exit(1)
    
    print(f"有效图像数量: {len(valid_images)}")
    
    # 分割训练集和验证集
    random.seed(42)  # 固定随机种子，使结果可复现
    train_files, val_files = train_test_split(valid_images, train_ratio=train_ratio)
    
    # 创建输出目录结构
    output_images_train = os.path.join(output_dir, "images", "train")
    output_images_val = os.path.join(output_dir, "images", "val")
    output_labels_train = os.path.join(output_dir, "labels", "train")
    output_labels_val = os.path.join(output_dir, "labels", "val")
    
    for dir_path in [output_images_train, output_images_val, 
                     output_labels_train, output_labels_val]:
        os.makedirs(dir_path, exist_ok=True)
    
    # 复制文件
    for file_list, images_dest, labels_dest in [
        (train_files, output_images_train, output_labels_train),
        (val_files, output_images_val, output_labels_val)
    ]:
        for img_file in file_list:
            # 复制图像
            src_img = os.path.join(images_dir, img_file)
            dst_img = os.path.join(images_dest, img_file)
            shutil.copy2(src_img, dst_img)
            
            # 复制标签
            label_file = os.path.splitext(img_file)[0] + '.txt'
            src_label = os.path.join(labels_dir, label_file)
            dst_label = os.path.join(labels_dest, label_file)
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)
    
    # 创建数据集配置文件
    create_dataset_config(output_dir, len(train_files), len(val_files), num_classes)
    
    print("\n数据集准备完成！")
    print(f"输出目录: {os.path.abspath(output_dir)}")
    print(f"训练集: {len(train_files)} 张图像")
    print(f"验证集: {len(val_files)} 张图像")

def create_dataset_config(output_dir, train_count, val_count, num_classes):
    """创建 YOLO 数据集配置文件 (dataset.yaml)"""
    # 类别名称（与 dataset.cpp 中的前两个类对应）
    class_names = ['sea_cucumber_type1', 'sea_cucumber_type2']
    if num_classes == 2:
        names = class_names[:2]
    else:
        # 如果用户将来想用全部四类，可以在这里修改
        names = ['sea_cucumber_type1', 'sea_cucumber_type2', 
                 'sea_cucumber_type3', 'sea_cucumber_type4'][:num_classes]
    
    config_content = f"""# Sea Cucumber Dataset Configuration (YOLO format)
# Generated from dataset.cpp collected data

path: {os.path.abspath(output_dir)}
train: images/train
val: images/val

# Number of classes
nc: {num_classes}

# Class names
names: {names}

# Dataset statistics
train_count: {train_count}
val_count: {val_count}
total_count: {train_count + val_count}
"""
    
    config_path = os.path.join(output_dir, "sea_cucumber_dataset.yaml")
    with open(config_path, 'w') as f:
        f.write(config_content)
    
    print(f"数据集配置文件已保存: {config_path}")

if __name__ == "__main__":
    # 配置路径
    # dataset.cpp 默认保存路径为 ../dataset/dataset_myself
    raw_data_dir = "../dataset/dataset_myself_origin"   # 可根据实际情况修改
    output_dir = "sea_cucumber_yolo_dataset"     # 最终整理后的数据集目录
    train_ratio = 0.8
    num_classes = 2   # 只使用两个类别（type1 和 type2）
    
    # 检查原始数据是否存在
    if not os.path.exists(raw_data_dir):
        print(f"错误: 原始数据目录不存在: {raw_data_dir}")
        print("请确保已运行 dataset.cpp 采集至少一张图像，并确认路径正确。")
        sys.exit(1)
    
    # 开始整理
    prepare_yolo_dataset(raw_data_dir, output_dir, train_ratio, num_classes)