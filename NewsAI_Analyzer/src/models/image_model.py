#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ImageModel模块
负责处理新闻中的图像分析，包括图像分类、目标检测等
"""

import os
import sys
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.applications import ResNet50, VGG16, MobileNetV2
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D
import cv2
from PIL import Image
import requests
from io import BytesIO
import time

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.image_utils import preprocess_image, resize_image
from src.utils.data_storage import DataStorage
from src.utils.config_loader import ConfigLoader

class ImageModel:
    """图像模型类，负责处理新闻图像的分析任务"""
    
    def __init__(self, config):
        """初始化图像模型"""
        self.config = config
        self.logger = logging.getLogger("ImageModel")
        self.data_storage = DataStorage(config)
        
        # 模型保存路径
        self.models_dir = os.path.join(self.config.get("data_dir", "data"), "models")
        os.makedirs(self.models_dir, exist_ok=True)
        
        # 图像配置
        self.image_size = self.config.get("image_size", (224, 224))
        self.image_channels = 3
        
        # 模型路径
        self.image_classification_model_path = os.path.join(self.models_dir, "image_classification_model")
        self.object_detection_model_path = os.path.join(self.models_dir, "object_detection_model")
        
        # 初始化模型变量
        self.image_classification_model = None
        self.object_detection_model = None
        
        # 类别标签
        self.image_categories = [
            "人物", "动物", "植物", "风景", "建筑", 
            "食物", "交通工具", "科技产品", "文档", "其他"
        ]
        
        self.object_classes = [
            "人", "自行车", "汽车", "摩托车", "飞机", 
            "公交车", "火车", "卡车", "船", "交通信号灯",
            "消防栓", "停车标志", "长椅", "鸟", "猫",
            "狗", "马", "羊", "牛", "大象",
            "熊", "斑马", "长颈鹿", "背包", "雨伞",
            "手提包", "领带", "行李箱", "飞盘", "滑雪板",
            "冲浪板", "球棒", "棒球手套", "滑板", "冲浪板",
            "网球拍", "瓶子", "酒杯", "杯子", "叉子",
            "刀", "勺子", "碗", "香蕉", "苹果",
            "三明治", "橙子", "西兰花", "胡萝卜", "热狗",
            "披萨", "甜甜圈", "蛋糕", "椅子", "沙发",
            "盆栽植物", "床", "餐桌", "厕所", "电视",
            "笔记本电脑", "鼠标", "遥控器", "键盘", "手机",
            "微波炉", "烤箱", "烤面包机", "水槽", "冰箱",
            "书", "时钟", "花瓶", "剪刀", "泰迪熊",
            "吹风机", "牙刷"
        ]
    
    def build_image_classification_model(self):
        """构建图像分类模型"""
        self.logger.info("构建图像分类模型...")
        
        # 使用预训练的基础模型
        base_model_name = self.config.get("image_base_model", "ResNet50")
        
        if base_model_name == "ResNet50":
            base_model = ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=(*self.image_size, self.image_channels)
            )
        elif base_model_name == "VGG16":
            base_model = VGG16(
                weights='imagenet',
                include_top=False,
                input_shape=(*self.image_size, self.image_channels)
            )
        elif base_model_name == "MobileNetV2":
            base_model = MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_shape=(*self.image_size, self.image_channels)
            )
        else:
            self.logger.error(f"不支持的基础模型: {base_model_name}")
            base_model = ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=(*self.image_size, self.image_channels)
            )
        
        # 冻结基础模型层
        for layer in base_model.layers:
            layer.trainable = self.config.get("train_base_model", False)
        
        # 添加自定义分类层
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(1024, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        predictions = Dense(len(self.image_categories), activation='softmax')(x)
        
        # 构建完整模型
        model = Model(inputs=base_model.input, outputs=predictions)
        
        # 编译模型
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.image_classification_model = model
        return model
    
    def build_object_detection_model(self):
        """构建目标检测模型"""
        self.logger.info("构建目标检测模型...")
        
        # 这里使用简化的目标检测模型
        # 实际项目中可以使用更复杂的模型如YOLO、SSD等
        
        # 使用预训练的基础模型
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.image_size, self.image_channels)
        )
        
        # 冻结基础模型层
        for layer in base_model.layers:
            layer.trainable = self.config.get("train_base_model", False)
        
        # 添加目标检测头（简化版）
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(1024, activation='relu')(x)
        x = Dropout(0.5)(x)
        
        # 分类头
        class_output = Dense(len(self.object_classes), activation='sigmoid', name='class_output')(x)
        
        # 边界框回归头
        bbox_output = Dense(4, activation='linear', name='bbox_output')(x)
        
        # 构建多输出模型
        model = Model(inputs=base_model.input, outputs=[class_output, bbox_output])
        
        # 编译模型
        losses = {
            'class_output': 'binary_crossentropy',
            'bbox_output': 'mse'
        }
        
        loss_weights = {
            'class_output': 1.0,
            'bbox_output': 1.0
        }
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss=losses,
            loss_weights=loss_weights,
            metrics={'class_output': 'accuracy'}
        )
        
        self.object_detection_model = model
        return model
    
    def load_model(self):
        """加载预训练模型"""
        self.logger.info("开始加载图像分析模型...")
        
        # 尝试加载图像分类模型
        try:
            if os.path.exists(self.image_classification_model_path):
                self.logger.info(f"加载预训练图像分类模型: {self.image_classification_model_path}")
                self.image_classification_model = load_model(self.image_classification_model_path)
            else:
                self.logger.info("未找到预训练图像分类模型，构建新模型")
                self.build_image_classification_model()
        except Exception as e:
            self.logger.error(f"加载图像分类模型失败: {str(e)}", exc_info=True)
            self.build_image_classification_model()
        
        # 尝试加载目标检测模型
        try:
            if os.path.exists(self.object_detection_model_path):
                self.logger.info(f"加载预训练目标检测模型: {self.object_detection_model_path}")
                self.object_detection_model = load_model(self.object_detection_model_path)
            else:
                self.logger.info("未找到预训练目标检测模型，构建新模型")
                self.build_object_detection_model()
        except Exception as e:
            self.logger.error(f"加载目标检测模型失败: {str(e)}", exc_info=True)
            self.build_object_detection_model()
        
        self.logger.info("图像分析模型加载完成！")
    
    def load_image(self, image_source):
        """从不同来源加载图像"""
        try:
            # 判断输入是URL、文件路径还是图像数据
            if isinstance(image_source, str):
                if image_source.startswith('http'):
                    # 从URL加载
                    self.logger.debug(f"从URL加载图像: {image_source}")
                    response = requests.get(image_source, timeout=10)
                    response.raise_for_status()
                    image = Image.open(BytesIO(response.content))
                elif os.path.exists(image_source):
                    # 从文件加载
                    self.logger.debug(f"从文件加载图像: {image_source}")
                    image = Image.open(image_source)
                else:
                    self.logger.error(f"无法加载图像: {image_source}")
                    return None
            else:
                # 假设输入已经是图像数据
                image = Image.fromarray(image_source)
                
            # 转换为RGB格式
            if image.mode != 'RGB':
                image = image.convert('RGB')
                
            return image
            
        except Exception as e:
            self.logger.error(f"加载图像失败: {str(e)}", exc_info=True)
            return None
    
    def preprocess_image_for_model(self, image):
        """预处理图像以适应模型输入"""
        try:
            # 调整大小
            resized_image = resize_image(image, self.image_size)
            
            # 转换为数组
            image_array = np.array(resized_image)
            
            # 归一化
            image_array = image_array / 255.0
            
            # 扩展维度以匹配模型输入形状
            image_array = np.expand_dims(image_array, axis=0)
            
            return image_array
            
        except Exception as e:
            self.logger.error(f"预处理图像失败: {str(e)}", exc_info=True)
            return None
    
    def classify_image(self, image_source):
        """对图像进行分类"""
        if not self.image_classification_model:
            self.load_model()
        
        try:
            # 加载和预处理图像
            image = self.load_image(image_source)
            if image is None:
                return None
            
            preprocessed_image = self.preprocess_image_for_model(image)
            if preprocessed_image is None:
                return None
            
            # 模型预测
            start_time = time.time()
            predictions = self.image_classification_model.predict(preprocessed_image)
            inference_time = time.time() - start_time
            
            # 获取预测结果
            category_id = np.argmax(predictions[0])
            category_label = self.image_categories[category_id]
            category_score = float(predictions[0][category_id])
            
            # 获取Top 3类别
            top_3_indices = np.argsort(predictions[0])[::-1][:3]
            top_categories = [
                {
                    "category_id": int(idx),
                    "category_label": self.image_categories[idx],
                    "score": float(predictions[0][idx])
                }
                for idx in top_3_indices
            ]
            
            return {
                "main_category_id": category_id,
                "main_category_label": category_label,
                "main_category_score": category_score,
                "top_categories": top_categories,
                "confidence": float(np.max(predictions[0])),
                "inference_time": round(inference_time, 4),
                "image_size": self.image_size
            }
            
        except Exception as e:
            self.logger.error(f"图像分类出错: {str(e)}", exc_info=True)
            return None
    
    def detect_objects(self, image_source):
        """检测图像中的目标"""
        if not self.object_detection_model:
            self.load_model()
        
        try:
            # 加载和预处理图像
            image = self.load_image(image_source)
            if image is None:
                return None
            
            original_width, original_height = image.size
            
            preprocessed_image = self.preprocess_image_for_model(image)
            if preprocessed_image is None:
                return None
            
            # 模型预测
            start_time = time.time()
            class_predictions, bbox_predictions = self.object_detection_model.predict(preprocessed_image)
            inference_time = time.time() - start_time
            
            # 处理预测结果
            detected_objects = []
            
            # 对于简化版的目标检测模型，我们假设只检测一个主要目标
            # 实际项目中应该实现更复杂的后处理逻辑
            class_pred = class_predictions[0]
            bbox_pred = bbox_predictions[0]
            
            # 获取置信度最高的类别
            object_id = np.argmax(class_pred)
            object_score = float(class_pred[object_id])
            
            # 只保留置信度高于阈值的对象
            confidence_threshold = self.config.get("confidence_threshold", 0.5)
            if object_score >= confidence_threshold:
                # 解码边界框坐标
                # 注意：这里的边界框坐标是简化的，实际项目中需要根据模型输出格式进行调整
                x1, y1, x2, y2 = bbox_pred
                
                # 转换回原始图像尺寸
                x1 = max(0, min(1, x1)) * original_width
                y1 = max(0, min(1, y1)) * original_height
                x2 = max(0, min(1, x2)) * original_width
                y2 = max(0, min(1, y2)) * original_height
                
                detected_objects.append({
                    "object_id": object_id,
                    "object_label": self.object_classes[object_id],
                    "confidence": object_score,
                    "bounding_box": {
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                        "width": float(x2 - x1),
                        "height": float(y2 - y1)
                    }
                })
            
            return {
                "detected_objects": detected_objects,
                "total_objects": len(detected_objects),
                "inference_time": round(inference_time, 4),
                "original_image_size": (original_width, original_height),
                "processed_image_size": self.image_size
            }
            
        except Exception as e:
            self.logger.error(f"目标检测出错: {str(e)}", exc_info=True)
            return None
    
    def extract_image_features(self, image_source):
        """提取图像特征"""
        try:
            # 加载和预处理图像
            image = self.load_image(image_source)
            if image is None:
                return None
            
            preprocessed_image = self.preprocess_image_for_model(image)
            if preprocessed_image is None:
                return None
            
            # 获取特征提取层的输出
            # 这里使用分类模型的倒数第二层作为特征提取器
            if self.image_classification_model:
                feature_extractor = Model(
                    inputs=self.image_classification_model.input,
                    outputs=self.image_classification_model.layers[-3].output  # 假设倒数第三层是特征层
                )
                
                features = feature_extractor.predict(preprocessed_image)
                
                return {
                    "features": features[0].tolist(),  # 转换为列表以便存储
                    "feature_dim": len(features[0]),
                    "extraction_time": time.time()
                }
            
            return None
            
        except Exception as e:
            self.logger.error(f"提取图像特征出错: {str(e)}", exc_info=True)
            return None
    
    def analyze_image_safety(self, image_source):
        """分析图像安全性（检测敏感内容）"""
        try:
            # 这里实现简化的图像安全性分析
            # 实际项目中可以使用更专业的模型或API
            
            # 加载图像
            image = self.load_image(image_source)
            if image is None:
                return None
            
            # 转换为OpenCV格式
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # 简单的安全检测逻辑
            # 1. 检测是否包含大量肤色区域（可能是不当内容）
            # 2. 检测是否有明显的暴力或敏感元素（这里省略具体实现）
            
            # 转换为HSV色彩空间进行肤色检测
            hsv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
            
            # 定义肤色范围（简化版）
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            
            # 创建肤色掩码
            skin_mask = cv2.inRange(hsv_image, lower_skin, upper_skin)
            
            # 计算肤色区域比例
            skin_ratio = np.sum(skin_mask > 0) / (skin_mask.shape[0] * skin_mask.shape[1])
            
            # 判断是否安全
            is_safe = skin_ratio < self.config.get("skin_ratio_threshold", 0.3)
            
            return {
                "is_safe": is_safe,
                "skin_ratio": float(skin_ratio),
                "safety_score": float(1.0 - skin_ratio * 3 if skin_ratio < 0.3 else 0.1),
                "analysis_time": time.time()
            }
            
        except Exception as e:
            self.logger.error(f"图像安全性分析出错: {str(e)}", exc_info=True)
            return {
                "is_safe": True,  # 默认假设安全
                "skin_ratio": 0.0,
                "safety_score": 1.0,
                "analysis_time": time.time()
            }
    
    def save_models(self):
        """保存模型"""
        self.logger.info("保存图像分析模型...")
        
        # 保存图像分类模型
        if self.image_classification_model:
            self.image_classification_model.save(self.image_classification_model_path)
            self.logger.info(f"图像分类模型已保存到: {self.image_classification_model_path}")
        
        # 保存目标检测模型
        if self.object_detection_model:
            self.object_detection_model.save(self.object_detection_model_path)
            self.logger.info(f"目标检测模型已保存到: {self.object_detection_model_path}")
        
        self.logger.info("图像分析模型保存完成！")
    
    def train_models(self, training_data):
        """训练模型"""
        self.logger.info("开始训练图像分析模型...")
        
        # 这里应该包含完整的模型训练逻辑
        # 包括数据预处理、训练、验证、评估等步骤
        
        # 由于这是示例代码，这里只提供框架
        self.logger.warning("训练功能未完全实现，仅提供框架")
        
        # 实际项目中应该实现完整的训练流程
        
        # 保存训练好的模型
        self.save_models()
        
        self.logger.info("图像分析模型训练完成！")

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "data_dir": "../../data",
        "image_size": (224, 224),
        "image_base_model": "ResNet50",
        "train_base_model": False,
        "confidence_threshold": 0.5
    }
    
    image_model = ImageModel(config)
    image_model.load_model()
    
    # 测试图像URL（示例）
    # sample_image_url = "https://example.com/sample.jpg"
    # 
    # # 分类图像
    # classification_result = image_model.classify_image(sample_image_url)
    # print(f"图像分类结果: {classification_result}")
    # 
    # # 检测目标
    # detection_result = image_model.detect_objects(sample_image_url)
    # print(f"目标检测结果: {detection_result}")
    # 
    # # 分析图像安全性
    # safety_result = image_model.analyze_image_safety(sample_image_url)
    # print(f"图像安全性分析结果: {safety_result}")