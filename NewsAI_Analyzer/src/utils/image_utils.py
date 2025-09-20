#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ImageUtils模块
提供图像处理的通用工具函数
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import logging
from typing import Optional, Dict, Tuple, List
import io
import base64

class ImageUtils:
    """图像处理工具类"""
    
    @staticmethod
    def load_image(image_path: str) -> Optional[np.ndarray]:
        """加载图像"""
        try:
            if not os.path.exists(image_path):
                logging.error(f"图像文件不存在: {image_path}")
                return None
            
            # 使用OpenCV加载图像
            image = cv2.imread(image_path)
            if image is None:
                logging.error(f"无法加载图像: {image_path}")
                return None
            
            # 转换为RGB格式
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        except Exception as e:
            logging.error(f"加载图像时出错: {str(e)}")
            return None
    
    @staticmethod
    def save_image(image: np.ndarray, save_path: str, quality: int = 95) -> bool:
        """保存图像"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # 转换为BGR格式并保存
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            return cv2.imwrite(save_path, image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        except Exception as e:
            logging.error(f"保存图像时出错: {str(e)}")
            return False
    
    @staticmethod
    def resize_image(image: np.ndarray, target_size: Tuple[int, int], keep_aspect_ratio: bool = True) -> np.ndarray:
        """调整图像大小"""
        try:
            if not keep_aspect_ratio:
                # 直接调整为目标大小，不保持长宽比
                return cv2.resize(image, target_size)
            
            # 保持长宽比调整图像大小
            h, w = image.shape[:2]
            target_h, target_w = target_size
            
            # 计算缩放比例
            scale = min(target_w / w, target_h / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            
            # 调整大小
            resized = cv2.resize(image, (new_w, new_h))
            
            # 创建目标大小的空白图像并居中放置调整后的图像
            result = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
            x_offset = (target_w - new_w) // 2
            y_offset = (target_h - new_h) // 2
            result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            
            return result
        except Exception as e:
            logging.error(f"调整图像大小时出错: {str(e)}")
            return image
    
    @staticmethod
    def crop_image(image: np.ndarray, crop_box: Tuple[int, int, int, int]) -> np.ndarray:
        """裁剪图像"""
        try:
            x, y, width, height = crop_box
            h, w = image.shape[:2]
            
            # 确保裁剪框在图像范围内
            x = max(0, min(x, w))
            y = max(0, min(y, h))
            width = min(width, w - x)
            height = min(height, h - y)
            
            return image[y:y+height, x:x+width]
        except Exception as e:
            logging.error(f"裁剪图像时出错: {str(e)}")
            return image
    
    @staticmethod
    def normalize_image(image: np.ndarray, mean: List[float] = None, std: List[float] = None) -> np.ndarray:
        """标准化图像"""
        try:
            # 转换为浮点型
            image_float = image.astype(np.float32) / 255.0
            
            # 如果没有提供均值和标准差，使用常见的ImageNet的均值和标准差
            if mean is None:
                mean = [0.485, 0.456, 0.406]
            if std is None:
                std = [0.229, 0.224, 0.225]
            
            # 应用均值和标准差
            for i in range(3):
                image_float[:, :, i] = (image_float[:, :, i] - mean[i]) / std[i]
            
            return image_float
        except Exception as e:
            logging.error(f"标准化图像时出错: {str(e)}")
            return image
    
    @staticmethod
    def enhance_image(image: np.ndarray, brightness: float = 1.0, contrast: float = 1.0, sharpness: float = 1.0) -> np.ndarray:
        """增强图像（亮度、对比度、锐度）"""
        try:
            # 转换为PIL Image
            pil_image = Image.fromarray(image)
            
            # 调整亮度
            if brightness != 1.0:
                enhancer = ImageEnhance.Brightness(pil_image)
                pil_image = enhancer.enhance(brightness)
            
            # 调整对比度
            if contrast != 1.0:
                enhancer = ImageEnhance.Contrast(pil_image)
                pil_image = enhancer.enhance(contrast)
            
            # 调整锐度
            if sharpness != 1.0:
                enhancer = ImageEnhance.Sharpness(pil_image)
                pil_image = enhancer.enhance(sharpness)
            
            # 转换回numpy数组
            return np.array(pil_image)
        except Exception as e:
            logging.error(f"增强图像时出错: {str(e)}")
            return image
    
    @staticmethod
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        """将图像转换为灰度图"""
        try:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        except Exception as e:
            logging.error(f"转换为灰度图时出错: {str(e)}")
            return image
    
    @staticmethod
    def detect_faces(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """检测人脸"""
        try:
            # 加载预训练的人脸检测器
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # 转换为灰度图
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # 检测人脸
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            
            # 转换为元组列表
            return [(x, y, w, h) for (x, y, w, h) in faces]
        except Exception as e:
            logging.error(f"检测人脸时出错: {str(e)}")
            return []
    
    @staticmethod
    def image_to_base64(image: np.ndarray, format: str = 'JPEG') -> str:
        """将图像转换为base64编码"""
        try:
            # 转换为PIL Image
            pil_image = Image.fromarray(image)
            
            # 保存到内存中的字节流
            buffer = io.BytesIO()
            pil_image.save(buffer, format=format)
            
            # 编码为base64
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
        except Exception as e:
            logging.error(f"转换图像为base64时出错: {str(e)}")
            return ""
    
    @staticmethod
    def base64_to_image(base64_str: str) -> Optional[np.ndarray]:
        """将base64编码转换为图像"""
        try:
            # 解码base64
            image_data = base64.b64decode(base64_str)
            
            # 转换为PIL Image
            pil_image = Image.open(io.BytesIO(image_data))
            
            # 转换为numpy数组
            return np.array(pil_image)
        except Exception as e:
            logging.error(f"转换base64为图像时出错: {str(e)}")
            return None
    
    @staticmethod
    def blur_image(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """模糊图像"""
        try:
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        except Exception as e:
            logging.error(f"模糊图像时出错: {str(e)}")
            return image
    
    @staticmethod
    def detect_edges(image: np.ndarray, low_threshold: int = 100, high_threshold: int = 200) -> np.ndarray:
        """边缘检测"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            return cv2.Canny(gray, low_threshold, high_threshold)
        except Exception as e:
            logging.error(f"边缘检测时出错: {str(e)}")
            return image

# 为了兼容原有的导入方式，提供单独的函数

def process_image(image_path: str, target_size: Tuple[int, int] = (224, 224), normalize: bool = True) -> Optional[np.ndarray]:
    """处理图像的快捷函数"""
    try:
        # 加载图像
        image = ImageUtils.load_image(image_path)
        if image is None:
            return None
        
        # 调整大小
        image = ImageUtils.resize_image(image, target_size)
        
        # 标准化
        if normalize:
            image = ImageUtils.normalize_image(image)
        
        return image
    except Exception as e:
        logging.error(f"处理图像时出错: {str(e)}")
        return None

def preprocess_image(image_path: str, target_size: Tuple[int, int] = (224, 224), normalize: bool = True) -> Optional[np.ndarray]:
    """预处理图像的快捷函数（与process_image功能相同，用于兼容不同的导入需求）"""
    # 直接调用process_image函数，确保功能一致性
    return process_image(image_path, target_size, normalize)

def load_image(image_path: str) -> Optional[np.ndarray]:
    """加载图像的快捷函数"""
    return ImageUtils.load_image(image_path)

def save_image(image: np.ndarray, save_path: str, quality: int = 95) -> bool:
    """保存图像的快捷函数"""
    return ImageUtils.save_image(image, save_path, quality)

def resize_image(image: np.ndarray, target_size: Tuple[int, int], keep_aspect_ratio: bool = True) -> np.ndarray:
    """调整图像大小的快捷函数"""
    return ImageUtils.resize_image(image, target_size, keep_aspect_ratio)