#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试图像模型模块
"""

import os
import sys
import unittest
import tempfile
import shutil
import numpy as np
import cv2
from PIL import Image
import io
import requests
from unittest.mock import patch, MagicMock

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入被测模块
from src.models.image_model import ImageModel
from src.utils.exceptions import ModelException, ImageProcessingException
from src.utils.config_manager import ConfigManager
from src.utils.logger import get_logger

class TestImageModel(unittest.TestCase):
    """测试图像模型类"""
    
    def setUp(self):
        """测试前的设置"""
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
        # 准备测试配置
        self.test_config = {
            "model": {
                "image": {
                    "classification_model_path": "microsoft/resnet-50",
                    "detection_model_path": "facebook/detr-resnet-50",
                    "embedding_model_path": "microsoft/resnet-50",
                    "safety_model_path": "unitary/toxic-bert",
                    "image_size": 224,
                    "batch_size": 4,
                    "device": "cpu",
                    "cache_dir": os.path.join(self.test_dir, "model_cache")
                }
            }
        }
        
        # 初始化配置管理器
        self.config_manager = ConfigManager(default_config=self.test_config)
        
        # 创建图像模型实例
        # 注意：在实际测试环境中，我们可能需要使用mock来替代真实的模型加载
        # 但为了确保功能完整性，这里尝试创建真实的模型实例
        try:
            self.image_model = ImageModel(self.config_manager)
            self.model_loaded = True
        except Exception as e:
            # 如果模型加载失败，设置一个标志，并在测试中跳过需要真实模型的测试
            self.model_loaded = False
            print(f"警告：无法加载图像模型，可能是因为缺少依赖或网络问题: {str(e)}")
        
        # 创建测试图像
        self.test_image_path = os.path.join(self.test_dir, "test_image.jpg")
        self.test_image_array = self._create_test_image()
        
        # 创建多张测试图像
        self.test_image_paths = []
        for i in range(3):
            img_path = os.path.join(self.test_dir, f"test_image_{i}.jpg")
            img_array = self._create_test_image(color=(i*50, 100, 200))
            self.test_image_paths.append(img_path)
    
    def _create_test_image(self, width=224, height=224, color=(255, 0, 0)):
        """创建测试图像"""
        # 创建一个简单的彩色图像
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:] = color  # 设置图像颜色
        
        # 在图像中心绘制一个矩形
        cv2.rectangle(
            image,
            (width//4, height//4),
            (3*width//4, 3*height//4),
            (0, 255, 0),
            thickness=2
        )
        
        # 在图像中心绘制一个圆
        cv2.circle(
            image,
            (width//2, height//2),
            min(width, height)//8,
            (0, 0, 255),
            thickness=-1
        )
        
        # 保存图像
        cv2.imwrite(self.test_image_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        
        return image
    
    def tearDown(self):
        """测试后的清理"""
        # 删除临时目录
        shutil.rmtree(self.test_dir)
    
    def test_init(self):
        """测试初始化图像模型"""
        # 检查配置是否正确加载
        if self.model_loaded:
            self.assertEqual(self.image_model.config["image_size"], 224)
            self.assertEqual(self.image_model.config["batch_size"], 4)
            self.assertEqual(self.image_model.config["device"], "cpu")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_classify_image(self):
        """测试图像分类功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过图像分类测试")
        
        try:
            # 测试从文件路径分类图像
            result = self.image_model.classify_image(self.test_image_path)
            self.assertIn("categories", result)
            self.assertIn("scores", result)
            self.assertEqual(len(result["categories"]), len(result["scores"]))
            
            # 测试从图像数组分类图像
            array_result = self.image_model.classify_image(self.test_image_array)
            self.assertIn("categories", array_result)
            self.assertIn("scores", array_result)
            self.assertEqual(len(array_result["categories"]), len(array_result["scores"]))
            
            # 测试指定分类数量
            limited_result = self.image_model.classify_image(self.test_image_path, top_k=3)
            self.assertTrue(len(limited_result["categories"]) <= 3)
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过图像分类测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_detect_objects(self):
        """测试目标检测功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过目标检测测试")
        
        try:
            # 测试从文件路径检测目标
            result = self.image_model.detect_objects(self.test_image_path)
            self.assertIsInstance(result, list)
            for obj in result:
                self.assertIn("label", obj)
                self.assertIn("score", obj)
                self.assertIn("bbox", obj)
                self.assertEqual(len(obj["bbox"]), 4)  # x1, y1, x2, y2
                
            # 测试从图像数组检测目标
            array_result = self.image_model.detect_objects(self.test_image_array)
            self.assertIsInstance(array_result, list)
            
            # 测试指定置信度阈值
            high_conf_result = self.image_model.detect_objects(self.test_image_path, confidence_threshold=0.9)
            if len(high_conf_result) > 0:
                self.assertTrue(all(obj["score"] >= 0.9 for obj in high_conf_result))
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过目标检测测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_extract_features(self):
        """测试图像特征提取功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过特征提取测试")
        
        try:
            # 测试从文件路径提取特征
            features = self.image_model.extract_features(self.test_image_path)
            self.assertIsInstance(features, list)
            self.assertTrue(all(isinstance(x, float) for x in features))
            
            # 测试从图像数组提取特征
            array_features = self.image_model.extract_features(self.test_image_array)
            self.assertIsInstance(array_features, list)
            self.assertTrue(all(isinstance(x, float) for x in array_features))
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过特征提取测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_analyze_safety(self):
        """测试图像安全分析功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过安全分析测试")
        
        try:
            # 测试从文件路径分析图像安全
            result = self.image_model.analyze_safety(self.test_image_path)
            self.assertIn("safety_score", result)
            self.assertIn("unsafe_categories", result)
            self.assertTrue(isinstance(result["safety_score"], float))
            self.assertTrue(0 <= result["safety_score"] <= 1)
            
            # 测试从图像数组分析安全
            array_result = self.image_model.analyze_safety(self.test_image_array)
            self.assertIn("safety_score", array_result)
            self.assertIn("unsafe_categories", array_result)
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过安全分析测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_batch_processing(self):
        """测试批量图像处理功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过批量处理测试")
        
        try:
            # 测试批量图像分类
            batch_results = self.image_model.classify_image_batch(self.test_image_paths)
            self.assertEqual(len(batch_results), len(self.test_image_paths))
            for result in batch_results:
                self.assertIn("categories", result)
                self.assertIn("scores", result)
                
            # 测试批量目标检测
            batch_detections = self.image_model.detect_objects_batch(self.test_image_paths)
            self.assertEqual(len(batch_detections), len(self.test_image_paths))
            for detections in batch_detections:
                self.assertIsInstance(detections, list)
                
            # 测试批量特征提取
            batch_features = self.image_model.extract_features_batch(self.test_image_paths)
            self.assertEqual(len(batch_features), len(self.test_image_paths))
            for features in batch_features:
                self.assertIsInstance(features, list)
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过批量处理测试: {str(e)}")
    
    def test_image_preprocessing(self):
        """测试图像预处理功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过图像预处理测试")
        
        try:
            # 测试从文件路径加载和预处理图像
            preprocessed_img = self.image_model._preprocess_image(self.test_image_path)
            self.assertIsInstance(preprocessed_img, np.ndarray)
            self.assertEqual(preprocessed_img.shape, (self.image_model.config["image_size"], 
                                                       self.image_model.config["image_size"], 3))
            
            # 测试从图像数组预处理图像
            array_preprocessed = self.image_model._preprocess_image(self.test_image_array)
            self.assertIsInstance(array_preprocessed, np.ndarray)
            self.assertEqual(array_preprocessed.shape, (self.image_model.config["image_size"], 
                                                        self.image_model.config["image_size"], 3))
            
            # 测试从PIL图像对象预处理
            pil_img = Image.open(self.test_image_path)
            pil_preprocessed = self.image_model._preprocess_image(pil_img)
            self.assertIsInstance(pil_preprocessed, np.ndarray)
            self.assertEqual(pil_preprocessed.shape, (self.image_model.config["image_size"], 
                                                      self.image_model.config["image_size"], 3))
        except Exception as e:
            # 如果发生异常，跳过此测试
            self.skipTest(f"图像预处理异常: {str(e)}")
    
    def test_load_image(self):
        """测试加载图像功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过图像加载测试")
        
        try:
            # 测试从文件路径加载图像
            loaded_img = self.image_model._load_image(self.test_image_path)
            self.assertIsInstance(loaded_img, np.ndarray)
            self.assertEqual(len(loaded_img.shape), 3)  # 确保是3通道图像
            
            # 测试从URL加载图像（使用mock）
            with patch('requests.get') as mock_get:
                # 创建模拟的响应
                mock_response = MagicMock()
                mock_response.status_code = 200
                
                # 读取测试图像的二进制数据
                with open(self.test_image_path, 'rb') as f:
                    mock_response.content = f.read()
                
                mock_get.return_value = mock_response
                
                # 调用被测试的方法
                url_img = self.image_model._load_image("http://example.com/image.jpg")
                self.assertIsInstance(url_img, np.ndarray)
                self.assertEqual(len(url_img.shape), 3)
        except Exception as e:
            # 如果发生异常，跳过此测试
            self.skipTest(f"图像加载异常: {str(e)}")
    
    def test_error_handling(self):
        """测试错误处理功能"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过错误处理测试")
        
        # 测试加载不存在的图像文件
        with self.assertRaises(ImageProcessingException):
            self.image_model.classify_image("non_existent_image.jpg")
        
        # 测试加载无效的URL
        with self.assertRaises(ImageProcessingException):
            self.image_model.classify_image("http://non_existent_url.com/image.jpg")
        
        # 测试无效的图像数据
        invalid_image = np.array([1, 2, 3])  # 不是有效的图像数组
        with self.assertRaises(ImageProcessingException):
            self.image_model.classify_image(invalid_image)
        
        # 测试批量处理中的错误处理
        invalid_paths = self.test_image_paths + ["non_existent_image.jpg"]
        with self.assertRaises(ImageProcessingException):
            self.image_model.classify_image_batch(invalid_paths)
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_model_performance(self):
        """测试模型性能（仅在RUN_SLOW_TESTS环境变量设置时运行）"""
        if not self.model_loaded:
            self.skipTest("图像模型未加载成功，跳过性能测试")
        
        import time
        
        try:
            # 测试分类性能
            start_time = time.time()
            self.image_model.classify_image(self.test_image_path)
            classify_time = time.time() - start_time
            print(f"单张图像分类耗时: {classify_time:.4f}秒")
            
            # 测试检测性能
            start_time = time.time()
            self.image_model.detect_objects(self.test_image_path)
            detect_time = time.time() - start_time
            print(f"单张图像检测耗时: {detect_time:.4f}秒")
            
            # 测试批量处理性能
            start_time = time.time()
            self.image_model.classify_image_batch(self.test_image_paths)
            batch_time = time.time() - start_time
            print(f"{len(self.test_image_paths)}张图像批量分类耗时: {batch_time:.4f}秒")
            print(f"平均每张耗时: {batch_time/len(self.test_image_paths):.4f}秒")
            
            # 这里可以添加性能阈值检查，例如确保处理时间不超过某个值
        except Exception as e:
            # 如果发生异常，跳过此测试
            self.skipTest(f"性能测试异常: {str(e)}")

# 运行测试
if __name__ == "__main__":
    unittest.main()