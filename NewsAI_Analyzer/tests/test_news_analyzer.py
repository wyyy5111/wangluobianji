#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试新闻分析器模块
"""

import os
import sys
import unittest
import tempfile
import shutil
import numpy as np
from unittest.mock import patch, MagicMock

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入被测模块
from src.analysis.news_analyzer import NewsAnalyzer
from src.utils.exceptions import AnalysisException
from src.utils.config_manager import ConfigManager
from src.utils.logger import get_logger

class TestNewsAnalyzer(unittest.TestCase):
    """测试新闻分析器类"""
    
    def setUp(self):
        """测试前的设置"""
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
        # 准备测试配置
        self.test_config = {
            "model": {
                "text": {
                    "sentiment_model_path": "hfl/chinese-roberta-wwm-ext",
                    "topic_model_path": "hfl/chinese-roberta-wwm-ext",
                    "summarization_model_path": "csebuetnlp/mT5_multilingual_XLSum",
                    "embedding_model_path": "hfl/chinese-roberta-wwm-ext",
                    "max_length": 512,
                    "batch_size": 4,
                    "device": "cpu",
                    "cache_dir": os.path.join(self.test_dir, "model_cache")
                },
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
            },
            "analysis": {
                "sentiment_weight": 0.3,
                "topic_relevance_weight": 0.2,
                "keyword_quality_weight": 0.2,
                "image_content_weight": 0.15,
                "safety_score_weight": 0.15,
                "min_score": 0.0,
                "max_score": 10.0
            }
        }
        
        # 初始化配置管理器
        self.config_manager = ConfigManager(default_config=self.test_config)
        
        # 使用mock创建新闻分析器实例
        # 在实际测试中，我们可能需要使用真实的模型实例，但为了简化测试，这里使用mock
        with patch('src.analysis.news_analyzer.TextModel') as mock_text_model, \
             patch('src.analysis.news_analyzer.ImageModel') as mock_image_model, \
             patch('src.analysis.news_analyzer.DataStorage') as mock_data_storage:
            
            # 设置mock的返回值
            self.mock_text_model_instance = MagicMock()
            self.mock_image_model_instance = MagicMock()
            self.mock_data_storage_instance = MagicMock()
            
            mock_text_model.return_value = self.mock_text_model_instance
            mock_image_model.return_value = self.mock_image_model_instance
            mock_data_storage.return_value = self.mock_data_storage_instance
            
            # 模拟文本分析结果
            self.mock_text_model_instance.analyze_sentiment.return_value = {
                "score": 0.8,
                "label": "positive"
            }
            
            self.mock_text_model_instance.classify_topic.return_value = {
                "topics": ["科技", "教育"],
                "scores": [0.7, 0.3]
            }
            
            self.mock_text_model_instance.extract_keywords.return_value = [
                {"word": "测试", "score": 0.8},
                {"word": "新闻", "score": 0.7},
                {"word": "人工智能", "score": 0.9}
            ]
            
            self.mock_text_model_instance.summarize_text.return_value = "这是一条测试新闻的摘要。"
            
            # 模拟图像分析结果
            self.mock_image_model_instance.classify_image.return_value = {
                "categories": ["测试类别1", "测试类别2"],
                "scores": [0.8, 0.6]
            }
            
            self.mock_image_model_instance.detect_objects.return_value = [
                {"label": "测试对象1", "score": 0.9, "bbox": [10, 10, 100, 100]},
                {"label": "测试对象2", "score": 0.8, "bbox": [50, 50, 150, 150]}
            ]
            
            self.mock_image_model_instance.analyze_safety.return_value = {
                "safety_score": 0.95,
                "unsafe_categories": []
            }
            
            # 创建新闻分析器实例
            self.news_analyzer = NewsAnalyzer(self.config_manager)
        
        # 准备测试数据
        self.test_news = {
            "id": "news_1",
            "title": "人工智能技术最新突破",
            "content": "近日，人工智能领域取得了重大突破，研究人员开发出了一种新型的语言模型，能够更准确地理解和生成人类语言。这项技术将对自然语言处理、机器翻译等领域产生深远影响。业内专家表示，这标志着人工智能技术向更加智能化的方向迈进了一大步。",
            "source": "科技日报",
            "url": "http://example.com/news1",
            "publish_time": "2023-01-01 10:00:00",
            "crawl_time": "2023-01-01 11:00:00",
            "author": "科技记者",
            "category": "科技",
            "tags": ["人工智能", "技术突破"],
            "images": ["http://example.com/image1.jpg", "http://example.com/image2.jpg"],
            "videos": []
        }
        
        # 准备测试图像路径列表
        self.test_image_paths = ["http://example.com/image1.jpg", "http://example.com/image2.jpg"]
    
    def tearDown(self):
        """测试后的清理"""
        # 删除临时目录
        shutil.rmtree(self.test_dir)
    
    def test_init(self):
        """测试初始化新闻分析器"""
        # 检查配置是否正确加载
        self.assertEqual(self.news_analyzer.config["sentiment_weight"], 0.3)
        self.assertEqual(self.news_analyzer.config["topic_relevance_weight"], 0.2)
        self.assertEqual(self.news_analyzer.config["image_content_weight"], 0.15)
    
    def test_analyze_news(self):
        """测试分析单条新闻功能"""
        # 调用分析新闻方法
        result = self.news_analyzer.analyze_news(self.test_news)
        
        # 验证结果
        self.assertIn("id", result)
        self.assertEqual(result["id"], "news_1")
        self.assertIn("sentiment_analysis", result)
        self.assertIn("topic_classification", result)
        self.assertIn("keyword_extraction", result)
        self.assertIn("summary", result)
        self.assertIn("image_analysis", result)
        self.assertIn("publish_time", result)
        self.assertIn("analysis_time", result)
        
        # 验证调用了正确的方法
        self.mock_text_model_instance.analyze_sentiment.assert_called_once_with(self.test_news["content"])
        self.mock_text_model_instance.classify_topic.assert_called_once_with(self.test_news["content"])
        self.mock_text_model_instance.extract_keywords.assert_called_once()
        self.mock_text_model_instance.summarize_text.assert_called_once_with(self.test_news["content"])
        
        # 验证图像分析调用
        self.assertEqual(self.mock_image_model_instance.classify_image.call_count, 2)  # 两张图像
        self.assertEqual(self.mock_image_model_instance.detect_objects.call_count, 2)  # 两张图像
        self.assertEqual(self.mock_image_model_instance.analyze_safety.call_count, 2)  # 两张图像
    
    def test_analyze_news_without_images(self):
        """测试分析没有图像的新闻"""
        # 创建没有图像的新闻
        news_without_images = self.test_news.copy()
        news_without_images["images"] = []
        
        # 调用分析新闻方法
        result = self.news_analyzer.analyze_news(news_without_images)
        
        # 验证结果
        self.assertIn("id", result)
        self.assertEqual(result["id"], "news_1")
        self.assertIn("sentiment_analysis", result)
        self.assertIn("topic_classification", result)
        self.assertIn("keyword_extraction", result)
        self.assertIn("summary", result)
        self.assertIn("image_analysis", result)
        self.assertEqual(result["image_analysis"], {"status": "no_images"})
        
        # 验证没有调用图像分析方法
        self.mock_image_model_instance.classify_image.assert_not_called()
        self.mock_image_model_instance.detect_objects.assert_not_called()
        self.mock_image_model_instance.analyze_safety.assert_not_called()
    
    def test_analyze_news_with_empty_content(self):
        """测试分析内容为空的新闻"""
        # 创建内容为空的新闻
        news_with_empty_content = self.test_news.copy()
        news_with_empty_content["content"] = ""
        
        # 应该抛出AnalysisException异常
        with self.assertRaises(AnalysisException):
            self.news_analyzer.analyze_news(news_with_empty_content)
    
    def test_analyze_images(self):
        """测试分析批量图像功能"""
        # 调用分析图像方法
        results = self.news_analyzer.analyze_images(self.test_image_paths)
        
        # 验证结果
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 2)  # 两张图像的分析结果
        
        for result in results:
            self.assertIn("url", result)
            self.assertIn("classification", result)
            self.assertIn("objects", result)
            self.assertIn("safety", result)
        
        # 验证调用了正确的方法
        self.assertEqual(self.mock_image_model_instance.classify_image.call_count, 2)
        self.assertEqual(self.mock_image_model_instance.detect_objects.call_count, 2)
        self.assertEqual(self.mock_image_model_instance.analyze_safety.call_count, 2)
    
    def test_analyze_images_empty_list(self):
        """测试分析空图像列表"""
        # 调用分析图像方法
        results = self.news_analyzer.analyze_images([])
        
        # 验证结果为空列表
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 0)
        
        # 验证没有调用图像分析方法
        self.mock_image_model_instance.classify_image.assert_not_called()
        self.mock_image_model_instance.detect_objects.assert_not_called()
        self.mock_image_model_instance.analyze_safety.assert_not_called()
    
    def test_multimodal_analysis(self):
        """测试多模态分析功能"""
        # 创建一个模拟的文本嵌入和图像嵌入
        self.mock_text_model_instance.generate_embedding.return_value = [0.1, 0.2, 0.3, 0.4, 0.5]
        self.mock_image_model_instance.extract_features.return_value = [0.2, 0.3, 0.4, 0.5, 0.6]
        
        # 调用多模态分析方法
        result = self.news_analyzer.multimodal_analysis(self.test_news)
        
        # 验证结果
        self.assertIn("id", result)
        self.assertEqual(result["id"], "news_1")
        self.assertIn("text_embedding", result)
        self.assertIn("image_embeddings", result)
        self.assertIsInstance(result["image_embeddings"], list)
        self.assertEqual(len(result["image_embeddings"]), 2)  # 两张图像的嵌入
        self.assertIn("multimodal_embedding", result)
        
        # 验证调用了正确的方法
        self.mock_text_model_instance.generate_embedding.assert_called_once_with(self.test_news["content"])
        self.assertEqual(self.mock_image_model_instance.extract_features.call_count, 2)
    
    def test_calculate_comprehensive_score(self):
        """测试计算综合评分功能"""
        # 创建分析结果
        analysis_result = {
            "id": "news_1",
            "sentiment_analysis": {"score": 0.8},
            "topic_classification": {"scores": [0.7, 0.3]},
            "keyword_extraction": [{"score": 0.8}, {"score": 0.7}, {"score": 0.9}],
            "image_analysis": [
                {"classification": {"scores": [0.8, 0.6]}, "safety": {"safety_score": 0.95}},
                {"classification": {"scores": [0.9, 0.7]}, "safety": {"safety_score": 0.98}}
            ]
        }
        
        # 调用计算综合评分方法
        score = self.news_analyzer.calculate_comprehensive_score(analysis_result)
        
        # 验证结果
        self.assertIsInstance(score, float)
        self.assertTrue(0.0 <= score <= 10.0)  # 分数应该在配置的范围内
    
    def test_calculate_comprehensive_score_no_images(self):
        """测试计算没有图像的新闻的综合评分"""
        # 创建没有图像分析结果的分析结果
        analysis_result = {
            "id": "news_1",
            "sentiment_analysis": {"score": 0.8},
            "topic_classification": {"scores": [0.7, 0.3]},
            "keyword_extraction": [{"score": 0.8}, {"score": 0.7}, {"score": 0.9}],
            "image_analysis": {"status": "no_images"}
        }
        
        # 调用计算综合评分方法
        score = self.news_analyzer.calculate_comprehensive_score(analysis_result)
        
        # 验证结果
        self.assertIsInstance(score, float)
        self.assertTrue(0.0 <= score <= 10.0)
    
    def test_save_analysis_results(self):
        """测试保存分析结果功能"""
        # 创建分析结果
        analysis_result = {
            "id": "news_1",
            "sentiment_analysis": {"score": 0.8, "label": "positive"},
            "topic_classification": {"topics": ["科技", "教育"], "scores": [0.7, 0.3]},
            "keyword_extraction": [{"word": "测试", "score": 0.8}],
            "summary": "这是一条测试新闻的摘要。",
            "image_analysis": [{"url": "http://example.com/image1.jpg"}],
            "publish_time": "2023-01-01 10:00:00",
            "analysis_time": "2023-01-01 12:00:00"
        }
        
        # 调用保存分析结果方法
        self.news_analyzer.save_analysis_results(analysis_result)
        
        # 验证调用了数据存储的方法
        self.mock_data_storage_instance.save_analysis_results.assert_called_once_with(analysis_result)
    
    def test_error_handling(self):
        """测试错误处理功能"""
        # 模拟文本模型抛出异常
        self.mock_text_model_instance.analyze_sentiment.side_effect = Exception("文本分析错误")
        
        # 应该抛出AnalysisException异常
        with self.assertRaises(AnalysisException):
            self.news_analyzer.analyze_news(self.test_news)
        
        # 重置mock
        self.mock_text_model_instance.analyze_sentiment.side_effect = None
        self.mock_text_model_instance.analyze_sentiment.return_value = {"score": 0.8, "label": "positive"}
        
        # 模拟图像模型抛出异常
        self.mock_image_model_instance.classify_image.side_effect = Exception("图像分析错误")
        
        # 即使图像分析失败，也应该返回其他分析结果
        try:
            result = self.news_analyzer.analyze_news(self.test_news)
            self.assertIn("sentiment_analysis", result)
            self.assertIn("topic_classification", result)
        except AnalysisException:
            self.fail("analyze_news应该处理图像分析失败的情况")
    
    def test_analyze_news_batch(self):
        """测试批量分析新闻功能"""
        # 创建多条新闻
        news_list = [self.test_news, self.test_news.copy()]
        news_list[1]["id"] = "news_2"
        
        # 调用批量分析新闻方法
        results = self.news_analyzer.analyze_news_batch(news_list)
        
        # 验证结果
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 2)
        
        # 验证每条新闻的分析结果
        for i, result in enumerate(results):
            self.assertIn("id", result)
            self.assertEqual(result["id"], f"news_{i+1}")
            self.assertIn("sentiment_analysis", result)
            self.assertIn("topic_classification", result)
    
    def test_get_analysis_by_news_id(self):
        """测试通过新闻ID获取分析结果功能"""
        # 设置mock数据存储的返回值
        expected_result = {
            "id": "news_1",
            "sentiment_analysis": {"score": 0.8, "label": "positive"},
            "topic_classification": {"topics": ["科技", "教育"], "scores": [0.7, 0.3]}
        }
        self.mock_data_storage_instance.get_analysis_results.return_value = expected_result
        
        # 调用获取分析结果方法
        result = self.news_analyzer.get_analysis_by_news_id("news_1")
        
        # 验证结果
        self.assertEqual(result, expected_result)
        self.mock_data_storage_instance.get_analysis_results.assert_called_once_with("news_1")
        
        # 测试获取不存在的新闻分析结果
        self.mock_data_storage_instance.get_analysis_results.return_value = None
        result = self.news_analyzer.get_analysis_by_news_id("non_existent_id")
        self.assertIsNone(result)

# 运行测试
if __name__ == "__main__":
    unittest.main()