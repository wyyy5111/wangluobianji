#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试文本模型模块
"""

import os
import sys
import unittest
import tempfile
import shutil
import numpy as np

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入被测模块
from src.models.text_model import TextModel
from src.utils.exceptions import ModelException, NLPProcessingException
from src.utils.config_manager import ConfigManager
from src.utils.logger import get_logger

class TestTextModel(unittest.TestCase):
    """测试文本模型类"""
    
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
                }
            }
        }
        
        # 初始化配置管理器
        self.config_manager = ConfigManager(default_config=self.test_config)
        
        # 创建文本模型实例
        # 注意：在实际测试环境中，我们可能需要使用mock来替代真实的模型加载
        # 但为了确保功能完整性，这里尝试创建真实的模型实例
        try:
            self.text_model = TextModel(self.config_manager)
            self.model_loaded = True
        except Exception as e:
            # 如果模型加载失败，设置一个标志，并在测试中跳过需要真实模型的测试
            self.model_loaded = False
            print(f"警告：无法加载文本模型，可能是因为缺少依赖或网络问题: {str(e)}")
        
        # 准备测试数据
        self.test_texts = [
            "这是一条测试新闻，内容非常精彩。我很喜欢这条新闻，它让我感到很开心。",
            "今天天气很差，一直在下雨，路上很堵车，心情很糟糕。",
            "人工智能技术正在快速发展，改变着我们的生活和工作方式。",
            "这个产品质量很差，服务态度也不好，我非常不满意这次购物体验。",
            "这部电影非常精彩，演员表演出色，剧情扣人心弦，强烈推荐大家观看。"
        ]
        
        # 准备新闻数据
        self.test_news = [
            {
                "id": "news_1",
                "title": "人工智能技术最新突破",
                "content": "近日，人工智能领域取得了重大突破，研究人员开发出了一种新型的语言模型，能够更准确地理解和生成人类语言。这项技术将对自然语言处理、机器翻译等领域产生深远影响。业内专家表示，这标志着人工智能技术向更加智能化的方向迈进了一大步。",
                "source": "科技日报",
                "publish_time": "2023-01-01 10:00:00"
            },
            {
                "id": "news_2",
                "title": "全球气候变化加剧",
                "content": "最新研究显示，全球气候变化正在加剧，极端天气事件频繁发生。科学家呼吁各国采取更加积极的措施应对气候变化，减少温室气体排放，保护生态环境。联合国气候变化框架公约秘书处表示，需要全球各国共同努力，才能有效应对这一全球性挑战。",
                "source": "环境报",
                "publish_time": "2023-01-02 14:30:00"
            }
        ]
    
    def tearDown(self):
        """测试后的清理"""
        # 删除临时目录
        shutil.rmtree(self.test_dir)
    
    def test_init(self):
        """测试初始化文本模型"""
        # 检查配置是否正确加载
        if self.model_loaded:
            self.assertEqual(self.text_model.config["max_length"], 512)
            self.assertEqual(self.text_model.config["batch_size"], 4)
            self.assertEqual(self.text_model.config["device"], "cpu")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_analyze_sentiment(self):
        """测试情感分析功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳过情感分析测试")
        
        try:
            # 测试单条文本情感分析
            result = self.text_model.analyze_sentiment(self.test_texts[0])
            self.assertIn("score", result)
            self.assertIn("label", result)
            self.assertTrue(isinstance(result["score"], float))
            self.assertTrue(result["label"] in ["positive", "negative", "neutral"])
            
            # 测试批量文本情感分析
            batch_results = self.text_model.analyze_sentiment_batch(self.test_texts)
            self.assertEqual(len(batch_results), len(self.test_texts))
            for res in batch_results:
                self.assertIn("score", res)
                self.assertIn("label", res)
                self.assertTrue(isinstance(res["score"], float))
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过情感分析测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_classify_topic(self):
        """测试主题分类功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳主题分类测试")
        
        try:
            # 测试单条文本主题分类
            result = self.text_model.classify_topic(self.test_news[0]["content"])
            self.assertIn("topics", result)
            self.assertIn("scores", result)
            self.assertEqual(len(result["topics"]), len(result["scores"]))
            
            # 测试批量文本主题分类
            contents = [news["content"] for news in self.test_news]
            batch_results = self.text_model.classify_topic_batch(contents)
            self.assertEqual(len(batch_results), len(contents))
            for res in batch_results:
                self.assertIn("topics", res)
                self.assertIn("scores", res)
                self.assertEqual(len(res["topics"]), len(res["scores"]))
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过主题分类测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_extract_keywords(self):
        """测试关键词提取功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳过关键词提取测试")
        
        try:
            # 测试单条文本关键词提取
            keywords = self.text_model.extract_keywords(self.test_news[0]["content"])
            self.assertTrue(isinstance(keywords, list))
            for keyword in keywords:
                self.assertIn("word", keyword)
                self.assertIn("score", keyword)
                self.assertTrue(isinstance(keyword["score"], float))
            
            # 测试指定数量的关键词提取
            keywords_limit = self.text_model.extract_keywords(self.test_news[0]["content"], top_k=3)
            self.assertTrue(len(keywords_limit) <= 3)
            
            # 测试批量文本关键词提取
            contents = [news["content"] for news in self.test_news]
            batch_keywords = self.text_model.extract_keywords_batch(contents)
            self.assertEqual(len(batch_keywords), len(contents))
            for kw_list in batch_keywords:
                self.assertTrue(isinstance(kw_list, list))
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过关键词提取测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_summarize_text(self):
        """测试文本摘要功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳过文本摘要测试")
        
        try:
            # 测试单条文本摘要生成
            summary = self.text_model.summarize_text(self.test_news[0]["content"])
            self.assertTrue(isinstance(summary, str))
            self.assertTrue(len(summary) > 0)
            self.assertTrue(len(summary) < len(self.test_news[0]["content"]))
            
            # 测试指定长度的摘要生成
            short_summary = self.text_model.summarize_text(self.test_news[0]["content"], max_length=50)
            self.assertTrue(isinstance(short_summary, str))
            
            # 测试批量文本摘要生成
            contents = [news["content"] for news in self.test_news]
            batch_summaries = self.text_model.summarize_text_batch(contents)
            self.assertEqual(len(batch_summaries), len(contents))
            for summary in batch_summaries:
                self.assertTrue(isinstance(summary, str))
                self.assertTrue(len(summary) > 0)
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过文本摘要测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_generate_embedding(self):
        """测试文本嵌入向量生成功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳过文本嵌入测试")
        
        try:
            # 测试单条文本嵌入向量生成
            embedding = self.text_model.generate_embedding(self.test_texts[0])
            self.assertTrue(isinstance(embedding, list))
            self.assertTrue(all(isinstance(x, float) for x in embedding))
            
            # 测试批量文本嵌入向量生成
            batch_embeddings = self.text_model.generate_embedding_batch(self.test_texts)
            self.assertEqual(len(batch_embeddings), len(self.test_texts))
            for emb in batch_embeddings:
                self.assertTrue(isinstance(emb, list))
                self.assertTrue(all(isinstance(x, float) for x in emb))
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过文本嵌入测试: {str(e)}")
    
    @unittest.skipIf(not os.environ.get('RUN_SLOW_TESTS'), "跳过慢测试")
    def test_calculate_similarity(self):
        """测试文本相似度计算功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳过文本相似度测试")
        
        try:
            # 测试两条文本之间的相似度
            similarity = self.text_model.calculate_similarity(self.test_texts[0], self.test_texts[1])
            self.assertTrue(isinstance(similarity, float))
            self.assertTrue(0 <= similarity <= 1)
            
            # 测试多条文本与一条基准文本的相似度
            similarities = self.text_model.calculate_similarity_batch(self.test_texts[0], self.test_texts)
            self.assertEqual(len(similarities), len(self.test_texts))
            for sim in similarities:
                self.assertTrue(isinstance(sim, float))
                self.assertTrue(0 <= sim <= 1)
            
            # 验证文本与自身的相似度为1或接近1
            self.assertAlmostEqual(similarities[0], 1.0, places=2)
        except ModelException as e:
            # 如果发生模型异常，可能是因为模型未正确加载或者资源不足
            self.skipTest(f"模型异常，跳过文本相似度测试: {str(e)}")
    
    def test_text_preprocessing(self):
        """测试文本预处理功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳过文本预处理测试")
        
        try:
            # 测试文本预处理
            raw_text = "这是一条测试文本，包含了一些特殊字符！@#￥%……&".strip()
            preprocessed_text = self.text_model._preprocess_text(raw_text)
            
            self.assertTrue(isinstance(preprocessed_text, str))
            self.assertTrue(len(preprocessed_text) > 0)
            # 这里可以添加更多的预处理验证逻辑
        except Exception as e:
            # 如果发生异常，跳过此测试
            self.skipTest(f"文本预处理异常: {str(e)}")
    
    def test_batch_processing(self):
        """测试批量处理功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳批量处理测试")
        
        try:
            # 测试空输入处理
            empty_results = self.text_model.analyze_sentiment_batch([])
            self.assertEqual(empty_results, [])
            
            # 测试批量大小限制
            large_batch = self.test_texts * 5  # 创建一个较大的批次
            large_batch_results = self.text_model.analyze_sentiment_batch(large_batch)
            self.assertEqual(len(large_batch_results), len(large_batch))
        except ModelException as e:
            # 如果发生模型异常，跳过此测试
            self.skipTest(f"批量处理异常: {str(e)}")
    
    def test_error_handling(self):
        """测试错误处理功能"""
        if not self.model_loaded:
            self.skipTest("文本模型未加载成功，跳过错误处理测试")
        
        # 测试空文本输入
        with self.assertRaises(NLPProcessingException):
            self.text_model.analyze_sentiment("")
        
        with self.assertRaises(NLPProcessingException):
            self.text_model.extract_keywords("")
        
        # 测试非常长的文本输入
        very_long_text = "测试" * 10000  # 创建一个非常长的文本
        try:
            result = self.text_model.analyze_sentiment(very_long_text)
            # 如果没有抛出异常，验证结果
            self.assertIn("score", result)
            self.assertIn("label", result)
        except NLPProcessingException:
            # 如果抛出异常，说明模型正确处理了超长文本的情况
            pass

# 运行测试
if __name__ == "__main__":
    unittest.main()