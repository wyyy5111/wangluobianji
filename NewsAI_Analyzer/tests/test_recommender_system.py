#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""测试推荐系统模块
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
from src.recommendation.recommender_system import RecommenderSystem
from src.utils.exceptions import RecommendationException
from src.utils.config_manager import ConfigManager
from src.utils.logger import get_logger

class TestRecommenderSystem(unittest.TestCase):
    """测试推荐系统类"""
    
    def setUp(self):
        """测试前的设置"""
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
        # 准备测试配置
        self.test_config = {
            "recommendation": {
                "algorithm": "tfidf_cosine",
                "num_recommendations": 10,
                "num_similar_items": 5,
                "user_profile_update_frequency": 3600,
                "feature_vector_size": 300,
                "cache_timeout": 3600,
                "popularity_window_days": 7,
                "use_embeddings": True,
                "use_content_based": True,
                "use_collaborative_filtering": False
            }
        }
        
        # 初始化配置管理器
        self.config_manager = ConfigManager(default_config=self.test_config)
        
        # 使用mock创建推荐系统实例
        with patch('src.recommendation.recommender_system.DataStorage') as mock_data_storage, \
             patch('src.recommendation.recommender_system.TextModel') as mock_text_model:
            
            # 设置mock的返回值
            self.mock_data_storage_instance = MagicMock()
            self.mock_text_model_instance = MagicMock()
            
            mock_data_storage.return_value = self.mock_data_storage_instance
            mock_text_model.return_value = self.mock_text_model_instance
            
            # 模拟获取新闻数据
            self.mock_data_storage_instance.get_processed_news_list.return_value = self._get_mock_news_data()
            
            # 模拟获取用户行为数据
            self.mock_data_storage_instance.get_user_behavior_list.return_value = self._get_mock_user_behavior_data()
            
            # 模拟生成嵌入向量
            self.mock_text_model_instance.generate_embedding.return_value = np.random.rand(300).tolist()
            
            # 模拟计算相似度
            self.mock_text_model_instance.calculate_similarity.return_value = 0.75
            
            # 创建推荐系统实例
            self.recommender_system = RecommenderSystem(self.config_manager)
        
        # 准备测试数据
        self.test_user_id = "user_1"
        self.test_news_id = "news_1"
        self.test_category = "科技"
    
    def _get_mock_news_data(self):
        """获取模拟的新闻数据"""
        return [
            {
                "id": "news_1",
                "title": "人工智能技术最新突破",
                "content_cleaned": "近日，人工智能领域取得了重大突破，研究人员开发出了一种新型的语言模型，能够更准确地理解和生成人类语言。这项技术将对自然语言处理、机器翻译等领域产生深远影响。业内专家表示，这标志着人工智能技术向更加智能化的方向迈进了一大步。",
                "source": "科技日报",
                "publish_time": "2023-01-01 10:00:00",
                "category": "科技",
                "embedding": np.random.rand(300).tolist()
            },
            {
                "id": "news_2",
                "title": "全球气候变化加剧",
                "content_cleaned": "最新研究显示，全球气候变化正在加剧，极端天气事件频繁发生。科学家呼吁各国采取更加积极的措施应对气候变化，减少温室气体排放，保护生态环境。联合国气候变化框架公约秘书处表示，需要全球各国共同努力，才能有效应对这一全球性挑战。",
                "source": "环境报",
                "publish_time": "2023-01-02 14:30:00",
                "category": "环境",
                "embedding": np.random.rand(300).tolist()
            },
            {
                "id": "news_3",
                "title": "5G技术在医疗领域的应用",
                "content_cleaned": "5G技术的快速发展为医疗领域带来了革命性的变化。远程手术、实时监护、智能诊断等应用正在改变传统的医疗模式，让优质医疗资源能够覆盖到更多地区。专家表示，5G技术与人工智能的结合将进一步推动医疗健康产业的数字化转型。",
                "source": "科技日报",
                "publish_time": "2023-01-03 09:15:00",
                "category": "科技",
                "embedding": np.random.rand(300).tolist()
            },
            {
                "id": "news_4",
                "title": "新型冠状病毒疫苗研发进展",
                "content_cleaned": "多国科研团队正在加紧研发针对新型冠状病毒的疫苗。目前已有多款疫苗进入临床试验阶段，初步结果显示出良好的安全性和有效性。世界卫生组织表示，疫苗的成功研发将是控制疫情的关键，但需要全球范围内的公平分配。",
                "source": "健康报",
                "publish_time": "2023-01-04 11:45:00",
                "category": "健康",
                "embedding": np.random.rand(300).tolist()
            },
            {
                "id": "news_5",
                "title": "量子计算研究取得重要进展",
                "content_cleaned": "量子计算领域近日取得了重要突破，研究人员成功实现了更长时间的量子比特稳定。这一进展为量子计算机的实用化迈出了关键一步。量子计算机有望在密码学、材料科学、药物研发等领域发挥重要作用。",
                "source": "科技日报",
                "publish_time": "2023-01-05 16:20:00",
                "category": "科技",
                "embedding": np.random.rand(300).tolist()
            }
        ]
    
    def _get_mock_user_behavior_data(self):
        """获取模拟的用户行为数据"""
        return [
            {
                "user_id": "user_1",
                "news_id": "news_1",
                "action": "view",
                "timestamp": "2023-01-01 11:00:00",
                "duration": 15
            },
            {
                "user_id": "user_1",
                "news_id": "news_3",
                "action": "view",
                "timestamp": "2023-01-03 10:00:00",
                "duration": 20
            },
            {
                "user_id": "user_1",
                "news_id": "news_5",
                "action": "view",
                "timestamp": "2023-01-05 17:00:00",
                "duration": 25
            },
            {
                "user_id": "user_1",
                "news_id": "news_1",
                "action": "like",
                "timestamp": "2023-01-01 11:05:00"
            },
            {
                "user_id": "user_1",
                "news_id": "news_3",
                "action": "share",
                "timestamp": "2023-01-03 10:05:00"
            }
        ]
    
    def tearDown(self):
        """测试后的清理"""
        # 删除临时目录
        shutil.rmtree(self.test_dir)
    
    def test_init(self):
        """测试初始化推荐系统"""
        # 检查配置是否正确加载
        self.assertEqual(self.recommender_system.config["algorithm"], "tfidf_cosine")
        self.assertEqual(self.recommender_system.config["num_recommendations"], 10)
        self.assertEqual(self.recommender_system.config["num_similar_items"], 5)
        self.assertTrue(self.recommender_system.config["use_content_based"])
    
    def test_build_user_profile(self):
        """测试构建用户画像功能"""
        # 调用构建用户画像方法
        user_profile = self.recommender_system.build_user_profile(self.test_user_id)
        
        # 验证结果
        self.assertIn("user_id", user_profile)
        self.assertEqual(user_profile["user_id"], self.test_user_id)
        self.assertIn("preferred_categories", user_profile)
        self.assertIn("preferred_sources", user_profile)
        self.assertIn("read_history", user_profile)
        self.assertIn("engagement_scores", user_profile)
        
        # 验证调用了数据存储的方法
        self.mock_data_storage_instance.get_user_behavior_list.assert_called_once_with(user_id=self.test_user_id)
        
        # 测试构建不存在的用户的画像
        self.mock_data_storage_instance.get_user_behavior_list.return_value = []
        new_user_profile = self.recommender_system.build_user_profile("new_user")
        self.assertIn("user_id", new_user_profile)
        self.assertEqual(new_user_profile["user_id"], "new_user")
        self.assertEqual(new_user_profile["preferred_categories"], {})
        self.assertEqual(new_user_profile["preferred_sources"], {})
    
    def test_get_personalized_recommendations(self):
        """测试获取个性化推荐功能"""
        # 调用获取个性化推荐方法
        recommendations = self.recommender_system.get_personalized_recommendations(self.test_user_id)
        
        # 验证结果
        self.assertIsInstance(recommendations, list)
        # 推荐数量应该小于等于配置的数量
        self.assertTrue(len(recommendations) <= self.config_manager.get("recommendation.num_recommendations"))
        
        # 验证每条推荐结果
        for rec in recommendations:
            self.assertIn("news_id", rec)
            self.assertIn("score", rec)
            self.assertTrue(isinstance(rec["score"], float))
    
    def test_get_personalized_recommendations_with_limit(self):
        """测试获取指定数量的个性化推荐"""
        # 调用获取个性化推荐方法，指定数量为3
        recommendations = self.recommender_system.get_personalized_recommendations(self.test_user_id, limit=3)
        
        # 验证结果数量
        self.assertEqual(len(recommendations), 3)
    
    def test_get_popular_recommendations(self):
        """测试获取热门推荐功能"""
        # 设置mock数据存储的返回值
        self.mock_data_storage_instance.get_user_behavior_list.return_value = self._get_mock_user_behavior_data()
        
        # 调用获取热门推荐方法
        popular_news = self.recommender_system.get_popular_recommendations()
        
        # 验证结果
        self.assertIsInstance(popular_news, list)
        # 推荐数量应该小于等于配置的数量
        self.assertTrue(len(popular_news) <= self.config_manager.get("recommendation.num_recommendations"))
        
        # 验证每条推荐结果
        for news in popular_news:
            self.assertIn("news_id", news)
            self.assertIn("popularity_score", news)
            self.assertTrue(isinstance(news["popularity_score"], float))
    
    def test_get_category_recommendations(self):
        """测试获取分类推荐功能"""
        # 调用获取分类推荐方法
        category_news = self.recommender_system.get_category_recommendations(self.test_category)
        
        # 验证结果
        self.assertIsInstance(category_news, list)
        # 推荐数量应该小于等于配置的数量
        self.assertTrue(len(category_news) <= self.config_manager.get("recommendation.num_recommendations"))
        
        # 验证每条推荐结果
        for news in category_news:
            self.assertIn("news_id", news)
            self.assertIn("category", news)
            self.assertEqual(news["category"], self.test_category)
    
    def test_get_similar_news(self):
        """测试获取相似新闻功能"""
        # 调用获取相似新闻方法
        similar_news = self.recommender_system.get_similar_news(self.test_news_id)
        
        # 验证结果
        self.assertIsInstance(similar_news, list)
        # 推荐数量应该小于等于配置的相似项目数量
        self.assertTrue(len(similar_news) <= self.config_manager.get("recommendation.num_similar_items"))
        
        # 验证每条推荐结果
        for news in similar_news:
            self.assertIn("news_id", news)
            self.assertIn("similarity_score", news)
            self.assertTrue(isinstance(news["similarity_score"], float))
    
    def test_calculate_content_similarity(self):
        """测试计算内容相似度功能"""
        # 获取模拟的新闻数据
        news_data = self._get_mock_news_data()
        news1 = news_data[0]
        news2 = news_data[1]
        
        # 调用计算内容相似度方法
        similarity = self.recommender_system._calculate_content_similarity(news1, news2)
        
        # 验证结果
        self.assertIsInstance(similarity, float)
        self.assertTrue(0.0 <= similarity <= 1.0)
    
    def test_update_user_profile(self):
        """测试更新用户画像功能"""
        # 准备用户行为数据
        user_behavior = {
            "user_id": self.test_user_id,
            "news_id": "news_4",
            "action": "view",
            "timestamp": "2023-01-06 09:00:00",
            "duration": 10
        }
        
        # 调用更新用户画像方法
        self.recommender_system.update_user_profile(user_behavior)
        
        # 验证调用了数据存储的方法
        self.mock_data_storage_instance.save_user_behavior.assert_called_once_with(user_behavior)
    
    def test_evaluate_recommendations(self):
        """测试评估推荐效果功能"""
        # 准备测试数据
        user_id = "user_1"
        recommendations = [
            {"news_id": "news_1", "score": 0.9},
            {"news_id": "news_3", "score": 0.85},
            {"news_id": "news_5", "score": 0.8}
        ]
        
        # 调用评估推荐效果方法
        evaluation = self.recommender_system.evaluate_recommendations(user_id, recommendations)
        
        # 验证结果
        self.assertIn("precision", evaluation)
        self.assertIn("recall", evaluation)
        self.assertIn("f1_score", evaluation)
        self.assertIn("ndcg", evaluation)
        
        # 验证调用了数据存储的方法
        self.mock_data_storage_instance.get_user_behavior_list.assert_called()
    
    def test_error_handling(self):
        """测试错误处理功能"""
        # 模拟数据存储抛出异常
        self.mock_data_storage_instance.get_processed_news_list.side_effect = Exception("数据库错误")
        
        # 应该抛出RecommendationException异常
        with self.assertRaises(RecommendationException):
            self.recommender_system.get_personalized_recommendations(self.test_user_id)
        
        # 重置mock
        self.mock_data_storage_instance.get_processed_news_list.side_effect = None
        self.mock_data_storage_instance.get_processed_news_list.return_value = self._get_mock_news_data()
        
        # 测试获取不存在的用户的推荐
        try:
            recommendations = self.recommender_system.get_personalized_recommendations("non_existent_user")
            self.assertIsInstance(recommendations, list)
        except RecommendationException:
            self.fail("get_personalized_recommendations应该处理不存在的用户")
        
        # 测试获取不存在的新闻的相似新闻
        try:
            similar_news = self.recommender_system.get_similar_news("non_existent_news")
            self.assertIsInstance(similar_news, list)
            self.assertEqual(len(similar_news), 0)
        except RecommendationException:
            self.fail("get_similar_news应该处理不存在的新闻")
    
    def test_get_recommendations_for_new_user(self):
        """测试为新用户获取推荐"""
        # 模拟新用户没有行为数据
        self.mock_data_storage_instance.get_user_behavior_list.return_value = []
        
        # 调用获取个性化推荐方法
        recommendations = self.recommender_system.get_personalized_recommendations("new_user")
        
        # 验证结果
        self.assertIsInstance(recommendations, list)
        # 应该返回热门推荐
        self.assertTrue(len(recommendations) > 0)
    
    def test_batch_recommendations(self):
        """测试批量获取推荐"""
        # 准备用户ID列表
        user_ids = ["user_1", "user_2", "user_3"]
        
        # 调用批量获取推荐方法
        batch_recommendations = self.recommender_system.get_batch_recommendations(user_ids)
        
        # 验证结果
        self.assertIsInstance(batch_recommendations, dict)
        for user_id in user_ids:
            self.assertIn(user_id, batch_recommendations)
            self.assertIsInstance(batch_recommendations[user_id], list)

# 运行测试
if __name__ == "__main__":
    unittest.main()