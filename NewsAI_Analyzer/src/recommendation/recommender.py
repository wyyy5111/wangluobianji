#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
recommender模块
提供NewsRecommender类，用于与系统其他模块进行集成

注意：本模块实际上是对RecommenderSystem的包装，以保持API的一致性
"""

import logging

# 从recommender_system模块导入RecommenderSystem类
from .recommender_system import RecommenderSystem

# 创建日志记录器
logger = logging.getLogger("NewsRecommender")

class NewsRecommender(RecommenderSystem):
    """新闻推荐器类，是对RecommenderSystem的包装，用于与系统其他模块集成"""
    
    def __init__(self, config):
        """初始化新闻推荐器
        
        参数:
            config: 系统配置字典
        """
        # 调用父类的初始化方法
        super().__init__(config)
        logger.info("NewsRecommender初始化完成")
    
    def get_recommendations(self, user_id: str, num_recommendations: int = 10) -> list:
        """获取用户的个性化新闻推荐
        
        参数:
            user_id: 用户ID
            num_recommendations: 推荐的新闻数量
        
        返回:
            推荐的新闻列表
        """
        try:
            # 调用父类的recommend_for_user方法
            return self.recommend_for_user(user_id, num_recommendations)
        except Exception as e:
            logger.error(f"获取推荐时出错: {str(e)}")
            # 如果出错，返回热门新闻
            return self.get_hot_news(num_recommendations)
    
    def update_user_profile(self, user_id: str, news_id: str, action: str):
        """更新用户画像
        
        参数:
            user_id: 用户ID
            news_id: 新闻ID
            action: 用户行为（如'view', 'like', 'share'等）
        """
        try:
            # 记录用户行为
            self.record_user_behavior(user_id, news_id, action)
            # 更新用户画像
            self.update_user_preferences(user_id)
        except Exception as e:
            logger.error(f"更新用户画像时出错: {str(e)}")
    
    def get_similar_news(self, news_id: str, num_similar: int = 5) -> list:
        """获取与指定新闻相似的新闻
        
        参数:
            news_id: 新闻ID
            num_similar: 要获取的相似新闻数量
        
        返回:
            相似新闻的列表
        """
        try:
            return self.find_similar_news(news_id, num_similar)
        except Exception as e:
            logger.error(f"获取相似新闻时出错: {str(e)}")
            return []
    
    def get_hot_news(self, num_news: int = 10) -> list:
        """获取热门新闻
        
        参数:
            num_news: 要获取的热门新闻数量
        
        返回:
            热门新闻的列表
        """
        try:
            # 调用父类的get_trending_news方法
            return self.get_trending_news(num_news)
        except Exception as e:
            logger.error(f"获取热门新闻时出错: {str(e)}")
            return []
    
    def refresh_recommendations(self):
        """刷新推荐数据"""
        try:
            logger.info("开始刷新推荐数据...")
            # 重新加载用户配置文件
            self.load_user_profiles()
            # 重新加载新闻向量
            self.load_news_vectors()
            logger.info("推荐数据刷新完成")
        except Exception as e:
            logger.error(f"刷新推荐数据时出错: {str(e)}")

# 导出类和函数以保持API的一致性
export = NewsRecommender