#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RecommenderSystem模块
负责基于用户兴趣和行为提供个性化的新闻推荐服务
"""

import os
import sys
import logging
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict
import random
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from scipy.sparse import vstack, hstack, coo_matrix

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.data_storage import DataStorage
from src.utils.config_loader import ConfigLoader
from src.analysis.news_analyzer import NewsAnalyzer
from src.utils.text_utils import clean_text

class RecommenderSystem:
    """新闻推荐系统类，实现个性化新闻推荐功能"""
    
    def __init__(self, config):
        """初始化推荐系统"""
        self.config = config
        self.logger = logging.getLogger("RecommenderSystem")
        self.data_storage = DataStorage(config)
        
        # 推荐系统配置
        self.recommend_num = config.get("recommend_num", 20)  # 每次推荐的新闻数量
        self.max_workers = config.get("max_workers", 8)  # 并行工作线程数
        self.history_window_days = config.get("history_window_days", 30)  # 用户行为历史窗口
        self.similarity_threshold = config.get("similarity_threshold", 0.5)  # 相似度阈值
        
        # 数据缓存
        self.user_profiles = {}
        self.news_vectors = {}
        self.news_features = {}
        self.news_categories = {}
        self.category_popularity = defaultdict(int)
        
        # 初始化模型和分析器
        self.news_analyzer = NewsAnalyzer(config)
        
        # 推荐模型
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=config.get("tfidf_max_features", 5000),
            ngram_range=(1, 2),
            stop_words=config.get("stop_words", "english")
        )
        
        # 加载数据
        self.load_model_data()
        
        # 推荐结果保存路径
        self.recommendations_dir = os.path.join(
            self.config.get("data_dir", "data"), "recommendations"
        )
        os.makedirs(self.recommendations_dir, exist_ok=True)
    
    def load_model_data(self):
        """加载推荐模型所需的数据"""
        self.logger.info("正在加载推荐模型数据...")
        
        # 尝试从持久化存储加载TF-IDF模型
        tfidf_model = self.data_storage.load_tfidf_model()
        if tfidf_model:
            self.tfidf_vectorizer = tfidf_model
            self.logger.info("成功加载持久化的TF-IDF模型")
        
        # 尝试从持久化存储加载TF-IDF特征
        tfidf_features = self.data_storage.load_tfidf_features()
        if tfidf_features is not None:
            # 加载新闻ID到特征向量的映射
            processed_news = self.data_storage.load_all_processed_news()
            for i, news in enumerate(processed_news):
                if i < tfidf_features.shape[0]:
                    news_id = news.get("_id", str(hash(news.get("url", ""))))
                    self.news_vectors[news_id] = tfidf_features[i]
            self.logger.info(f"成功加载 {len(self.news_vectors)} 条新闻的TF-IDF特征向量")
        
        # 加载处理后的新闻数据
        processed_news = self.data_storage.load_all_processed_news()
        self.logger.info(f"加载了 {len(processed_news)} 条处理后的新闻数据")
        
        # 加载分析结果
        analysis_results = self.data_storage.load_all_analysis_results()
        self.logger.info(f"加载了 {len(analysis_results)} 条新闻分析结果")
        
        # 加载用户行为数据
        user_actions = self.data_storage.load_all_user_actions()
        self.logger.info(f"加载了 {len(user_actions)} 条用户行为数据")
        
        # 如果没有加载到TF-IDF特征，重新构建
        if not self.news_vectors:
            self._build_news_features(processed_news, analysis_results)
        
        # 构建用户画像
        self._build_user_profiles(user_actions)
        
        # 计算类别流行度
        self._calculate_category_popularity(processed_news)
        
        self.logger.info("推荐模型数据加载完成")
    
    def _build_news_features(self, processed_news, analysis_results):
        """构建新闻的特征向量"""
        try:
            # 准备新闻文本数据用于向量化
            news_texts = []
            news_ids = []
            
            # 创建新闻ID到分析结果的映射
            analysis_map = {result["news_id"]: result for result in analysis_results}
            
            for news in processed_news:
                news_id = news.get("_id", str(hash(news.get("url", ""))))
                news_ids.append(news_id)
                
                # 提取新闻的文本内容
                title = news.get("title", "")
                content = news.get("content", "")
                
                # 如果有分析结果，使用分析出的关键词和摘要
                if news_id in analysis_map:
                    analysis = analysis_map[news_id]
                    keywords = " ".join([kw["keyword"] for kw in analysis.get("keywords", [])])
                    summary = analysis.get("summary", "")
                    text = f"{title} {content} {keywords} {summary}"
                else:
                    text = f"{title} {content}"
                
                # 清洗文本
                text = clean_text(text)
                news_texts.append(text)
                
                # 保存新闻类别信息
                self.news_categories[news_id] = news.get("category", "未知")
            
            # 检查是否有文本数据
            if not news_texts:
                self.logger.warning("没有找到可用的新闻文本数据")
                return
            
            # 使用TF-IDF向量化
            self.logger.info("正在计算新闻文本的TF-IDF向量...")
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(news_texts)
            
            # 将向量保存到字典中
            for i, news_id in enumerate(news_ids):
                self.news_vectors[news_id] = tfidf_matrix[i]
                
                # 保存新闻特征
                if news_id in analysis_map:
                    analysis = analysis_map[news_id]
                    self.news_features[news_id] = {
                        "comprehensive_score": analysis.get("comprehensive_score", 0.0),
                        "sentiment": analysis.get("overall_sentiment", {}).get("sentiment_label", "未知"),
                        "topics": [t["topic_label"] for t in analysis.get("overall_topics", [])],
                        "keywords": [kw["keyword"] for kw in analysis.get("keywords", [])]
                    }
            
            # 持久化TF-IDF模型和特征
            self.data_storage.save_tfidf_model(self.tfidf_vectorizer)
            self.data_storage.save_tfidf_features(tfidf_matrix)
            
            self.logger.info(f"成功构建了 {len(self.news_vectors)} 条新闻的特征向量")
            
        except Exception as e:
            self.logger.error(f"构建新闻特征向量时出错: {str(e)}", exc_info=True)
    
    def _build_user_profiles(self, user_actions):
        """构建用户画像"""
        try:
            # 按用户分组行为数据
            user_actions_grouped = defaultdict(list)
            cutoff_date = datetime.now() - timedelta(days=self.history_window_days)
            
            for action in user_actions:
                # 只考虑最近N天的行为
                action_time = datetime.fromisoformat(action.get("action_time", datetime.now().isoformat()))
                if action_time >= cutoff_date:
                    user_id = action.get("user_id", "unknown")
                    user_actions_grouped[user_id].append(action)
            
            # 为每个用户构建画像
            for user_id, actions in user_actions_grouped.items():
                # 统计用户的类别偏好
                category_preference = defaultdict(int)
                topic_preference = defaultdict(int)
                sentiment_preference = defaultdict(int)
                source_preference = defaultdict(int)
                
                # 统计用户的浏览历史和点击行为
                viewed_news_ids = set()
                clicked_news_ids = set()
                
                # 计算用户行为权重
                for action in actions:
                    news_id = action.get("news_id", "")
                    action_type = action.get("action_type", "")
                    action_weight = self._get_action_weight(action_type)
                    
                    # 记录浏览和点击的新闻
                    viewed_news_ids.add(news_id)
                    if action_type in ["click", "read", "share"]:
                        clicked_news_ids.add(news_id)
                    
                    # 更新类别偏好
                    if news_id in self.news_categories:
                        category_preference[self.news_categories[news_id]] += action_weight
                    
                    # 更新主题偏好
                    if news_id in self.news_features:
                        for topic in self.news_features[news_id].get("topics", []):
                            topic_preference[topic] += action_weight * 0.3  # 主题权重较低
                        
                        # 更新情感偏好
                        sentiment = self.news_features[news_id].get("sentiment", "未知")
                        sentiment_preference[sentiment] += action_weight * 0.2  # 情感权重更低
                    
                    # 更新来源偏好
                    # 这里简化处理，假设新闻ID包含来源信息
                    # 实际应用中需要从新闻数据中获取来源
                
                # 计算用户的平均阅读时间（如果有相关数据）
                avg_read_time = 0.0
                read_time_count = 0
                
                # 创建用户画像
                user_profile = {
                    "user_id": user_id,
                    "category_preference": dict(category_preference),
                    "topic_preference": dict(topic_preference),
                    "sentiment_preference": dict(sentiment_preference),
                    "source_preference": dict(source_preference),
                    "viewed_news_count": len(viewed_news_ids),
                    "clicked_news_count": len(clicked_news_ids),
                    "avg_read_time": avg_read_time,
                    "active_days": self._calculate_active_days(actions),
                    "last_active_time": max([datetime.fromisoformat(a.get("action_time", datetime.now().isoformat())) for a in actions]),
                    "preferred_news_ids": list(clicked_news_ids)[:20]  # 最近点击的20条新闻
                }
                
                # 归一化偏好分数
                self._normalize_preferences(user_profile)
                
                # 保存用户画像
                self.user_profiles[user_id] = user_profile
            
            self.logger.info(f"成功构建了 {len(self.user_profiles)} 个用户的画像")
            
        except Exception as e:
            self.logger.error(f"构建用户画像时出错: {str(e)}", exc_info=True)
    
    def _get_action_weight(self, action_type):
        """根据行为类型返回权重"""
        weights = {
            "view": 1.0,
            "click": 3.0,
            "read": 5.0,
            "share": 8.0,
            "like": 4.0,
            "comment": 6.0,
            "collect": 7.0
        }
        return weights.get(action_type, 1.0)
    
    def _calculate_active_days(self, actions):
        """计算用户的活跃天数"""
        if not actions:
            return 0
        
        active_dates = set()
        for action in actions:
            action_time = datetime.fromisoformat(action.get("action_time", datetime.now().isoformat()))
            active_dates.add(action_time.date())
        
        return len(active_dates)
    
    def _normalize_preferences(self, user_profile):
        """归一化用户的偏好分数"""
        # 归一化类别偏好
        if user_profile["category_preference"]:
            max_score = max(user_profile["category_preference"].values())
            if max_score > 0:
                for category in user_profile["category_preference"]:
                    user_profile["category_preference"][category] /= max_score
        
        # 归一化主题偏好
        if user_profile["topic_preference"]:
            max_score = max(user_profile["topic_preference"].values())
            if max_score > 0:
                for topic in user_profile["topic_preference"]:
                    user_profile["topic_preference"][topic] /= max_score
        
        # 归一化情感偏好
        if user_profile["sentiment_preference"]:
            max_score = max(user_profile["sentiment_preference"].values())
            if max_score > 0:
                for sentiment in user_profile["sentiment_preference"]:
                    user_profile["sentiment_preference"][sentiment] /= max_score
        
        # 归一化来源偏好
        if user_profile["source_preference"]:
            max_score = max(user_profile["source_preference"].values())
            if max_score > 0:
                for source in user_profile["source_preference"]:
                    user_profile["source_preference"][source] /= max_score
    
    def _calculate_category_popularity(self, processed_news):
        """计算新闻类别的流行度"""
        try:
            # 统计每个类别的新闻数量
            category_count = defaultdict(int)
            for news in processed_news:
                category = news.get("category", "未知")
                category_count[category] += 1
            
            # 计算流行度分数（归一化）
            total_news = len(processed_news)
            for category, count in category_count.items():
                self.category_popularity[category] = count / total_news if total_news > 0 else 0
            
            self.logger.info(f"计算了 {len(self.category_popularity)} 个新闻类别的流行度")
            
        except Exception as e:
            self.logger.error(f"计算类别流行度时出错: {str(e)}", exc_info=True)
    
    def get_personalized_recommendations(self, user_id, num_recommendations=None, filter_viewed=True):
        """获取用户的个性化新闻推荐"""
        try:
            if num_recommendations is None:
                num_recommendations = self.recommend_num
            
            self.logger.info(f"为用户 {user_id} 生成 {num_recommendations} 条个性化推荐...")
            
            # 获取用户画像
            user_profile = self.user_profiles.get(user_id, None)
            
            # 如果用户画像不存在，返回热门推荐
            if not user_profile:
                self.logger.info(f"用户 {user_id} 的画像不存在，返回热门推荐")
                return self.get_trending_recommendations(num_recommendations)
            
            # 获取用户已经浏览过的新闻ID
            viewed_news_ids = set(user_profile.get("preferred_news_ids", []))
            
            # 计算所有新闻与用户的匹配度
            recommendation_scores = {}
            
            # 获取用户偏好的新闻ID
            preferred_news_ids = user_profile.get("preferred_news_ids", [])
            
            # 如果用户有偏好的新闻，使用协同过滤
            if preferred_news_ids:
                # 计算内容相似度
                content_similarities = self._calculate_content_similarities(preferred_news_ids)
                
                # 结合用户偏好计算推荐分数
                for news_id, news_vector in self.news_vectors.items():
                    # 过滤已浏览的新闻
                    if filter_viewed and news_id in viewed_news_ids:
                        continue
                    
                    # 计算新闻与用户兴趣的匹配度
                    match_score = self._calculate_user_news_match_score(user_profile, news_id)
                    
                    # 如果有内容相似度，结合相似度得分
                    if news_id in content_similarities:
                        similarity_score = content_similarities[news_id]
                        # 加权平均
                        final_score = match_score * 0.6 + similarity_score * 0.4
                    else:
                        final_score = match_score
                    
                    recommendation_scores[news_id] = final_score
            else:
                # 没有用户偏好数据，使用基于内容的推荐
                for news_id, news_vector in self.news_vectors.items():
                    # 过滤已浏览的新闻
                    if filter_viewed and news_id in viewed_news_ids:
                        continue
                    
                    # 计算新闻与用户兴趣的匹配度
                    match_score = self._calculate_user_news_match_score(user_profile, news_id)
                    recommendation_scores[news_id] = match_score
            
            # 按得分排序并选择前N条
            sorted_recommendations = sorted(
                recommendation_scores.items(), 
                key=lambda x: x[1], 
                reverse=True
            )[:num_recommendations]
            
            # 获取推荐新闻的详细信息
            recommendations = self._get_news_details([news_id for news_id, _ in sorted_recommendations])
            
            # 记录推荐结果
            self._save_recommendations(user_id, recommendations)
            
            return recommendations
            
        except Exception as e:
            self.logger.error(f"生成个性化推荐时出错: {str(e)}", exc_info=True)
            # 出错时返回热门推荐
            return self.get_trending_recommendations(num_recommendations)
    
    def _calculate_content_similarities(self, preferred_news_ids):
        """计算内容相似度"""
        try:
            # 收集用户偏好的新闻向量
            preferred_vectors = []
            valid_news_ids = []
            
            for news_id in preferred_news_ids:
                if news_id in self.news_vectors:
                    preferred_vectors.append(self.news_vectors[news_id])
                    valid_news_ids.append(news_id)
            
            if not preferred_vectors:
                return {}
            
            # 计算用户兴趣的平均向量
            user_vector = vstack(preferred_vectors).mean(axis=0)
            
            # 计算所有新闻与用户兴趣向量的相似度
            similarities = {}
            
            # 为了提高效率，这里可以分批计算
            batch_size = 1000
            news_ids = list(self.news_vectors.keys())
            
            for i in range(0, len(news_ids), batch_size):
                batch_ids = news_ids[i:i+batch_size]
                batch_vectors = [self.news_vectors[news_id] for news_id in batch_ids]
                
                # 计算批次内的相似度
                batch_matrix = vstack(batch_vectors)
                batch_similarities = cosine_similarity(user_vector, batch_matrix)[0]
                
                # 保存相似度结果
                for j, news_id in enumerate(batch_ids):
                    if batch_similarities[j] >= self.similarity_threshold:
                        similarities[news_id] = batch_similarities[j]
            
            return similarities
            
        except Exception as e:
            self.logger.error(f"计算内容相似度时出错: {str(e)}", exc_info=True)
            return {}
    
    def _calculate_user_news_match_score(self, user_profile, news_id):
        """计算用户与新闻的匹配度分数"""
        try:
            # 基础分数（新闻综合得分）
            base_score = 0.0
            if news_id in self.news_features:
                base_score = self.news_features[news_id].get("comprehensive_score", 0.0) / 10.0  # 归一化到0-1
            
            # 类别匹配分数
            category_match = 0.0
            if news_id in self.news_categories:
                category = self.news_categories[news_id]
                if category in user_profile["category_preference"]:
                    category_match = user_profile["category_preference"][category]
            
            # 主题匹配分数
            topic_match = 0.0
            if news_id in self.news_features:
                news_topics = self.news_features[news_id].get("topics", [])
                user_topics = user_profile["topic_preference"]
                
                matched_topics = [topic for topic in news_topics if topic in user_topics]
                if matched_topics:
                    topic_match = sum([user_topics[topic] for topic in matched_topics]) / len(matched_topics)
            
            # 情感匹配分数
            sentiment_match = 0.5  # 默认中性
            if news_id in self.news_features:
                news_sentiment = self.news_features[news_id].get("sentiment", "未知")
                user_sentiments = user_profile["sentiment_preference"]
                
                if news_sentiment in user_sentiments:
                    sentiment_match = user_sentiments[news_sentiment]
            
            # 类别流行度调整
            popularity_boost = 0.0
            if news_id in self.news_categories:
                category = self.news_categories[news_id]
                if category in self.category_popularity:
                    # 热门类别有小幅提升，但不超过0.1
                    popularity_boost = min(0.1, self.category_popularity[category] * 0.2)
            
            # 综合得分（加权平均）
            final_score = (
                base_score * 0.4 +
                category_match * 0.3 +
                topic_match * 0.2 +
                sentiment_match * 0.05 +
                popularity_boost * 0.05
            )
            
            return final_score
            
        except Exception as e:
            self.logger.error(f"计算用户与新闻匹配度时出错: {str(e)}", exc_info=True)
            return 0.0
    
    def get_trending_recommendations(self, num_recommendations=None):
        """获取热门新闻推荐"""
        try:
            if num_recommendations is None:
                num_recommendations = self.recommend_num
            
            self.logger.info(f"生成 {num_recommendations} 条热门推荐...")
            
            # 加载所有新闻分析结果
            analysis_results = self.data_storage.load_all_analysis_results()
            
            if not analysis_results:
                self.logger.warning("没有找到新闻分析结果，无法生成热门推荐")
                return []
            
            # 按综合得分排序
            sorted_news = sorted(
                analysis_results,
                key=lambda x: x.get("comprehensive_score", 0.0),
                reverse=True
            )[:num_recommendations]
            
            # 获取新闻详细信息
            trending_news = []
            for news in sorted_news:
                news_id = news["news_id"]
                # 从存储中获取完整的新闻数据
                full_news = self.data_storage.get_news_by_id(news_id)
                if full_news:
                    # 添加分析结果到新闻数据
                    full_news["analysis_result"] = news
                    trending_news.append(full_news)
            
            return trending_news[:num_recommendations]
            
        except Exception as e:
            self.logger.error(f"生成热门推荐时出错: {str(e)}", exc_info=True)
            return []
    
    def get_category_recommendations(self, category, num_recommendations=None):
        """获取特定类别的新闻推荐"""
        try:
            if num_recommendations is None:
                num_recommendations = self.recommend_num
            
            self.logger.info(f"生成 {category} 类别下的 {num_recommendations} 条推荐...")
            
            # 加载特定类别的新闻
            category_news = []
            
            for news_id, news_category in self.news_categories.items():
                if news_category == category:
                    news = self.data_storage.get_news_by_id(news_id)
                    if news:
                        category_news.append(news)
            
            if not category_news:
                self.logger.warning(f"没有找到 {category} 类别的新闻")
                return []
            
            # 按综合得分排序
            sorted_news = sorted(
                category_news,
                key=lambda x: self.news_features.get(x.get("_id", ""), {}).get("comprehensive_score", 0.0),
                reverse=True
            )[:num_recommendations]
            
            return sorted_news
            
        except Exception as e:
            self.logger.error(f"生成类别推荐时出错: {str(e)}", exc_info=True)
            return []
    
    def _get_news_details(self, news_ids):
        """获取新闻的详细信息"""
        try:
            news_details = []
            
            # 并行获取新闻详情以提高效率
            with ThreadPoolExecutor(max_workers=min(self.max_workers, 10)) as executor:
                future_to_news_id = {executor.submit(self.data_storage.get_news_by_id, news_id): news_id for news_id in news_ids}
                
                for future in future_to_news_id:
                    news_id = future_to_news_id[future]
                    try:
                        news = future.result()
                        if news:
                            # 添加分析结果
                            if news_id in self.news_features:
                                news["analysis_result"] = self.news_features[news_id]
                            news_details.append(news)
                    except Exception as e:
                        self.logger.error(f"获取新闻 {news_id} 详情时出错: {str(e)}", exc_info=True)
            
            # 确保返回的新闻顺序与输入的新闻ID顺序一致
            news_dict = {news.get("_id", ""): news for news in news_details}
            ordered_news = [news_dict.get(news_id, None) for news_id in news_ids]
            
            # 过滤掉None值
            ordered_news = [news for news in ordered_news if news]
            
            return ordered_news
            
        except Exception as e:
            self.logger.error(f"获取新闻详情时出错: {str(e)}", exc_info=True)
            return []
    
    def _save_recommendations(self, user_id, recommendations):
        """保存推荐结果"""
        try:
            # 创建推荐结果对象
            recommendation_data = {
                "user_id": user_id,
                "generated_at": datetime.now().isoformat(),
                "recommendations": [
                    {
                        "news_id": news.get("_id", ""),
                        "title": news.get("title", ""),
                        "url": news.get("url", ""),
                        "source": news.get("source_name", ""),
                        "category": news.get("category", ""),
                        "publish_time": news.get("publish_time", "")
                    }
                    for news in recommendations
                ],
                "total_recommendations": len(recommendations)
            }
            
            # 保存到文件
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"recommendations_{user_id}_{timestamp}.json"
            file_path = os.path.join(self.recommendations_dir, filename)
            
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(recommendation_data, f, ensure_ascii=False, indent=2)
            
            self.logger.debug(f"推荐结果已保存到 {file_path}")
            
        except Exception as e:
            self.logger.error(f"保存推荐结果时出错: {str(e)}", exc_info=True)
    
    def update_recommendations(self):
        """为所有活跃用户更新推荐结果"""
        try:
            self.logger.info("开始为所有活跃用户更新推荐结果...")
            
            # 获取活跃用户列表
            active_users = [user_id for user_id, profile in self.user_profiles.items()
                           if profile.get("viewed_news_count", 0) >= 3]  # 至少浏览过3条新闻的用户
            
            self.logger.info(f"找到 {len(active_users)} 个活跃用户")
            
            # 并行为用户生成推荐
            updated_count = 0
            
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_user = {executor.submit(self.get_personalized_recommendations, user_id): user_id for user_id in active_users}
                
                for future in future_to_user:
                    user_id = future_to_user[future]
                    try:
                        future.result()
                        updated_count += 1
                        
                        if updated_count % 20 == 0:
                            self.logger.info(f"已为 {updated_count} 个用户更新推荐结果")
                    except Exception as e:
                        self.logger.error(f"为用户 {user_id} 更新推荐结果时出错: {str(e)}", exc_info=True)
            
            self.logger.info(f"推荐结果更新完成！已为 {updated_count} 个用户生成新的推荐")
            
        except Exception as e:
            self.logger.error(f"更新推荐结果时出错: {str(e)}", exc_info=True)
    
    def evaluate_recommendations(self, test_user_actions):
        """评估推荐系统的性能"""
        try:
            self.logger.info("开始评估推荐系统性能...")
            
            if not test_user_actions:
                self.logger.warning("没有测试数据，跳过评估")
                return {}
            
            # 按用户分组测试行为数据
            user_test_actions = defaultdict(list)
            for action in test_user_actions:
                user_id = action.get("user_id", "unknown")
                user_test_actions[user_id].append(action)
            
            # 评估指标
            precision_scores = []
            recall_scores = []
            f1_scores = []
            mrr_scores = []
            
            # 对每个用户进行评估
            evaluated_users = 0
            
            for user_id, actions in user_test_actions.items():
                # 过滤出用户在测试期间点击的新闻
                clicked_news_ids = set()
                for action in actions:
                    if action.get("action_type", "") == "click":
                        clicked_news_ids.add(action.get("news_id", ""))
                
                # 如果用户没有点击任何新闻，跳过
                if not clicked_news_ids:
                    continue
                
                # 获取为该用户生成的推荐
                recommendations = self.get_personalized_recommendations(user_id, num_recommendations=20)
                
                # 如果没有为用户生成推荐，跳过
                if not recommendations:
                    continue
                
                # 计算推荐的新闻ID集合
                recommended_news_ids = set([news.get("_id", "") for news in recommendations])
                
                # 计算交集
                intersection = clicked_news_ids.intersection(recommended_news_ids)
                
                # 计算精确率
                precision = len(intersection) / len(recommended_news_ids) if recommended_news_ids else 0
                precision_scores.append(precision)
                
                # 计算召回率
                recall = len(intersection) / len(clicked_news_ids) if clicked_news_ids else 0
                recall_scores.append(recall)
                
                # 计算F1分数
                if precision + recall > 0:
                    f1 = 2 * (precision * recall) / (precision + recall)
                else:
                    f1 = 0
                f1_scores.append(f1)
                
                # 计算MRR (Mean Reciprocal Rank)
                mrr = 0.0
                for i, news in enumerate(recommendations):
                    news_id = news.get("_id", "")
                    if news_id in clicked_news_ids:
                        mrr = 1.0 / (i + 1)
                        break
                mrr_scores.append(mrr)
                
                evaluated_users += 1
            
            # 计算平均指标
            evaluation_results = {
                "evaluated_users": evaluated_users,
                "average_precision": sum(precision_scores) / len(precision_scores) if precision_scores else 0,
                "average_recall": sum(recall_scores) / len(recall_scores) if recall_scores else 0,
                "average_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0,
                "average_mrr": sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0,
                "evaluation_time": datetime.now().isoformat()
            }
            
            # 保存评估结果
            evaluation_file = os.path.join(self.recommendations_dir, "recommendation_evaluation.json")
            with open(evaluation_file, "w", encoding="utf-8") as f:
                json.dump(evaluation_results, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"推荐系统评估完成！平均精确率: {evaluation_results['average_precision']:.4f}")
            self.logger.info(f"评估结果已保存到 {evaluation_file}")
            
            return evaluation_results
            
        except Exception as e:
            self.logger.error(f"评估推荐系统时出错: {str(e)}", exc_info=True)
            return {}

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "data_dir": "../../data",
        "recommend_num": 20,
        "max_workers": 4,
        "history_window_days": 30,
        "similarity_threshold": 0.5,
        "tfidf_max_features": 5000
    }
    
    recommender = RecommenderSystem(config)
    
    # 测试个性化推荐
    # user_id = "user_001"
    # recommendations = recommender.get_personalized_recommendations(user_id)
    # print(f"为用户 {user_id} 推荐了 {len(recommendations)} 条新闻")
    # for i, news in enumerate(recommendations[:5]):
    #     print(f"{i+1}. {news.get('title', '无标题')}")
    
    # 测试热门推荐
    # trending_news = recommender.get_trending_recommendations()
    # print(f"热门推荐了 {len(trending_news)} 条新闻")
    # for i, news in enumerate(trending_news[:5]):
    #     print(f"{i+1}. {news.get('title', '无标题')}")
    
    # 测试类别推荐
    # category_news = recommender.get_category_recommendations("科技")
    # print(f"科技类别推荐了 {len(category_news)} 条新闻")
    
    # 更新所有用户的推荐
    # recommender.update_recommendations()