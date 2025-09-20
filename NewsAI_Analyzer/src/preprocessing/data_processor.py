#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DataProcessor模块
负责清洗、标准化和结构化新闻数据
"""

import os
import sys
import logging
import json
import re
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from concurrent.futures import ThreadPoolExecutor

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.text_utils import clean_text, tokenize_text, remove_stopwords
from src.utils.image_utils import process_image
from src.utils.data_storage import DataStorage
from src.utils.config_loader import ConfigLoader

class DataProcessor:
    """数据处理器类，负责清洗和预处理新闻数据"""
    
    def __init__(self, config):
        """初始化数据处理器"""
        self.config = config
        self.logger = logging.getLogger("DataProcessor")
        self.data_storage = DataStorage(config)
        
        # 定义预处理配置
        self.min_content_length = self.config.get("min_content_length", 100)
        self.max_title_length = self.config.get("max_title_length", 100)
        self.date_formats = [
            '%Y-%m-%d %H:%M:%S',
            '%Y年%m月%d日 %H:%M:%S',
            '%Y-%m-%d',
            '%Y年%m月%d日',
            '%d/%m/%Y',
            '%m/%d/%Y'
        ]
        
        # 创建处理后数据的保存目录
        self.processed_data_dir = os.path.join(self.config.get("data_dir", "data"), "processed")
        os.makedirs(self.processed_data_dir, exist_ok=True)
        
        # 初始化TF-IDF向量化器
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',  # 英文停用词表
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.8
        )
    
    def clean_news_text(self, text):
        """清洗新闻文本内容"""
        if not text:
            return ""
        
        # 使用通用文本清洗函数
        cleaned_text = clean_text(text)
        
        # 移除特定的新闻文本噪声
        # 移除版权信息
        cleaned_text = re.sub(r'本文来源.*', '', cleaned_text)
        cleaned_text = re.sub(r'来源：.*', '', cleaned_text)
        cleaned_text = re.sub(r'版权所有.*', '', cleaned_text)
        
        # 移除编辑信息
        cleaned_text = re.sub(r'编辑：.*', '', cleaned_text)
        cleaned_text = re.sub(r'责任编辑：.*', '', cleaned_text)
        
        # 移除广告信息
        cleaned_text = re.sub(r'广告.*', '', cleaned_text)
        
        # 移除多余的空白字符
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        
        return cleaned_text
    
    def normalize_date(self, date_str):
        """标准化日期格式"""
        if not date_str:
            return None
        
        # 提取数字
        date_digits = re.findall(r'\d+', date_str)
        
        # 如果日期字符串太短，直接返回
        if len(date_digits) < 3:
            return None
        
        # 尝试解析不同格式的日期
        for fmt in self.date_formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        
        # 如果所有标准格式都失败，尝试从数字构造日期
        try:
            if len(date_digits) >= 3:
                # 尝试不同的年月日组合
                if len(date_digits[0]) == 4:  # YYYY MM DD
                    return datetime(int(date_digits[0]), int(date_digits[1]), int(date_digits[2]))
                elif len(date_digits[2]) == 4:  # DD MM YYYY
                    return datetime(int(date_digits[2]), int(date_digits[1]), int(date_digits[0]))
        except Exception:
            pass
        
        self.logger.warning(f"无法解析日期: {date_str}")
        return None
    
    def preprocess_single_news(self, news_data):
        """预处理单条新闻数据"""
        try:
            # 创建预处理后的数据字典
            processed_data = news_data.copy()
            
            # 清洗标题和内容
            processed_data["title"] = self.clean_news_text(news_data.get("title", ""))
            processed_data["content"] = self.clean_news_text(news_data.get("content", ""))
            
            # 过滤内容过短的新闻
            if len(processed_data["content"]) < self.min_content_length:
                self.logger.warning(f"新闻内容过短，跳过处理: {processed_data.get('title', '无标题')}")
                return None
            
            # 标准化日期
            publish_time = news_data.get("publish_time", "")
            normalized_date = self.normalize_date(publish_time)
            if normalized_date:
                processed_data["publish_time"] = normalized_date.isoformat()
            
            # 分词处理
            processed_data["tokens"] = tokenize_text(processed_data["content"])
            processed_data["tokens_without_stopwords"] = remove_stopwords(processed_data["tokens"])
            
            # 计算文本统计信息
            processed_data["word_count"] = len(processed_data["tokens"])
            processed_data["unique_word_count"] = len(set(processed_data["tokens"]))
            processed_data["sentence_count"] = len(re.split(r'[。！？.]', processed_data["content"]))
            
            # 处理图片
            if "images" in news_data and news_data["images"]:
                processed_images = []
                for img_url in news_data["images"]:
                    try:
                        img_info = process_image(img_url)
                        if img_info:
                            processed_images.append(img_info)
                    except Exception as e:
                        self.logger.error(f"处理图片失败 {img_url}: {str(e)}")
                processed_data["processed_images"] = processed_images
            
            # 添加预处理时间
            processed_data["process_time"] = datetime.now().isoformat()
            
            # 标记预处理状态
            processed_data["preprocessed"] = True
            
            return processed_data
            
        except Exception as e:
            self.logger.error(f"预处理新闻时出错: {str(e)}", exc_info=True)
            return None
    
    def process_batch(self, news_batch):
        """批量处理新闻数据"""
        processed_batch = []
        
        with ThreadPoolExecutor(max_workers=self.config.get("max_workers", 8)) as executor:
            future_to_news = {executor.submit(self.preprocess_single_news, news): i for i, news in enumerate(news_batch)}
            
            for future in future_to_news:
                try:
                    processed_news = future.result()
                    if processed_news:
                        processed_batch.append(processed_news)
                except Exception as e:
                    self.logger.error(f"处理批量新闻时出错: {str(e)}", exc_info=True)
        
        return processed_batch
    
    def process_all_data(self):
        """处理所有爬取的新闻数据"""
        self.logger.info("开始处理所有新闻数据...")
        
        # 加载原始数据
        raw_news = self.data_storage.load_all_raw_news()
        self.logger.info(f"加载了 {len(raw_news)} 条原始新闻数据")
        
        # 批量处理数据
        batch_size = self.config.get("batch_size", 100)
        total_processed = 0
        
        for i in range(0, len(raw_news), batch_size):
            batch = raw_news[i:i+batch_size]
            self.logger.info(f"处理批次 {i//batch_size + 1}/{(len(raw_news)+batch_size-1)//batch_size}")
            
            processed_batch = self.process_batch(batch)
            
            # 保存处理后的数据
            if processed_batch:
                self.data_storage.save_processed_news_batch(processed_batch)
                total_processed += len(processed_batch)
                self.logger.info(f"已处理 {total_processed} 条新闻")
        
        # 生成TF-IDF特征
        self.generate_tfidf_features()
        
        self.logger.info(f"数据预处理完成！共处理 {total_processed} 条新闻")
        
    def generate_tfidf_features(self):
        """生成TF-IDF特征"""
        self.logger.info("开始生成TF-IDF特征...")
        
        # 加载处理后的数据
        processed_news = self.data_storage.load_all_processed_news()
        
        if not processed_news:
            self.logger.warning("没有找到处理后的数据，跳过TF-IDF特征生成")
            return
        
        # 提取文本内容
        texts = [news.get("content", "") for news in processed_news]
        
        # 训练TF-IDF模型并生成特征
        try:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            
            # 保存TF-IDF模型和特征
            self.data_storage.save_tfidf_model(self.tfidf_vectorizer)
            self.data_storage.save_tfidf_features(tfidf_matrix)
            
            # 获取特征词
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            
            # 为每条新闻提取关键词
            for i, news in enumerate(processed_news):
                if i < tfidf_matrix.shape[0]:
                    # 获取当前新闻的TF-IDF向量
                    tfidf_vector = tfidf_matrix[i]
                    
                    # 提取Top N关键词
                    top_n = self.config.get("top_keywords", 10)
                    sorted_indices = tfidf_vector.toarray()[0].argsort()[::-1][:top_n]
                    keywords = [(feature_names[idx], tfidf_vector[0, idx]) for idx in sorted_indices]
                    
                    news["keywords"] = keywords
                    
                    # 更新新闻数据
                    self.data_storage.update_processed_news(news)
            
            self.logger.info("TF-IDF特征生成完成！")
            
        except Exception as e:
            self.logger.error(f"生成TF-IDF特征时出错: {str(e)}", exc_info=True)
    
    def validate_data_quality(self):
        """验证数据质量"""
        self.logger.info("开始验证数据质量...")
        
        # 加载处理后的数据
        processed_news = self.data_storage.load_all_processed_news()
        
        if not processed_news:
            self.logger.warning("没有找到处理后的数据")
            return {}
        
        # 计算数据质量指标
        quality_metrics = {
            "total_news": len(processed_news),
            "avg_title_length": 0,
            "avg_content_length": 0,
            "avg_word_count": 0,
            "sources_distribution": {},
            "categories_distribution": {},
            "date_range": {"min": None, "max": None}
        }
        
        # 统计标题和内容长度
        title_lengths = []
        content_lengths = []
        word_counts = []
        dates = []
        
        for news in processed_news:
            # 统计来源分布
            source_id = news.get("source_id", "unknown")
            quality_metrics["sources_distribution"][source_id] = \
                quality_metrics["sources_distribution"].get(source_id, 0) + 1
            
            # 统计分类分布
            category = news.get("category", "unknown")
            quality_metrics["categories_distribution"][category] = \
                quality_metrics["categories_distribution"].get(category, 0) + 1
            
            # 统计长度信息
            title_lengths.append(len(news.get("title", "")))
            content_lengths.append(len(news.get("content", "")))
            word_counts.append(news.get("word_count", 0))
            
            # 统计日期范围
            publish_time = news.get("publish_time")
            if publish_time:
                try:
                    dates.append(datetime.fromisoformat(publish_time))
                except Exception:
                    pass
        
        # 计算平均值
        if title_lengths:
            quality_metrics["avg_title_length"] = sum(title_lengths) / len(title_lengths)
        if content_lengths:
            quality_metrics["avg_content_length"] = sum(content_lengths) / len(content_lengths)
        if word_counts:
            quality_metrics["avg_word_count"] = sum(word_counts) / len(word_counts)
        
        # 计算日期范围
        if dates:
            quality_metrics["date_range"]["min"] = min(dates).isoformat()
            quality_metrics["date_range"]["max"] = max(dates).isoformat()
        
        # 保存数据质量报告
        report_path = os.path.join(self.processed_data_dir, "data_quality_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(quality_metrics, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"数据质量报告已保存到 {report_path}")
        self.logger.info(f"数据质量指标: {quality_metrics}")
        
        return quality_metrics

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "data_dir": "../../data",
        "min_content_length": 100,
        "max_workers": 4,
        "batch_size": 50,
        "top_keywords": 10
    }
    
    processor = DataProcessor(config)
    processor.process_all_data()
    processor.validate_data_quality()