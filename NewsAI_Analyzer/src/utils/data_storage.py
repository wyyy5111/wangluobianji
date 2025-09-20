#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DataStorage模块
负责数据的存储、读取和管理操作
"""

import os
import sys
import logging
import json
import sqlite3
import pandas as pd
from datetime import datetime
import shutil
import hashlib
from typing import List, Dict, Any, Optional, Union
import threading
import pickle
from scipy.sparse import save_npz, load_npz

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

class DataStorage:
    """数据存储类，提供统一的数据访问接口"""
    
    def __init__(self, config):
        """初始化数据存储组件"""
        self.config = config
        self.logger = logging.getLogger("DataStorage")
        
        # 数据目录配置
        self.data_dir = config.get("data_dir", "data")
        self.raw_data_dir = os.path.join(self.data_dir, "raw")
        self.processed_data_dir = os.path.join(self.data_dir, "processed")
        self.analysis_results_dir = os.path.join(self.data_dir, "analysis_results")
        self.user_actions_dir = os.path.join(self.data_dir, "user_actions")
        self.recommendations_dir = os.path.join(self.data_dir, "recommendations")
        
        # 确保目录存在
        self._ensure_directories()
        
        # 数据库配置
        self.db_path = os.path.join(self.data_dir, "news_ai.db")
        self.db_lock = threading.Lock()  # 数据库操作锁
        
        # 初始化数据库
        self._init_database()
        
        # 缓存设置
        self.enable_cache = config.get("enable_cache", True)
        self.cache_size = config.get("cache_size", 1000)
        self.cache = {}
        
        self.logger.info(f"数据存储初始化完成，数据库路径: {self.db_path}")
    
    def _ensure_directories(self):
        """确保所有必要的目录存在"""
        directories = [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.analysis_results_dir,
            self.user_actions_dir,
            self.recommendations_dir
        ]
        
        for directory in directories:
            try:
                os.makedirs(directory, exist_ok=True)
                self.logger.debug(f"确保目录存在: {directory}")
            except Exception as e:
                self.logger.error(f"创建目录 {directory} 失败: {str(e)}", exc_info=True)
    
    def _init_database(self):
        """初始化SQLite数据库"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 创建原始新闻表
                    cursor.execute('''
                    CREATE TABLE IF NOT EXISTS raw_news (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        news_id TEXT UNIQUE,
                        title TEXT,
                        content TEXT,
                        url TEXT,
                        source_name TEXT,
                        category TEXT,
                        publish_time TEXT,
                        crawl_time TEXT,
                        images TEXT,
                        meta_data TEXT
                    )
                    ''')
                    
                    # 创建处理后新闻表
                    cursor.execute('''
                    CREATE TABLE IF NOT EXISTS processed_news (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        news_id TEXT UNIQUE,
                        title TEXT,
                        content TEXT,
                        url TEXT,
                        source_name TEXT,
                        category TEXT,
                        publish_time TEXT,
                        process_time TEXT,
                        cleaned_content TEXT,
                        keywords TEXT,
                        summary TEXT,
                        processed_images TEXT,
                        features TEXT
                    )
                    ''')
                    
                    # 创建分析结果表
                    cursor.execute('''
                    CREATE TABLE IF NOT EXISTS analysis_results (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        news_id TEXT UNIQUE,
                        title TEXT,
                        url TEXT,
                        source TEXT,
                        category TEXT,
                        publish_time TEXT,
                        analysis_time TEXT,
                        text_analysis TEXT,
                        image_analysis TEXT,
                        multimodal_analysis TEXT,
                        overall_sentiment TEXT,
                        overall_topics TEXT,
                        keywords TEXT,
                        summary TEXT,
                        comprehensive_score REAL
                    )
                    ''')
                    
                    # 创建用户行为表
                    cursor.execute('''
                    CREATE TABLE IF NOT EXISTS user_actions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT,
                        news_id TEXT,
                        action_type TEXT,
                        action_time TEXT,
                        duration INTEGER,
                        ip_address TEXT,
                        user_agent TEXT
                    )
                    ''')
                    
                    # 创建用户表
                    cursor.execute('''
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT UNIQUE,
                        username TEXT,
                        email TEXT,
                        register_time TEXT,
                        last_login_time TEXT,
                        preferences TEXT
                    )
                    ''')
                    
                    # 创建索引以提高查询性能
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_raw_news_news_id ON raw_news(news_id)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_raw_news_source ON raw_news(source_name)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_raw_news_category ON raw_news(category)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_raw_news_publish_time ON raw_news(publish_time)')
                    
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_processed_news_news_id ON processed_news(news_id)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_processed_news_source ON processed_news(source_name)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_processed_news_category ON processed_news(category)')
                    
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_analysis_results_news_id ON analysis_results(news_id)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_analysis_results_score ON analysis_results(comprehensive_score)')
                    
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_actions_user_id ON user_actions(user_id)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_actions_news_id ON user_actions(news_id)')
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_actions_action_time ON user_actions(action_time)')
                    
                    cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_user_id ON users(user_id)')
                    
                    conn.commit()
                    
            self.logger.info("数据库初始化完成")
            
        except Exception as e:
            self.logger.error(f"初始化数据库失败: {str(e)}", exc_info=True)
            raise
    
    def _generate_news_id(self, url: str, title: str) -> str:
        """生成唯一的新闻ID"""
        # 使用URL和标题的哈希值生成唯一ID
        unique_str = f"{url}_{title}"
        return hashlib.md5(unique_str.encode('utf-8')).hexdigest()
    
    def _serialize_json(self, data: Any) -> str:
        """序列化JSON数据"""
        try:
            return json.dumps(data, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"序列化JSON数据失败: {str(e)}", exc_info=True)
            return ""
    
    def _deserialize_json(self, json_str: str) -> Any:
        """反序列化JSON数据"""
        try:
            if not json_str or json_str == "null" or json_str == "None":
                return None
            return json.loads(json_str)
        except Exception as e:
            self.logger.error(f"反序列化JSON数据失败: {str(e)}", exc_info=True)
            return None
    
    def save_raw_news(self, news_data: Dict[str, Any]) -> bool:
        """保存原始新闻数据"""
        try:
            # 确保news_id存在
            if "news_id" not in news_data:
                url = news_data.get("url", "")
                title = news_data.get("title", "")
                news_data["news_id"] = self._generate_news_id(url, title)
            
            # 添加爬取时间
            if "crawl_time" not in news_data:
                news_data["crawl_time"] = datetime.now().isoformat()
            
            # 序列化JSON字段
            images = self._serialize_json(news_data.get("images", []))
            meta_data = self._serialize_json(news_data.get("meta_data", {}))
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 插入或更新数据
                    cursor.execute(
                        '''
                        INSERT OR REPLACE INTO raw_news (
                            news_id, title, content, url, source_name, category, 
                            publish_time, crawl_time, images, meta_data
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''',
                        (
                            news_data["news_id"],
                            news_data.get("title", ""),
                            news_data.get("content", ""),
                            news_data.get("url", ""),
                            news_data.get("source_name", ""),
                            news_data.get("category", ""),
                            news_data.get("publish_time", ""),
                            news_data["crawl_time"],
                            images,
                            meta_data
                        )
                    )
                    
                    conn.commit()
            
            # 更新缓存
            if self.enable_cache:
                self._update_cache(f"raw_news_{news_data['news_id']}", news_data)
            
            return True
            
        except Exception as e:
            self.logger.error(f"保存原始新闻失败: {str(e)}", exc_info=True)
            return False
    
    def save_processed_news(self, news_data: Dict[str, Any]) -> bool:
        """保存处理后的新闻数据"""
        try:
            # 确保news_id存在
            if "news_id" not in news_data:
                url = news_data.get("url", "")
                title = news_data.get("title", "")
                news_data["news_id"] = self._generate_news_id(url, title)
            # 添加处理时间
            if "process_time" not in news_data:
                news_data["process_time"] = datetime.now().isoformat()
            # 序列化JSON字段
            processed_images = self._serialize_json(news_data.get("processed_images", []))
            features = self._serialize_json(news_data.get("features", {}))
            keywords = self._serialize_json(news_data.get("keywords", []))
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        '''
                        INSERT OR REPLACE INTO processed_news (
                            news_id, title, content, url, source_name, category, 
                            publish_time, process_time, cleaned_content, keywords,
                            summary, processed_images, features
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''',
                        (
                            news_data["news_id"],
                            news_data.get("title", ""),
                            news_data.get("content", ""),
                            news_data.get("url", ""),
                            news_data.get("source_name", ""),
                            news_data.get("category", ""),
                            news_data.get("publish_time", ""),
                            news_data["process_time"],
                            news_data.get("cleaned_content", ""),
                            keywords,
                            news_data.get("summary", ""),
                            processed_images,
                            features
                        )
                    )
                    conn.commit()
            if self.enable_cache:
                self._update_cache(f"processed_news_{news_data['news_id']}", news_data)
            return True
        except Exception as e:
            self.logger.error(f"保存处理后新闻失败: {str(e)}", exc_info=True)
            return False

    # 新增：批量保存处理后新闻
    def save_processed_news_batch(self, news_list: List[Dict[str, Any]]) -> int:
        """批量保存处理后的新闻，返回成功条数"""
        if not news_list:
            return 0
        success = 0
        with self.db_lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                for news_data in news_list:
                    try:
                        if "news_id" not in news_data:
                            url = news_data.get("url", "")
                            title = news_data.get("title", "")
                            news_data["news_id"] = self._generate_news_id(url, title)
                        if "process_time" not in news_data:
                            news_data["process_time"] = datetime.now().isoformat()
                        processed_images = self._serialize_json(news_data.get("processed_images", []))
                        features = self._serialize_json(news_data.get("features", {}))
                        keywords = self._serialize_json(news_data.get("keywords", []))
                        cursor.execute(
                            '''
                            INSERT OR REPLACE INTO processed_news (
                                news_id, title, content, url, source_name, category,
                                publish_time, process_time, cleaned_content, keywords,
                                summary, processed_images, features
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ''',
                            (
                                news_data["news_id"],
                                news_data.get("title", ""),
                                news_data.get("content", ""),
                                news_data.get("url", ""),
                                news_data.get("source_name", ""),
                                news_data.get("category", ""),
                                news_data.get("publish_time", ""),
                                news_data["process_time"],
                                news_data.get("cleaned_content", ""),
                                keywords,
                                news_data.get("summary", ""),
                                processed_images,
                                features
                            )
                        )
                        success += 1
                    except Exception as e:
                        self.logger.warning(f"批量保存单条失败: {e}")
                conn.commit()
        if self.enable_cache:
            for news_data in news_list:
                if "news_id" in news_data:
                    self._update_cache(f"processed_news_{news_data['news_id']}", news_data)
        return success

    # 新增：更新处理后新闻（部分字段）
    def update_processed_news(self, news_data: Dict[str, Any]) -> bool:
        """更新处理后的新闻的部分字段，如keywords、features等"""
        try:
            if "news_id" not in news_data:
                self.logger.error("update_processed_news 需要提供 news_id")
                return False
            # 读取现有记录，以保持未提供字段
            existing = None
            try:
                all_items = []
                with self.db_lock:
                    with sqlite3.connect(self.db_path) as conn:
                        conn.row_factory = sqlite3.Row
                        cur = conn.cursor()
                        cur.execute("SELECT * FROM processed_news WHERE news_id=?", (news_data["news_id"],))
                        row = cur.fetchone()
                        if row:
                            existing = dict(row)
            except Exception:
                existing = None
            payload = existing or {}
            payload.update(news_data)
            # 重新序列化字段
            processed_images = self._serialize_json(payload.get("processed_images", []))
            features = self._serialize_json(payload.get("features", {}))
            keywords = self._serialize_json(payload.get("keywords", []))
            if "process_time" not in payload:
                payload["process_time"] = datetime.now().isoformat()
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cur = conn.cursor()
                    cur.execute(
                        '''
                        INSERT OR REPLACE INTO processed_news (
                            news_id, title, content, url, source_name, category,
                            publish_time, process_time, cleaned_content, keywords,
                            summary, processed_images, features
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''',
                        (
                            payload.get("news_id"),
                            payload.get("title", ""),
                            payload.get("content", ""),
                            payload.get("url", ""),
                            payload.get("source_name", ""),
                            payload.get("category", ""),
                            payload.get("publish_time", ""),
                            payload.get("process_time"),
                            payload.get("cleaned_content", ""),
                            keywords,
                            payload.get("summary", ""),
                            processed_images,
                            features
                        )
                    )
                    conn.commit()
            if self.enable_cache:
                self._update_cache(f"processed_news_{payload['news_id']}", payload)
            return True
        except Exception as e:
            self.logger.error(f"更新处理后新闻失败: {e}", exc_info=True)
            return False

    # 新增：TF-IDF 模型与特征持久化
    def save_tfidf_model(self, vectorizer) -> bool:
        """保存已训练的 TfidfVectorizer 模型到磁盘"""
        try:
            models_dir = os.path.join(self.data_dir, "models")
            os.makedirs(models_dir, exist_ok=True)
            path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
            with open(path, "wb") as f:
                pickle.dump(vectorizer, f)
            self.logger.info(f"TF-IDF 向量器已保存: {path}")
            return True
        except Exception as e:
            self.logger.error(f"保存 TF-IDF 向量器失败: {e}", exc_info=True)
            return False

    def load_tfidf_model(self):
        """从磁盘加载 TfidfVectorizer 模型，不存在则返回 None"""
        try:
            path = os.path.join(self.data_dir, "models", "tfidf_vectorizer.pkl")
            if not os.path.exists(path):
                return None
            with open(path, "rb") as f:
                vec = pickle.load(f)
            return vec
        except Exception as e:
            self.logger.error(f"加载 TF-IDF 向量器失败: {e}", exc_info=True)
            return None

    def save_tfidf_features(self, tfidf_matrix) -> bool:
        """保存稀疏的 TF-IDF 特征矩阵为 NPZ 文件"""
        try:
            feats_dir = os.path.join(self.data_dir, "features")
            os.makedirs(feats_dir, exist_ok=True)
            path = os.path.join(feats_dir, "tfidf_features.npz")
            save_npz(path, tfidf_matrix)
            self.logger.info(f"TF-IDF 特征矩阵已保存: {path}")
            return True
        except Exception as e:
            self.logger.error(f"保存 TF-IDF 特征失败: {e}", exc_info=True)
            return False

    def load_tfidf_features(self):
        """加载 TF-IDF 特征矩阵，不存在则返回 None"""
        try:
            path = os.path.join(self.data_dir, "features", "tfidf_features.npz")
            if not os.path.exists(path):
                return None
            return load_npz(path)
        except Exception as e:
            self.logger.error(f"加载 TF-IDF 特征失败: {e}", exc_info=True)
            return None
    
    def save_analysis_result(self, analysis_result: Dict[str, Any]) -> bool:
        """保存新闻分析结果"""
        try:
            # 确保news_id存在
            if "news_id" not in analysis_result:
                self.logger.error("分析结果缺少news_id")
                return False
            
            # 序列化JSON字段
            text_analysis = self._serialize_json(analysis_result.get("text_analysis", {}))
            image_analysis = self._serialize_json(analysis_result.get("image_analysis", []))
            multimodal_analysis = self._serialize_json(analysis_result.get("multimodal_analysis", {}))
            overall_sentiment = self._serialize_json(analysis_result.get("overall_sentiment", {}))
            overall_topics = self._serialize_json(analysis_result.get("overall_topics", []))
            keywords = self._serialize_json(analysis_result.get("keywords", []))
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 插入或更新数据
                    cursor.execute(
                        '''
                        INSERT OR REPLACE INTO analysis_results (
                            news_id, title, url, source, category, publish_time,
                            analysis_time, text_analysis, image_analysis,
                            multimodal_analysis, overall_sentiment, overall_topics,
                            keywords, summary, comprehensive_score
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ''',
                        (
                            analysis_result["news_id"],
                            analysis_result.get("title", ""),
                            analysis_result.get("url", ""),
                            analysis_result.get("source", ""),
                            analysis_result.get("category", ""),
                            analysis_result.get("publish_time", ""),
                            analysis_result.get("analysis_time", datetime.now().isoformat()),
                            text_analysis,
                            image_analysis,
                            multimodal_analysis,
                            overall_sentiment,
                            overall_topics,
                            keywords,
                            analysis_result.get("summary", ""),
                            analysis_result.get("comprehensive_score", 0.0)
                        )
                    )
                    
                    conn.commit()
            
            # 更新缓存
            if self.enable_cache:
                self._update_cache(f"analysis_result_{analysis_result['news_id']}", analysis_result)
            
            return True
            
        except Exception as e:
            self.logger.error(f"保存分析结果失败: {str(e)}", exc_info=True)
            return False
    
    def save_user_action(self, action_data: Dict[str, Any]) -> bool:
        """保存用户行为数据"""
        try:
            # 确保必要字段存在
            required_fields = ['user_id', 'news_id', 'action_type']
            for field in required_fields:
                if field not in action_data:
                    self.logger.error(f"用户行为数据缺少必要字段: {field}")
                    return False
            
            # 添加时间戳
            if "action_time" not in action_data:
                action_data["action_time"] = datetime.now().isoformat()
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 插入数据
                    cursor.execute(
                        '''
                        INSERT INTO user_actions (
                            user_id, news_id, action_type, action_time, duration,
                            ip_address, user_agent
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        ''',
                        (
                            action_data["user_id"],
                            action_data["news_id"],
                            action_data["action_type"],
                            action_data["action_time"],
                            action_data.get("duration", 0),
                            action_data.get("ip_address", ""),
                            action_data.get("user_agent", "")
                        )
                    )
                    
                    conn.commit()
            
            return True
            
        except Exception as e:
            self.logger.error(f"保存用户行为数据失败: {str(e)}", exc_info=True)
            return False
    
    def save_user(self, user_data: Dict[str, Any]) -> bool:
        """保存用户数据"""
        try:
            # 确保user_id存在
            if "user_id" not in user_data:
                self.logger.error("用户数据缺少user_id")
                return False
            
            # 添加注册时间
            if "register_time" not in user_data:
                user_data["register_time"] = datetime.now().isoformat()
            
            # 序列化用户偏好
            preferences = self._serialize_json(user_data.get("preferences", {}))
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 插入或更新数据
                    cursor.execute(
                        '''
                        INSERT OR REPLACE INTO users (
                            user_id, username, email, register_time, last_login_time, preferences
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ''',
                        (
                            user_data["user_id"],
                            user_data.get("username", ""),
                            user_data.get("email", ""),
                            user_data["register_time"],
                            user_data.get("last_login_time", user_data["register_time"]),
                            preferences
                        )
                    )
                    
                    conn.commit()
            
            return True
            
        except Exception as e:
            self.logger.error(f"保存用户数据失败: {str(e)}", exc_info=True)
            return False
    
    def get_news_by_id(self, news_id: str, data_type: str = "processed") -> Optional[Dict[str, Any]]:
        """根据ID获取新闻数据"""
        try:
            # 检查缓存
            cache_key = f"{data_type}_news_{news_id}"
            if self.enable_cache and cache_key in self.cache:
                return self.cache[cache_key]
            
            table_name = "raw_news" if data_type == "raw" else "processed_news"
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 查询新闻数据
                    cursor.execute(f"SELECT * FROM {table_name} WHERE news_id = ?", (news_id,))
                    row = cursor.fetchone()
                    
                    if not row:
                        return None
                    
                    # 转换为字典
                    news_data = dict(row)
                    
                    # 反序列化JSON字段
                    if data_type == "raw":
                        news_data["images"] = self._deserialize_json(news_data.get("images", ""))
                        news_data["meta_data"] = self._deserialize_json(news_data.get("meta_data", ""))
                    else:
                        news_data["processed_images"] = self._deserialize_json(news_data.get("processed_images", ""))
                        news_data["features"] = self._deserialize_json(news_data.get("features", ""))
                        news_data["keywords"] = self._deserialize_json(news_data.get("keywords", ""))
            
            # 更新缓存
            if self.enable_cache:
                self._update_cache(cache_key, news_data)
            
            return news_data
            
        except Exception as e:
            self.logger.error(f"获取新闻数据失败: {str(e)}", exc_info=True)
            return None
    
    def get_analysis_result(self, news_id: str) -> Optional[Dict[str, Any]]:
        """获取新闻分析结果"""
        try:
            # 检查缓存
            cache_key = f"analysis_result_{news_id}"
            if self.enable_cache and cache_key in self.cache:
                return self.cache[cache_key]
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 查询分析结果
                    cursor.execute("SELECT * FROM analysis_results WHERE news_id = ?", (news_id,))
                    row = cursor.fetchone()
                    
                    if not row:
                        return None
                    
                    # 转换为字典
                    analysis_result = dict(row)
                    
                    # 反序列化JSON字段
                    analysis_result["text_analysis"] = self._deserialize_json(analysis_result.get("text_analysis", ""))
                    analysis_result["image_analysis"] = self._deserialize_json(analysis_result.get("image_analysis", ""))
                    analysis_result["multimodal_analysis"] = self._deserialize_json(analysis_result.get("multimodal_analysis", ""))
                    analysis_result["overall_sentiment"] = self._deserialize_json(analysis_result.get("overall_sentiment", ""))
                    analysis_result["overall_topics"] = self._deserialize_json(analysis_result.get("overall_topics", ""))
                    analysis_result["keywords"] = self._deserialize_json(analysis_result.get("keywords", ""))
            
            # 更新缓存
            if self.enable_cache:
                self._update_cache(cache_key, analysis_result)
            
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"获取分析结果失败: {str(e)}", exc_info=True)
            return None
    
    def get_user_actions(self, user_id: str, limit: int = 1000) -> List[Dict[str, Any]]:
        """获取用户的行为数据"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 查询用户行为数据
                    cursor.execute(
                        "SELECT * FROM user_actions WHERE user_id = ? ORDER BY action_time DESC LIMIT ?",
                        (user_id, limit)
                    )
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    actions = [dict(row) for row in rows]
            
            return actions
            
        except Exception as e:
            self.logger.error(f"获取用户行为数据失败: {str(e)}", exc_info=True)
            return []
    
    def get_news_list(self, 
                      query: Dict[str, Any] = None, 
                      keyword: str = None,
                      limit: int = 20, 
                      offset: int = 0, 
                      sort_by: str = "publish_time", 
                      sort_order: str = "desc") -> List[Dict[str, Any]]:
        """获取新闻列表"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 构建SQL查询
                    sql_query = "SELECT * FROM processed_news WHERE 1=1"
                    params = []
                    
                    # 添加查询条件
                    if query:
                        for key, value in query.items():
                            if value:
                                sql_query += f" AND {key} = ?"
                                params.append(value)
                    
                    # 添加关键词搜索
                    if keyword:
                        sql_query += " AND (title LIKE ? OR content LIKE ? OR cleaned_content LIKE ?)"
                        search_pattern = f"%{keyword}%"
                        params.extend([search_pattern, search_pattern, search_pattern])
                    
                    # 添加排序
                    valid_sort_columns = ["publish_time", "process_time", "source_name", "category"]
                    if sort_by not in valid_sort_columns:
                        sort_by = "publish_time"
                    
                    sort_order = "DESC" if sort_order.lower() == "desc" else "ASC"
                    sql_query += f" ORDER BY {sort_by} {sort_order}"
                    
                    # 添加分页
                    sql_query += " LIMIT ? OFFSET ?"
                    params.extend([limit, offset])
                    
                    # 执行查询
                    cursor.execute(sql_query, params)
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    news_list = []
                    for row in rows:
                        news_data = dict(row)
                        
                        # 反序列化JSON字段
                        news_data["processed_images"] = self._deserialize_json(news_data.get("processed_images", ""))
                        news_data["features"] = self._deserialize_json(news_data.get("features", ""))
                        news_data["keywords"] = self._deserialize_json(news_data.get("keywords", ""))
                        
                        news_list.append(news_data)
            
            return news_list
            
        except Exception as e:
            self.logger.error(f"获取新闻列表失败: {str(e)}", exc_info=True)
            return []
    
    def get_news_count(self, query: Dict[str, Any] = None, keyword: str = None) -> int:
        """获取新闻总数"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 构建SQL查询
                    sql_query = "SELECT COUNT(*) FROM processed_news WHERE 1=1"
                    params = []
                    
                    # 添加查询条件
                    if query:
                        for key, value in query.items():
                            if value:
                                sql_query += f" AND {key} = ?"
                                params.append(value)
                    
                    # 添加关键词搜索
                    if keyword:
                        sql_query += " AND (title LIKE ? OR content LIKE ? OR cleaned_content LIKE ?)"
                        search_pattern = f"%{keyword}%"
                        params.extend([search_pattern, search_pattern, search_pattern])
                    
                    # 执行查询
                    cursor.execute(sql_query, params)
                    count = cursor.fetchone()[0]
            
            return count
            
        except Exception as e:
            self.logger.error(f"获取新闻总数失败: {str(e)}", exc_info=True)
            return 0
    
    def search_news(self, 
                   query: str, 
                   category: str = None,
                   source: str = None, 
                   start_date: str = None, 
                   end_date: str = None,
                   limit: int = 20, 
                   offset: int = 0) -> List[Dict[str, Any]]:
        """搜索新闻"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 构建SQL查询
                    sql_query = "SELECT * FROM processed_news WHERE 1=1"
                    params = []
                    
                    # 添加关键词搜索
                    if query:
                        sql_query += " AND (title LIKE ? OR content LIKE ? OR cleaned_content LIKE ?)"
                        search_pattern = f"%{query}%"
                        params.extend([search_pattern, search_pattern, search_pattern])
                    
                    # 添加分类过滤
                    if category:
                        sql_query += " AND category = ?"
                        params.append(category)
                    
                    # 添加来源过滤
                    if source:
                        sql_query += " AND source_name = ?"
                        params.append(source)
                    
                    # 添加日期范围过滤
                    if start_date:
                        sql_query += " AND publish_time >= ?"
                        params.append(start_date)
                    
                    if end_date:
                        sql_query += " AND publish_time <= ?"
                        params.append(end_date)
                    
                    # 按发布时间排序
                    sql_query += " ORDER BY publish_time DESC"
                    
                    # 添加分页
                    sql_query += " LIMIT ? OFFSET ?"
                    params.extend([limit, offset])
                    
                    # 执行查询
                    cursor.execute(sql_query, params)
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    search_results = []
                    for row in rows:
                        news_data = dict(row)
                        
                        # 反序列化JSON字段
                        news_data["processed_images"] = self._deserialize_json(news_data.get("processed_images", ""))
                        news_data["features"] = self._deserialize_json(news_data.get("features", ""))
                        news_data["keywords"] = self._deserialize_json(news_data.get("keywords", ""))
                        
                        search_results.append(news_data)
            
            return search_results
            
        except Exception as e:
            self.logger.error(f"搜索新闻失败: {str(e)}", exc_info=True)
            return []
    
    def get_search_count(self, 
                        query: str, 
                        category: str = None,
                        source: str = None, 
                        start_date: str = None, 
                        end_date: str = None) -> int:
        """获取搜索结果总数"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 构建SQL查询
                    sql_query = "SELECT COUNT(*) FROM processed_news WHERE 1=1"
                    params = []
                    
                    # 添加关键词搜索
                    if query:
                        sql_query += " AND (title LIKE ? OR content LIKE ? OR cleaned_content LIKE ?)"
                        search_pattern = f"%{query}%"
                        params.extend([search_pattern, search_pattern, search_pattern])
                    
                    # 添加分类过滤
                    if category:
                        sql_query += " AND category = ?"
                        params.append(category)
                    
                    # 添加来源过滤
                    if source:
                        sql_query += " AND source_name = ?"
                        params.append(source)
                    
                    # 添加日期范围过滤
                    if start_date:
                        sql_query += " AND publish_time >= ?"
                        params.append(start_date)
                    
                    if end_date:
                        sql_query += " AND publish_time <= ?"
                        params.append(end_date)
                    
                    # 执行查询
                    cursor.execute(sql_query, params)
                    count = cursor.fetchone()[0]
            
            return count
            
        except Exception as e:
            self.logger.error(f"获取搜索结果总数失败: {str(e)}", exc_info=True)
            return 0
    
    def get_news_categories(self) -> List[Dict[str, Any]]:
        """获取新闻分类列表"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # 查询分类及其数量
                    cursor.execute(
                        "SELECT category, COUNT(*) as count FROM processed_news GROUP BY category ORDER BY count DESC"
                    )
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    categories = [{
                        "category": row[0],
                        "count": row[1]
                    } for row in rows]
            
            return categories
            
        except Exception as e:
            self.logger.error(f"获取分类列表失败: {str(e)}", exc_info=True)
            return []
    
    def load_all_raw_news(self) -> List[Dict[str, Any]]:
        """加载所有原始新闻数据"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 查询所有原始新闻
                    cursor.execute("SELECT * FROM raw_news ORDER BY crawl_time DESC")
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    raw_news = []
                    for row in rows:
                        news_data = dict(row)
                        
                        # 反序列化JSON字段
                        news_data["images"] = self._deserialize_json(news_data.get("images", ""))
                        news_data["meta_data"] = self._deserialize_json(news_data.get("meta_data", ""))
                        
                        raw_news.append(news_data)
            
            return raw_news
            
        except Exception as e:
            self.logger.error(f"加载所有原始新闻失败: {str(e)}", exc_info=True)
            return []
    
    def load_all_processed_news(self) -> List[Dict[str, Any]]:
        """加载所有处理后的新闻数据"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 查询所有处理后的新闻
                    cursor.execute("SELECT * FROM processed_news ORDER BY process_time DESC")
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    processed_news = []
                    for row in rows:
                        news_data = dict(row)
                        
                        # 反序列化JSON字段
                        news_data["processed_images"] = self._deserialize_json(news_data.get("processed_images", ""))
                        news_data["features"] = self._deserialize_json(news_data.get("features", ""))
                        news_data["keywords"] = self._deserialize_json(news_data.get("keywords", ""))
                        
                        processed_news.append(news_data)
            
            return processed_news
            
        except Exception as e:
            self.logger.error(f"加载所有处理后新闻失败: {str(e)}", exc_info=True)
            return []
    
    def load_all_analysis_results(self) -> List[Dict[str, Any]]:
        """加载所有新闻分析结果"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 查询所有分析结果
                    cursor.execute("SELECT * FROM analysis_results ORDER BY analysis_time DESC")
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    analysis_results = []
                    for row in rows:
                        result = dict(row)
                        
                        # 反序列化JSON字段
                        result["text_analysis"] = self._deserialize_json(result.get("text_analysis", ""))
                        result["image_analysis"] = self._deserialize_json(result.get("image_analysis", ""))
                        result["multimodal_analysis"] = self._deserialize_json(result.get("multimodal_analysis", ""))
                        result["overall_sentiment"] = self._deserialize_json(result.get("overall_sentiment", ""))
                        result["overall_topics"] = self._deserialize_json(result.get("overall_topics", ""))
                        result["keywords"] = self._deserialize_json(result.get("keywords", ""))
                        
                        analysis_results.append(result)
            
            return analysis_results
            
        except Exception as e:
            self.logger.error(f"加载所有分析结果失败: {str(e)}", exc_info=True)
            return []
    
    def load_all_user_actions(self) -> List[Dict[str, Any]]:
        """加载所有用户行为数据"""
        try:
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    
                    # 查询所有用户行为数据
                    cursor.execute("SELECT * FROM user_actions ORDER BY action_time DESC")
                    rows = cursor.fetchall()
                    
                    # 转换为字典列表
                    user_actions = [dict(row) for row in rows]
            
            return user_actions
            
        except Exception as e:
            self.logger.error(f"加载所有用户行为数据失败: {str(e)}", exc_info=True)
            return []
    
    def export_data_to_csv(self, table_name: str, file_path: str) -> bool:
        """导出数据到CSV文件"""
        try:
            valid_tables = ["raw_news", "processed_news", "analysis_results", "user_actions"]
            if table_name not in valid_tables:
                self.logger.error(f"无效的表名: {table_name}")
                return False
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    # 读取数据到DataFrame
                    query = f"SELECT * FROM {table_name}"
                    df = pd.read_sql_query(query, conn)
                    
                    # 导出到CSV
                    df.to_csv(file_path, index=False, encoding="utf-8-sig")
            
            self.logger.info(f"数据已导出到 {file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"导出数据到CSV失败: {str(e)}", exc_info=True)
            return False
    
    def import_data_from_csv(self, table_name: str, file_path: str) -> bool:
        """从CSV文件导入数据"""
        try:
            valid_tables = ["raw_news", "processed_news", "analysis_results", "user_actions"]
            if table_name not in valid_tables:
                self.logger.error(f"无效的表名: {table_name}")
                return False
            
            # 检查文件是否存在
            if not os.path.exists(file_path):
                self.logger.error(f"文件不存在: {file_path}")
                return False
            
            # 读取CSV文件
            df = pd.read_csv(file_path)
            
            with self.db_lock:
                with sqlite3.connect(self.db_path) as conn:
                    # 将数据写入数据库
                    df.to_sql(table_name, conn, if_exists="append", index=False)
            
            self.logger.info(f"数据已从 {file_path} 导入到 {table_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"从CSV导入数据失败: {str(e)}", exc_info=True)
            return False
    
    def backup_database(self, backup_path: str = None) -> str:
        """备份数据库"""
        try:
            # 如果未提供备份路径，使用默认路径
            if not backup_path:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_path = os.path.join(self.data_dir, f"backup_{timestamp}.db")
            
            # 确保备份目录存在
            backup_dir = os.path.dirname(backup_path)
            os.makedirs(backup_dir, exist_ok=True)
            
            # 复制数据库文件
            shutil.copy2(self.db_path, backup_path)
            
            self.logger.info(f"数据库已备份到 {backup_path}")
            return backup_path
            
        except Exception as e:
            self.logger.error(f"备份数据库失败: {str(e)}", exc_info=True)
            return ""
    
    def restore_database(self, backup_path: str) -> bool:
        """从备份恢复数据库"""
        try:
            # 检查备份文件是否存在
            if not os.path.exists(backup_path):
                self.logger.error(f"备份文件不存在: {backup_path}")
                return False
            
            # 关闭所有连接（在实际应用中可能需要更复杂的处理）
            # 复制备份文件到数据库路径
            shutil.copy2(backup_path, self.db_path)
            
            # 清空缓存
            if self.enable_cache:
                self.cache.clear()
            
            self.logger.info(f"数据库已从 {backup_path} 恢复")
            return True
            
        except Exception as e:
            self.logger.error(f"恢复数据库失败: {str(e)}", exc_info=True)
            return False
    
    def _update_cache(self, key: str, value: Any) -> None:
        """更新缓存"""
        if not self.enable_cache:
            return
        
        try:
            # 如果缓存已满，移除最早添加的项
            if len(self.cache) >= self.cache_size:
                # 简单实现：移除第一个项
                first_key = next(iter(self.cache))
                self.cache.pop(first_key)
            
            # 添加新项到缓存
            self.cache[key] = value
            
        except Exception as e:
            self.logger.error(f"更新缓存失败: {str(e)}", exc_info=True)
    
    def clear_cache(self) -> None:
        """清空缓存"""
        if self.enable_cache:
            self.cache.clear()
            self.logger.info("缓存已清空")

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "data_dir": "../../data",
        "enable_cache": True,
        "cache_size": 1000
    }
    
    # 创建数据存储实例
    data_storage = DataStorage(config)
    
    # 测试保存和获取数据
    # test_news = {
    #     "title": "测试新闻标题",
    #     "content": "这是测试新闻的内容...",
    #     "url": "https://example.com/news/test",
    #     "source_name": "测试来源",
    #     "category": "科技",
    #     "publish_time": "2025-09-15T10:00:00"
    # }
    # 
    # # 保存原始新闻
    # success = data_storage.save_raw_news(test_news)
    # print(f"保存原始新闻: {'成功' if success else '失败'}")
    # 
    # # 获取新闻
    # news_id = data_storage._generate_news_id(test_news["url"], test_news["title"])
    # retrieved_news = data_storage.get_news_by_id(news_id, data_type="raw")
    # print(f"获取新闻: {retrieved_news['title']}")
    
    # 导出数据测试
    # csv_path = "../../data/test_export.csv"
    # success = data_storage.export_data_to_csv("raw_news", csv_path)
    # print(f"导出数据: {'成功' if success else '失败'}")
    
    # 备份数据库测试
    # backup_path = data_storage.backup_database()
    # print(f"数据库备份路径: {backup_path}")