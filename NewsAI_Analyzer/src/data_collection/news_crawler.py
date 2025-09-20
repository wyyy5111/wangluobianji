#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NewsCrawler模块
负责从各种新闻源爬取新闻数据
"""

import os
import sys
import time
import logging
import requests
from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.proxy_manager import ProxyManager
from src.utils.data_storage import DataStorage
from src.utils.text_utils import clean_text

class NewsCrawler:
    """新闻爬虫类，负责从多个新闻源爬取数据"""
    
    def __init__(self, config):
        """初始化新闻爬虫"""
        self.config = config
        self.logger = logging.getLogger("NewsCrawler")
        self.proxy_manager = ProxyManager(config)
        self.data_storage = DataStorage(config)
        
        # 定义新闻来源配置
        self.news_sources = self.config.get("news_sources", {
            "xinhuanet": {
                "name": "新华网",
                "base_url": "http://www.xinhuanet.com",
                "rss_url": "http://www.xinhuanet.com/rss",
                "categories": ["politics", "economy", "culture", "science", "sports"],
                "enabled": True
            },
            "people": {
                "name": "人民网",
                "base_url": "http://www.people.com.cn",
                "rss_url": "http://www.people.com.cn/rss",
                "categories": ["politics", "economy", "education", "tech", "health"],
                "enabled": True
            },
            "163": {
                "name": "网易新闻",
                "base_url": "http://news.163.com",
                "rss_url": "http://news.163.com/special/rss",
                "categories": ["domestic", "international", "tech", "auto", "entertainment"],
                "enabled": True
            },
            "sina": {
                "name": "新浪新闻",
                "base_url": "http://news.sina.com.cn",
                "rss_url": "http://news.sina.com.cn/rss",
                "categories": ["domestic", "international", "finance", "tech", "sports"],
                "enabled": True
            }
        })
        
        # 设置请求头
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/90.0.4430.212 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Connection": "keep-alive"
        }
        
        # 设置爬取间隔时间（秒）
        self.crawl_interval = self.config.get("crawl_interval", 2)
        self.max_workers = self.config.get("max_workers", 10)
    
    def get_request_session(self):
        """获取请求会话"""
        session = requests.Session()
        session.headers.update(self.headers)
        
        # 使用代理（如果配置了）
        if self.config.get("use_proxy", False):
            proxy = self.proxy_manager.get_proxy()
            if proxy:
                session.proxies = {
                    "http": proxy,
                    "https": proxy
                }
        
        return session
    
    def crawl_news_list(self, source_id, category):
        """爬取特定来源特定分类的新闻列表"""
        try:
            source = self.news_sources.get(source_id)
            if not source or not source.get("enabled", False):
                self.logger.warning(f"新闻源 {source_id} 未启用或不存在")
                return []
            
            # 构造分类URL（这里是示例，实际需要根据每个网站的结构调整）
            category_url = f"{source['base_url']}/{category}/"
            self.logger.info(f"开始爬取 {source['name']} 的 {category} 分类: {category_url}")
            
            session = self.get_request_session()
            response = session.get(category_url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, "html.parser")
            
            # 这里是示例代码，实际需要根据不同网站的HTML结构提取新闻链接
            # 每个新闻源可能需要不同的解析逻辑
            news_links = []
            
            if source_id == "xinhuanet":
                # 新华网特定的解析逻辑
                for a_tag in soup.select(".news-list a"):
                    href = a_tag.get("href")
                    if href and href.startswith("http"):
                        news_links.append(href)
            elif source_id == "people":
                # 人民网特定的解析逻辑
                for a_tag in soup.select(".news-item a"):
                    href = a_tag.get("href")
                    if href and href.startswith("http"):
                        news_links.append(href)
            elif source_id == "163":
                # 网易新闻特定的解析逻辑
                for a_tag in soup.select(".news_title a"):
                    href = a_tag.get("href")
                    if href and href.startswith("http"):
                        news_links.append(href)
            elif source_id == "sina":
                # 新浪新闻特定的解析逻辑
                for a_tag in soup.select(".news-item a"):
                    href = a_tag.get("href")
                    if href and href.startswith("http"):
                        news_links.append(href)
            
            # 去重并限制数量
            news_links = list(set(news_links))[:self.config.get("max_articles_per_category", 50)]
            self.logger.info(f"从 {source['name']} 的 {category} 分类获取到 {len(news_links)} 条新闻链接")
            
            return news_links
            
        except Exception as e:
            self.logger.error(f"爬取新闻列表时出错: {str(e)}", exc_info=True)
            return []
    
    def crawl_news_content(self, url, source_id, category):
        """爬取单条新闻内容"""
        try:
            self.logger.debug(f"开始爬取新闻详情: {url}")
            
            session = self.get_request_session()
            response = session.get(url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, "html.parser")
            
            # 根据不同的新闻源提取内容
            news_data = {
                "url": url,
                "source_id": source_id,
                "source_name": self.news_sources[source_id]["name"],
                "category": category,
                "crawl_time": datetime.now().isoformat(),
                "title": "",
                "publish_time": "",
                "author": "",
                "content": "",
                "images": [],
                "videos": []
            }
            
            # 提取标题
            title_tag = soup.select_one("h1, .title, .main-title")
            if title_tag:
                news_data["title"] = clean_text(title_tag.get_text())
            
            # 提取发布时间
            time_tags = soup.select(".time, .publish-time, .source-time")
            for tag in time_tags:
                time_text = clean_text(tag.get_text())
                if time_text:
                    news_data["publish_time"] = time_text
                    break
            
            # 提取作者
            author_tags = soup.select(".author, .byline")
            for tag in author_tags:
                author_text = clean_text(tag.get_text())
                if author_text:
                    news_data["author"] = author_text
                    break
            
            # 提取正文内容
            content_tags = soup.select(".content, .article-content, #articleContent")
            if content_tags:
                content = "\n".join([clean_text(p.get_text()) for p in content_tags[0].select("p") if p.get_text().strip()])
                news_data["content"] = content
            
            # 提取图片
            for img_tag in soup.select("img[src]"):
                img_url = img_tag.get("src")
                if img_url and (img_url.startswith("http") and ".jpg" in img_url.lower() or ".png" in img_url.lower()):
                    news_data["images"].append(img_url)
            
            # 提取视频
            for video_tag in soup.select("video[src]"):
                video_url = video_tag.get("src")
                if video_url and video_url.startswith("http"):
                    news_data["videos"].append(video_url)
            
            # 过滤无效数据
            if not news_data["title"] or not news_data["content"]:
                self.logger.warning(f"新闻内容不完整，跳过: {url}")
                return None
            
            self.logger.debug(f"成功爬取新闻: {news_data['title']}")
            return news_data
            
        except Exception as e:
            self.logger.error(f"爬取新闻详情时出错 ({url}): {str(e)}", exc_info=True)
            return None
    
    def start_crawling(self):
        """开始批量爬取新闻"""
        self.logger.info("开始批量爬取新闻数据...")
        
        # 创建保存数据的目录
        data_dir = os.path.join(self.config.get("data_dir", "data"), "raw")
        os.makedirs(data_dir, exist_ok=True)
        
        # 遍历所有启用的新闻源和分类
        total_articles = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_news = {}
            
            for source_id, source_info in self.news_sources.items():
                if not source_info.get("enabled", False):
                    continue
                
                for category in source_info.get("categories", []):
                    # 获取新闻链接列表
                    news_links = self.crawl_news_list(source_id, category)
                    
                    # 提交爬取任务到线程池
                    for link in news_links:
                        # 随机延迟避免被封
                        time.sleep(random.uniform(0.5, self.crawl_interval))
                        future = executor.submit(self.crawl_news_content, link, source_id, category)
                        future_to_news[future] = (source_id, category)
            
            # 处理爬取结果
            for future in as_completed(future_to_news):
                source_id, category = future_to_news[future]
                try:
                    news_data = future.result()
                    if news_data:
                        # 保存新闻数据
                        self.data_storage.save_news(news_data)
                        total_articles += 1
                        
                        if total_articles % 10 == 0:
                            self.logger.info(f"已爬取 {total_articles} 条新闻")
                except Exception as e:
                    self.logger.error(f"处理爬取结果时出错: {str(e)}", exc_info=True)
        
        self.logger.info(f"新闻爬取任务完成，共爬取 {total_articles} 条新闻")
        
    def crawl_specific_topic(self, topic, days=7):
        """爬取特定主题的新闻"""
        self.logger.info(f"开始爬取特定主题 '{topic}' 的新闻（最近{days}天）")
        
        # 这里可以实现基于主题的搜索和爬取逻辑
        # 可以使用新闻网站的搜索功能或第三方API
        
        # 示例实现
        specific_news = []
        
        # 返回爬取的特定主题新闻数量
        self.logger.info(f"特定主题 '{topic}' 的新闻爬取完成，共获取 {len(specific_news)} 条相关新闻")
        return specific_news

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "use_proxy": False,
        "crawl_interval": 1,
        "max_workers": 5,
        "max_articles_per_category": 20,
        "data_dir": "../../data"
    }
    
    crawler = NewsCrawler(config)
    crawler.start_crawling()