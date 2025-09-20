#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NewsAI_Analyzer 主入口文件
该文件负责启动整个系统，协调各个模块的工作
"""

import os
import sys
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils.config_loader import ConfigLoader
from src.utils.logger import get_logger, get_logger_manager

# 使用统一的日志管理器
logger = get_logger("NewsAI_Analyzer")

class NewsAISystem:
    """NewsAI_Analyzer系统主类，负责协调各个模块的工作"""
    
    def __init__(self):
        """初始化系统各个模块（惰性导入，避免不必要的依赖）"""
        self.config = ConfigLoader.load_config()
        self.crawler = None
        self.processor = None
        self.text_model = None
        self.image_model = None
        self.analyzer = None
        self.recommender = None
        self.api_service = None
        
    def initialize(self):
        """初始化系统"""
        logger.info("开始初始化NewsAI_Analyzer系统...")
        
        # 加载预训练模型（惰性导入）
        logger.info("加载预训练模型...")
        if self.text_model is None:
            from src.models.text_model import TextModel
            self.text_model = TextModel(self.config)
        if self.image_model is None:
            from src.models.image_model import ImageModel
            self.image_model = ImageModel(self.config)
        
        self.text_model.load_model()
        self.image_model.load_model()
        
        # 初始化数据库连接（如需）
        logger.info("初始化数据库连接...")
        # 这里可以添加数据库初始化代码
        
        logger.info("NewsAI_Analyzer系统初始化完成！")
    
    def start_crawling(self):
        """启动新闻爬取"""
        logger.info("开始爬取新闻数据...")
        if self.crawler is None:
            from src.data_collection.news_crawler import NewsCrawler
            self.crawler = NewsCrawler(self.config)
        self.crawler.start_crawling()
        logger.info("新闻爬取完成！")
    
    def process_data(self):
        """处理爬取到的数据"""
        logger.info("开始处理新闻数据...")
        if self.processor is None:
            from src.preprocessing.data_processor import DataProcessor
            self.processor = DataProcessor(self.config)
        self.processor.process_all_data()
        logger.info("新闻数据处理完成！")
    
    def run_analysis(self):
        """对新闻数据进行分析"""
        logger.info("开始分析新闻数据...")
        if self.analyzer is None:
            from src.analysis.news_analyzer import NewsAnalyzer
            self.analyzer = NewsAnalyzer(self.config)
        self.analyzer.analyze_all_news()
        logger.info("新闻数据分析完成！")
    
    def update_recommendations(self):
        """更新推荐模型和推荐结果"""
        logger.info("开始更新推荐模型...")
        if self.recommender is None:
            from src.recommendation.recommender import NewsRecommender
            self.recommender = NewsRecommender(self.config)
        self.recommender.update_recommendations()
        logger.info("推荐模型更新完成！")
    
    def start_api_server(self):
        """启动API服务"""
        logger.info("启动API服务...")
        if self.api_service is None:
            from src.api.api_service import APIService
            self.api_service = APIService(self.config)
        self.api_service.run()
    
    def run_full_pipeline(self):
        """运行完整的系统流程"""
        try:
            self.initialize()
            self.start_crawling()
            self.process_data()
            self.run_analysis()
            self.update_recommendations()
            self.start_api_server()
        except Exception as e:
            logger.error(f"系统运行过程中出现错误: {str(e)}", exc_info=True)
            return False
        return True

def main():
    """主函数"""
    print("="*60)
    print("欢迎使用NewsAI_Analyzer多模态新闻智能分析与推荐系统")
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # 提前加载配置并设置全局日志级别（如果配置里有）
    config = ConfigLoader.load_config()
    try:
        sys_cfg = config.get("system", {})
        get_logger_manager().set_log_level(sys_cfg.get("log_level", "INFO"))
    except Exception:
        pass

    # 解析命令行参数
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "api":
            # 仅启动API服务，避免初始化不必要的组件与重依赖
            logger.info("启动API服务...")
            from src.api.api_service import APIService
            api_service = APIService(config)
            api_service.run()
            return
        
        # 其他命令需要系统各模块
        system = NewsAISystem()
        if command == "init":
            system.initialize()
        elif command == "crawl":
            system.start_crawling()
        elif command == "process":
            system.process_data()
        elif command == "analyze":
            system.run_analysis()
        elif command == "recommend":
            system.update_recommendations()
        elif command == "all":
            system.run_full_pipeline()
        else:
            print("未知命令！可用命令：init, crawl, process, analyze, recommend, api, all")
            sys.exit(1)
    else:
        # 默认运行完整流程
        system = NewsAISystem()
        system.run_full_pipeline()

if __name__ == "__main__":
    main()