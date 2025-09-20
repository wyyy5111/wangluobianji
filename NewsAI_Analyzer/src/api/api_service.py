#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APIService模块
提供RESTful API接口，使系统功能可以通过HTTP请求访问
"""

import os
import sys
import logging
import json
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import threading
# 新增：自动打开浏览器所需
import time
import webbrowser

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from flask import Flask, request, jsonify, abort, render_template
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import werkzeug.exceptions as ex

# 延迟导入重依赖组件，避免在无 TensorFlow 环境下的启动失败
# from src.data_collection.news_crawler import NewsCrawler
# from src.preprocessing.data_processor import DataProcessor
# from src.analysis.news_analyzer import NewsAnalyzer
# from src.recommendation.recommender_system import RecommenderSystem
from src.utils.data_storage import DataStorage
from src.utils.config_loader import ConfigLoader
from src.utils.logger import get_logger, get_logger_manager

class APIService:
    """API服务类，提供系统的对外接口"""
    
    def __init__(self, config=None):
        """初始化API服务"""
        # 加载配置
        self.config_loader = ConfigLoader()
        self.config = config or self.config_loader.load_config()
        self.start_time = datetime.now()
        
        # 设置日志（对齐 config.json 的 system.log_level / 兼容旧键 logging_level）
        try:
            sys_cfg = self.config.get("system", {}) if isinstance(self.config, dict) else {}
            log_level = sys_cfg.get("log_level") or self.config.get("logging_level") or "INFO"
            get_logger_manager().set_log_level(log_level)
        except Exception:
            pass
        self.logger = get_logger("APIService")
        
        # 初始化Flask应用
        self.app = Flask(__name__, template_folder=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates"))
        
        # 配置CORS
        CORS(self.app, resources={"/*": {"origins": "*"}})
        
        # 配置请求频率限制
        self.limiter = Limiter(
            get_remote_address,
            app=self.app,
            default_limits=["200 per day", "50 per hour"],
            storage_uri="memory://"
        )
        
        # 初始化系统组件（惰性/容错）
        self._init_system_components()
        
        # 注册API路由
        self._register_routes()
        
        # API服务配置（对齐 config.json 的 api.host/port/debug）
        api_cfg = self.config.get("api", {}) if isinstance(self.config, dict) else {}
        # 兼容旧键 api_host/api_port/debug_mode
        self.host = api_cfg.get("host") or self.config.get("api_host", "0.0.0.0")
        self.port = api_cfg.get("port") or self.config.get("api_port", 5000)
        self.debug = api_cfg.get("debug") if api_cfg.get("debug") is not None else self.config.get("debug_mode", False)
        # 新增：是否自动打开浏览器
        self.auto_open_browser = api_cfg.get("auto_open_browser", True)
        # 统一版本来源：优先 system.version，其次顶层 version
        try:
            sys_cfg = (self.config.get("system", {}) or {}) if isinstance(self.config, dict) else {}
        except Exception:
            sys_cfg = {}
        self.version = sys_cfg.get("version") or self.config.get("version", "1.0.0")
        
        # 后台任务线程池
        self.background_pool = ThreadPoolExecutor(max_workers=self.config.get("background_workers", 4))
        
        self.logger.info(f"API服务初始化完成，将在 {self.host}:{self.port} 运行")
    
    def _init_system_components(self):
        """初始化系统组件（尽量避免在启动时拉起重依赖）"""
        try:
            # 数据存储（轻量，直接初始化）
            self.data_storage = DataStorage(self.config)
        except Exception as e:
            self.logger.error(f"数据存储初始化失败: {str(e)}", exc_info=True)
            self.data_storage = None
        
        # 其余组件默认置为 None，需要时再尝试加载
        self.news_crawler = None
        self.data_processor = None
        self.news_analyzer = None
        self.recommender_system = None
        
        # 根据配置可选提前加载（默认不提前加载，避免引入 TensorFlow 等）
        try:
            preload = (self.config.get("system", {}) or {}).get("preload_components", False)
            if preload:
                # 尝试容错加载每个组件
                try:
                    from src.data_collection.news_crawler import NewsCrawler  # 延迟导入
                    self.news_crawler = NewsCrawler(self.config)
                except Exception as e:
                    self.logger.warning(f"新闻爬取器预加载失败，已跳过: {e}")
                try:
                    from src.preprocessing.data_processor import DataProcessor  # 延迟导入
                    self.data_processor = DataProcessor(self.config)
                except Exception as e:
                    self.logger.warning(f"数据处理器预加载失败，已跳过: {e}")
                try:
                    from src.analysis.news_analyzer import NewsAnalyzer  # 可能触发 TensorFlow 依赖
                    self.news_analyzer = NewsAnalyzer(self.config)
                except Exception as e:
                    self.logger.warning(f"新闻分析器预加载失败（可能未安装 TensorFlow），已降级: {e}")
                try:
                    from src.recommendation.recommender_system import RecommenderSystem  # 延迟导入
                    self.recommender_system = RecommenderSystem(self.config)
                except Exception as e:
                    self.logger.warning(f"推荐系统预加载失败，已跳过: {e}")
        except Exception:
            # 忽略预加载整体错误
            pass
    
    def _register_routes(self):
        """注册API路由"""
        # 根路径 - 系统首页
        @self.app.route('/')
        def index():
            """
            @swagger
            /:  
                get:
                    summary: 新闻推荐系统首页
                    description: 返回新闻推荐系统的Web界面
                    responses:
                        200:
                            description: 成功返回HTML页面
                            content:
                                text/html:
                                    schema:
                                        type: string
            """
            try:
                return render_template('index.html')
            except Exception:
                return jsonify({
                    "status": "running",
                    "message": "Welcome to NewsAI_Analyzer API",
                    "endpoints": {
                        "health": "/api/health",
                        "status": "/api/status",
                        "news": "/api/news",
                        "categories": "/api/categories",
                        "search": "/api/search",
                        "recommendations": "/api/recommendations",
                        "analysis": "/api/analysis",
                        "admin": "/api/admin"
                    }
                })
        
        # 系统健康检查（不做频率限制）
        @self.app.route('/api/health', methods=['GET'])
        def health():
            try:
                news_count = self.data_storage.get_news_count() if self.data_storage else 0
                analysis_count = len(self.data_storage.load_all_analysis_results()) if self.data_storage else 0
                user_actions_count = len(self.data_storage.load_all_user_actions()) if self.data_storage else 0
                rec_stats = {
                    "user_profiles": len(getattr(self.recommender_system, "user_profiles", {}) or {}),
                    "news_features": len(getattr(self.recommender_system, "news_features", {}) or {}),
                }
                warnings = []
                if news_count == 0:
                    warnings.append("no_news_data")
                if analysis_count == 0:
                    warnings.append("no_analysis_results")
                if rec_stats["news_features"] == 0:
                    warnings.append("recommendation_model_data_empty")
                status = "ok" if not warnings else "degraded"
                return jsonify({
                    "status": status,
                    "version": self.version,
                    "uptime_seconds": (datetime.now() - self.start_time).total_seconds(),
                    "counts": {
                        "news": news_count,
                        "analysis_results": analysis_count,
                        "user_actions": user_actions_count
                    },
                    "recommender": rec_stats,
                    "warnings": warnings
                })
            except Exception as e:
                self.logger.error(f"健康检查失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500
        
        # 系统状态检查
        @self.app.route('/api/status', methods=['GET'])
        @self.limiter.limit("100 per day")
        def get_status():
            try:
                status = {
                    "status": "running",
                    "version": self.version,
                    "current_time": datetime.now().isoformat(),
                    "components": {
                        "data_storage": "available" if getattr(self, 'data_storage', None) is not None else "unavailable",
                        "news_crawler": "available" if getattr(self, 'news_crawler', None) is not None else "unavailable",
                        "data_processor": "available" if getattr(self, 'data_processor', None) is not None else "unavailable",
                        "news_analyzer": "available" if getattr(self, 'news_analyzer', None) is not None else "unavailable",
                        "recommender_system": "available" if getattr(self, 'recommender_system', None) is not None else "unavailable"
                    },
                    "api_endpoints": {
                        "health": "/api/health",
                        "status": "/api/status",
                        "news": "/api/news",
                        "categories": "/api/categories",
                        "search": "/api/search",
                        "recommendations": "/api/recommendations",
                        "analysis": "/api/analysis",
                        "admin": "/api/admin"
                    }
                }
                return jsonify(status)
            except Exception as e:
                self.logger.error(f"获取系统状态失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500
        
        # 获取新闻列表
        @self.app.route('/api/news', methods=['GET'])
        @self.limiter.limit("50 per hour")
        def get_news_list():
            try:
                # 获取查询参数
                category = request.args.get('category', None)
                source = request.args.get('source', None)
                keyword = request.args.get('keyword', None)
                limit = int(request.args.get('limit', 20))
                offset = int(request.args.get('offset', 0))
                sort_by = request.args.get('sort_by', 'publish_time')
                sort_order = request.args.get('sort_order', 'desc')
                
                # 验证参数
                limit = min(max(1, limit), 100)  # 限制每页最多100条
                offset = max(0, offset)
                
                # 构建查询条件
                query = {}
                if category:
                    query['category'] = category
                if source:
                    query['source_name'] = source
                
                # 获取新闻列表
                news_list = self.data_storage.get_news_list(
                    query=query,
                    keyword=keyword,
                    limit=limit,
                    offset=offset,
                    sort_by=sort_by,
                    sort_order=sort_order
                ) if self.data_storage else []
                
                # 获取总条数
                total_count = self.data_storage.get_news_count(query=query, keyword=keyword) if self.data_storage else 0
                
                # 构建响应
                response = {
                    "news": news_list,
                    "total_count": total_count,
                    "page": offset // limit + 1,
                    "pages": (total_count + limit - 1) // limit,
                    "per_page": limit,
                    "status": "success"
                }
                
                return jsonify(response)
            except Exception as e:
                self.logger.error(f"获取新闻列表失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500

        # 获取单条新闻详情
        @self.app.route('/api/news/<string:news_id>', methods=['GET'])
        @self.limiter.limit("100 per day")
        def get_news_detail(news_id):
            try:
                # 获取新闻详情
                news = self.data_storage.get_news_by_id(news_id)
                
                if not news:
                    abort(404, description="新闻不存在")
                
                # 获取分析结果
                analysis_result = self.data_storage.get_analysis_result(news_id)
                if analysis_result:
                    news['analysis_result'] = analysis_result
                
                return jsonify({"news": news, "status": "success"})
            except ex.NotFound as e:
                return jsonify({"status": "error", "message": str(e)}), 404
            except Exception as e:
                self.logger.error(f"获取新闻详情失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500
        
        # 获取新闻分类列表
        @self.app.route('/api/categories', methods=['GET'])
        @self.limiter.limit("50 per day")
        def get_categories():
            try:
                # 获取分类列表
                categories = self.data_storage.get_news_categories()
                
                return jsonify({"categories": categories, "status": "success"})
            except Exception as e:
                self.logger.error(f"获取分类列表失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500
        
        # 搜索新闻
        @self.app.route('/api/search', methods=['GET'])
        @self.limiter.limit("50 per hour")
        def search_news():
            try:
                # 获取搜索参数
                query = request.args.get('q', '')
                category = request.args.get('category', None)
                source = request.args.get('source', None)
                start_date = request.args.get('start_date', None)
                end_date = request.args.get('end_date', None)
                limit = int(request.args.get('limit', 20))
                offset = int(request.args.get('offset', 0))
                
                # 验证参数
                limit = min(max(1, limit), 100)
                offset = max(0, offset)
                
                if not query:
                    return jsonify({"status": "error", "message": "搜索关键词不能为空"}), 400
                
                # 执行搜索
                search_results = self.data_storage.search_news(
                    query=query,
                    category=category,
                    source=source,
                    start_date=start_date,
                    end_date=end_date,
                    limit=limit,
                    offset=offset,
                )
                
                # 获取总条数
                total_count = self.data_storage.get_search_count(
                    query=query,
                    category=category,
                    source=source,
                    start_date=start_date,
                    end_date=end_date
                )
                
                # 构建响应
                response = {
                    "results": search_results,
                    "total_count": total_count,
                    "page": offset // limit + 1,
                    "pages": (total_count + limit - 1) // limit,
                    "per_page": limit,
                    "status": "success"
                }
                
                return jsonify(response)
            except Exception as e:
                self.logger.error(f"搜索新闻失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500
        
        # 获取推荐新闻
        @self.app.route("/api/recommendations", methods=["GET"])
        def get_recommendations():
            """
            @swagger
            /api/recommendations:
                get:
                    summary: 获取个性化新闻推荐
                    description: |
                        根据用户ID获取个性化新闻推荐。如果用户ID不存在，将返回热门新闻推荐。
                        推荐系统会根据用户的历史行为、兴趣偏好和新闻特征进行智能推荐。
                    parameters:
                        - name: user_id
                          in: query
                          description: 用户ID，如果不提供则返回热门推荐
                          required: false
                          schema:
                            type: string
                        - name: num
                          in: query
                          description: 需要返回的推荐新闻数量
                          required: false
                          schema:
                            type: integer
                            minimum: 1
                            maximum: 50
                            default: 20
                        - name: filter_viewed
                          in: query
                          description: 是否过滤用户已浏览的新闻
                          required: false
                          schema:
                            type: boolean
                            default: true
                    responses:
                        200:
                            description: 成功返回推荐新闻列表
                            content:
                                application/json:
                                    schema:
                                        type: object
                                        properties:
                                            code:
                                                type: integer
                                                example: 200
                                            message:
                                                type: string
                                                example: "success"
                                            data:
                                                type: object
                                                properties:
                                                    recommendations:
                                                        type: array
                                                        items:
                                                            type: object
                                                            properties:
                                                                news_id:
                                                                    type: string
                                                                    example: "news_123"
                                                                title:
                                                                    type: string
                                                                    example: "人工智能新突破"
                                                                content:
                                                                    type: string
                                                                    example: "新闻内容..."
                                                                url:
                                                                    type: string
                                                                    example: "https://example.com/news/123"
                                                                source_name:
                                                                    type: string
                                                                    example: "科技日报"
                                                                category:
                                                                    type: string
                                                                    example: "科技"
                                                                publish_time:
                                                                    type: string
                                                                    format: date-time
                                                                    example: "2024-03-20T10:30:00Z"
                                                                analysis_result:
                                                                    type: object
                                                                    properties:
                                                                        comprehensive_score:
                                                                            type: number
                                                                            format: float
                                                                            example: 8.5
                                                                        sentiment:
                                                                            type: string
                                                                            example: "积极"
                                                                        topics:
                                                                            type: array
                                                                            items:
                                                                                type: string
                                                                            example: ["AI", "技术创新"]
                                                                        keywords:
                                                                            type: array
                                                                            items:
                                                                                type: string
                                                                            example: ["人工智能", "深度学习"]
                                                                500:
                                                                    description: 服务器内部错误
                                                                    content:
                                                                        application/json:
                                                                            schema:
                                                                                type: object
                                                                                properties:
                                                                                    code:
                                                                                        type: integer
                                                                                        example: 500
                                                                                    message:
                                                                                        type: string
                                                                                        example: "Internal server error"
                                                                                503:
                                                                                    description: 推荐服务暂时不可用
                                                                                    content:
                                                                                        application/json:
                                                                                            schema:
                                                                                                type: object
                                                                                                properties:
                                                                                                    code:
                                                                                                        type: integer
                                                                                                        example: 503
                                                                                                    message:
                                                                                                        type: string
                                                                                                        example: "Recommendation service temporarily unavailable"
            """
            try:
                # 获取请求参数
                user_id = request.args.get("user_id", None)
                num = request.args.get("num", 20, type=int)
                filter_viewed = request.args.get("filter_viewed", True, type=bool)
                
                # 惰性初始化推荐系统
                if self.recommender is None:
                    try:
                        self.recommender = NewsRecommender(self.config)
                        self.logger.info("推荐系统初始化成功")
                    except Exception as e:
                        self.logger.error(f"推荐系统初始化失败: {str(e)}")
                        # 返回降级推荐
                        fallback_news = self._get_fallback_recommendations(num)
                        return jsonify({
                            "code": 503,
                            "message": "推荐服务暂时不可用，返回最新新闻",
                            "data": {"recommendations": fallback_news}
                        })
                
                # 获取推荐结果
                if user_id:
                    recommendations = self.recommender.get_personalized_recommendations(
                        user_id, num_recommendations=num, filter_viewed=filter_viewed
                    )
                else:
                    recommendations = self.recommender.get_trending_recommendations(
                        num_recommendations=num
                    )
                
                return jsonify({
                    "code": 200,
                    "message": "success",
                    "data": {"recommendations": recommendations}
                })
                
            except Exception as e:
                self.logger.error(f"获取推荐新闻时出错: {str(e)}", exc_info=True)
                return jsonify({
                    "code": 500,
                    "message": f"获取推荐新闻失败: {str(e)}",
                    "data": None
                })

        # 管理接口 - 触发更新推荐
        @self.app.route('/api/admin/update_recommendations', methods=['POST'])
        @self.limiter.limit("10 per hour")
        def trigger_update_recommendations():
            try:
                # 简单的管理员认证
                if not self._check_admin_auth():
                    raise ex.Unauthorized("管理员认证失败")
                
                def async_update_recommendations():
                    try:
                        if hasattr(self, 'recommender_system'):
                            self.recommender_system.update_recommendations()
                    except Exception as e:
                        self.logger.error(f"异步更新推荐失败: {str(e)}", exc_info=True)
                
                # 启动异步更新
                threading.Thread(target=async_update_recommendations).start()
                
                return jsonify({"status": "success", "message": "推荐更新任务已启动，请稍后查看结果"})
            except ex.Unauthorized as e:
                return jsonify({"status": "error", "message": str(e)}), 401
            except Exception as e:
                self.logger.error(f"启动推荐更新任务失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500
        
        # 文本分析接口
        @self.app.route('/api/analysis', methods=['GET', 'POST'])
        @self.limiter.limit("20 per hour")
        def analyze_text():
            try:
                data = request.get_json(silent=True) or {}
                text = data.get('text') if isinstance(data, dict) else None
                if not text:
                    text = request.args.get('text', '')
                if not text or not text.strip():
                    return jsonify({"status": "error", "message": "缺少文本参数 text"}), 400

                # 轻量兜底实现（避免重依赖未安装时直接失败）
                def fallback(raw_text: str):
                    try:
                        from src.utils.text_utils import TextUtils
                    except Exception:
                        TextUtils = None
                    t = (raw_text or "").strip()
                    # 简单情感词典（可按需扩充）
                    pos = {"好","喜欢","满意","赞","优秀","值得","推荐","棒","开心","快乐","友好","舒适","惊喜","精彩","给力","靠谱"}
                    neg = {"差","不好","失望","糟糕","坏","生气","垃圾","难受","讨厌","恶心","抱怨","慢","崩溃","不推荐","后悔","差劲","糟心","无语","黑心"}
                    tokens = []
                    if TextUtils:
                        try:
                            tokens = TextUtils.tokenize_text(t) or []
                        except Exception:
                            tokens = list(t)
                    else:
                        tokens = list(t)
                    pos_count = sum(1 for w in tokens if w in pos)
                    neg_count = sum(1 for w in tokens if w in neg)
                    score_raw = pos_count - neg_count
                    total = pos_count + neg_count
                    if total == 0:
                        label, sid, conf = '中性', 1, 0.5
                    else:
                        if score_raw > 0:
                            label, sid = '正面', 2
                        elif score_raw < 0:
                            label, sid = '负面', 0
                        else:
                            label, sid = '中性', 1
                        conf = min(0.95, 0.5 + (abs(score_raw) / max(1, total)) * 0.5)
                    # 关键词（若可用）
                    keywords = []
                    if TextUtils:
                        try:
                            kws = TextUtils.extract_keywords(t, topK=8) or []
                            # 返回 [(word, weight)]
                            if isinstance(kws, list):
                                keywords = [{"keyword": w, "weight": float(s)} for (w, s) in kws[:8] if isinstance(w, str)]
                        except Exception:
                            keywords = []
                    summary = t[:120]
                    result = {
                        "text": t,
                        "overall_sentiment": {
                            "sentiment_label": label,
                            "sentiment_id": sid,
                            "sentiment_score": round(conf, 4)
                        },
                        "keywords": keywords,
                        "summary": summary,
                        "runtime": "fallback"
                    }
                    return jsonify({"status": "success", "analysis": result})

                # 正常路径：尝试使用 NewsAnalyzer
                if self.news_analyzer is None:
                    try:
                        from src.analysis.news_analyzer import NewsAnalyzer
                        self.news_analyzer = NewsAnalyzer(self.config)
                    except Exception as e:
                        self.logger.error(f"初始化NewsAnalyzer失败: {str(e)}", exc_info=True)
                        # 不再报错，直接走兜底
                        return fallback(text)

                try:
                    result = self.news_analyzer.perform_text_analysis(text)
                    return jsonify({"status": "success", "analysis": result})
                except Exception as e:
                    self.logger.error(f"使用NewsAnalyzer分析失败，切换兜底: {str(e)}", exc_info=True)
                    return fallback(text)
            except Exception as e:
                self.logger.error(f"文本分析接口失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500

        # 新增：分析历史与情感时间序列接口
        @self.app.route('/api/analysis/history', methods=['GET'])
        @self.limiter.limit("20 per hour")
        def analysis_history():
            try:
                if not self.data_storage:
                    return jsonify({"status": "error", "message": "数据存储未初始化"}), 500

                # 参数
                days = int(request.args.get('days', 30))
                limit = int(request.args.get('limit', 20))
                days = max(1, min(days, 365))
                limit = max(1, min(limit, 200))

                from collections import defaultdict
                from datetime import datetime, timedelta

                results = self.data_storage.load_all_analysis_results() or []

                # 仅保留最近 N 天
                cutoff = datetime.now() - timedelta(days=days)

                def parse_time(ts: str):
                    if not ts:
                        return None
                    try:
                        # 常见 ISO 或 "YYYY-mm-dd HH:MM:SS"
                        return datetime.fromisoformat(ts.replace('Z', '+00:00')) if 'T' in ts else datetime.strptime(ts, '%Y-%m-%d %H:%M:%S')
                    except Exception:
                        try:
                            return datetime.strptime(ts.split('.')[0], '%Y-%m-%dT%H:%M:%S')
                        except Exception:
                            return None

                # 提取情感信息的兼容函数
                def extract_sentiment(r: dict):
                    labels_map = {0: '负面', 1: '中性', 2: '正面'}
                    def pick(d: dict):
                        if not isinstance(d, dict):
                            return None, None, None
                        sid = d.get('sentiment_id') or d.get('id')
                        label = d.get('sentiment_label') or d.get('label')
                        score = d.get('sentiment_score') or d.get('score') or d.get('confidence')
                        if label is None and sid is not None:
                            label = labels_map.get(int(sid))
                        return label, sid, score
                    osent = r.get('overall_sentiment') or {}
                    label, sid, score = pick(osent)
                    if label is None:
                        ta = r.get('text_analysis') or {}
                        label, sid, score = pick(ta)
                    if label is None:
                        # 兜底：未知作为中性
                        return '中性', 1, 0.5
                    try:
                        sid = int(sid) if sid is not None else {"负面":0, "中性":1, "正面":2}.get(label, 1)
                    except Exception:
                        sid = {"负面":0, "中性":1, "正面":2}.get(label, 1)
                    try:
                        score = float(score) if score is not None else 0.5
                    except Exception:
                        score = 0.5
                    return label, sid, score

                # 聚合到按天的计数
                daily = defaultdict(lambda: {"负面": 0, "中性": 0, "正面": 0, "total": 0})
                latest = []

                for r in results:
                    ts = parse_time(r.get('analysis_time') or r.get('analyzed_at') or r.get('timestamp') or '')
                    if ts is None:
                        continue
                    if ts < cutoff:
                        continue
                    label, sid, score = extract_sentiment(r)
                    day_key = ts.strftime('%Y-%m-%d')
                    daily[day_key][label] = daily[day_key].get(label, 0) + 1
                    daily[day_key]['total'] += 1
                    # 组装 latest 项（尝试补充标题）
                    item = {
                        'news_id': r.get('news_id'),
                        'analysis_time': ts.isoformat(timespec='seconds'),
                        'sentiment_label': label,
                        'sentiment_score': score,
                        'title': None,
                    }
                    # 尝试获取标题
                    try:
                        if item['news_id']:
                            news = self.data_storage.get_news_by_id(item['news_id']) or {}
                            item['title'] = news.get('title')
                    except Exception:
                        pass
                    latest.append(item)

                # 排序与截断 latest（按时间倒序）
                latest.sort(key=lambda x: x.get('analysis_time') or '', reverse=True)
                latest = latest[:limit]

                # 构造 timeseries（按日期升序）
                days_sorted = sorted(daily.keys())
                timeseries = [{
                    'date': d,
                    'neg': daily[d].get('负面', 0),
                    'neu': daily[d].get('中性', 0),
                    'pos': daily[d].get('正面', 0),
                    'total': daily[d].get('total', 0)
                } for d in days_sorted]

                # 总结统计
                total_counts = {"负面": 0, "中性": 0, "正面": 0}
                for v in daily.values():
                    total_counts["负面"] += v.get('负面', 0)
                    total_counts["中性"] += v.get('中性', 0)
                    total_counts["正面"] += v.get('正面', 0)

                # 关键词 TOP（可选，根据已有数据聚合）
                from collections import Counter
                kw_counter = Counter()
                for r in results[:1000]:  # 限制数量避免过重
                    kws = r.get('keywords') or []
                    if isinstance(kws, list):
                        for it in kws:
                            if isinstance(it, dict) and it.get('word'):
                                kw_counter[it['word']] += it.get('frequency', 1) or 1
                            elif isinstance(it, str):
                                kw_counter[it] += 1
                top_keywords = [{'word': w, 'count': c} for w, c in kw_counter.most_common(20)]

                return jsonify({
                    'status': 'success',
                    'summary': {
                        'days': days,
                        'total': sum(v.get('total', 0) for v in daily.values()),
                        'sentiments': total_counts,
                    },
                    'timeseries': timeseries,
                    'latest': latest,
                    'top_keywords': top_keywords,
                })
            except Exception as e:
                self.logger.error(f"获取分析历史失败: {str(e)}", exc_info=True)
                return jsonify({"status": "error", "message": str(e)}), 500

        # 错误处理
        @self.app.errorhandler(404)
        def not_found(error):
            return jsonify({"status": "error", "message": str(error)}), 404
        
        @self.app.errorhandler(400)
        def bad_request(error):
            return jsonify({"status": "error", "message": str(error)}), 400
        
        @self.app.errorhandler(500)
        def internal_server_error(error):
            self.logger.error(f"内部服务器错误: {str(error)}", exc_info=True)
            return jsonify({"status": "error", "message": "服务器内部错误，请稍后再试"}), 500
    
    def _check_admin_auth(self):
        """简单的管理员认证检查"""
        # 在实际应用中应该使用更安全的认证方式
        # 这里仅作为示例
        admin_token = request.headers.get('Admin-Token', '')
        expected_token = self.config.get('admin_token', 'admin123')  # 实际应用中应从环境变量或配置文件中读取
        
        return admin_token == expected_token
    
    def _async_update_user_profile(self, user_id):
        """异步更新用户画像"""
        try:
            self.logger.debug(f"开始异步更新用户 {user_id} 的画像...")
            
            # 重新加载用户行为数据
            user_actions = self.data_storage.get_user_actions(user_id)
            
            # 重新构建用户画像
            if hasattr(self, 'recommender_system'):
                # 这里简化处理，实际应用中可能需要更复杂的逻辑
                self.recommender_system._build_user_profiles([user_actions])
                
            self.logger.debug(f"用户 {user_id} 的画像更新完成")
            
        except Exception as e:
            self.logger.error(f"异步更新用户画像失败: {str(e)}", exc_info=True)
    
    def _get_fallback_recommendations(self, rec_type: str, category: str, limit: int):
        """当推荐系统不可用时的降级推荐：按发布时间倒序返回最新新闻，可选按类别过滤。"""
        try:
            if not self.data_storage:
                return []
            query = {}
            if category:
                query["category"] = category
            items = self.data_storage.get_news_list(
                query=query,
                keyword=None,
                limit=limit,
                offset=0,
                sort_by="publish_time",
                sort_order="desc"
            )
            # 保持与推荐接口一致的字段名（若需要可在这里做字段映射）
            return items or []
        except Exception as e:
            self.logger.warning(f"Fallback 推荐获取失败: {e}")
            return []
    
    def run(self):
        """启动API服务"""
        try:
            self.logger.info(f"API服务启动中... 访问地址: http://{self.host}:{self.port}")
            
            # 新增：在启动后自动打开浏览器（延迟1秒，避免服务未就绪）
            if self.auto_open_browser:
                def _open():
                    try:
                        # 对于 0.0.0.0/::，用本地可访问地址
                        host_for_open = '127.0.0.1' if self.host in ('0.0.0.0', '::') else self.host
                        url = f"http://{host_for_open}:{self.port}/"
                        time.sleep(1.0)
                        webbrowser.open(url)
                    except Exception:
                        pass
                threading.Thread(target=_open, daemon=True).start()
            
            # 启动Flask服务
            self.app.run(
                host=self.host,
                port=self.port,
                debug=self.debug,
                threaded=True  # 启用多线程处理请求
            )
            
        except Exception as e:
            self.logger.error(f"API服务启动失败: {str(e)}", exc_info=True)
            raise

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "api_host": "0.0.0.0",
        "api_port": 5000,
        "debug_mode": True,
        "log_level": "DEBUG",
        "admin_token": "admin123",
        "background_workers": 4
    }
    
    # 创建并启动API服务
    api_service = APIService(config)
    api_service.run()