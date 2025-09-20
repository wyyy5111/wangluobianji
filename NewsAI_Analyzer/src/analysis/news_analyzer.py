#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
NewsAnalyzer模块
负责整合文本和图像分析，对新闻进行全面的智能分析
"""

import os
import sys
import logging
import json
import numpy as np
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.text_model import TextModel
from src.models.image_model import ImageModel
from src.utils.data_storage import DataStorage
from src.utils.text_utils import clean_text, tokenize_text
from src.utils.image_utils import preprocess_image
from src.utils.config_loader import ConfigLoader

class NewsAnalyzer:
    """新闻分析器类，负责整合文本和图像分析功能"""
    
    def __init__(self, config):
        """初始化新闻分析器"""
        self.config = config
        self.logger = logging.getLogger("NewsAnalyzer")
        self.data_storage = DataStorage(config)
        
        # 初始化文本和图像模型
        self.text_model = TextModel(config)
        self.image_model = ImageModel(config)
        
        # 分析结果保存路径
        self.analysis_results_dir = os.path.join(
            self.config.get("data_dir", "data"), "analysis_results"
        )
        os.makedirs(self.analysis_results_dir, exist_ok=True)
        
        # 分析配置
        self.max_workers = self.config.get("max_workers", 8)
        self.enable_text_analysis = self.config.get("enable_text_analysis", True)
        self.enable_image_analysis = self.config.get("enable_image_analysis", True)
    
    def analyze_single_news(self, news_data):
        """分析单条新闻数据"""
        try:
            self.logger.debug(f"开始分析新闻: {news_data.get('title', '无标题')}")
            
            # 创建分析结果字典
            analysis_result = {
                "news_id": news_data.get("_id", str(hash(news_data.get("url", "")))),
                "title": news_data.get("title", ""),
                "url": news_data.get("url", ""),
                "source": news_data.get("source_name", ""),
                "category": news_data.get("category", ""),
                "publish_time": news_data.get("publish_time", ""),
                "analysis_time": datetime.now().isoformat(),
                "text_analysis": None,
                "image_analysis": [],
                "multimodal_analysis": None,
                "overall_sentiment": None,
                "overall_topics": [],
                "keywords": [],
                "summary": ""
            }
            
            # 文本分析
            if self.enable_text_analysis and "content" in news_data and news_data["content"]:
                text_analysis = self.perform_text_analysis(news_data["content"])
                analysis_result["text_analysis"] = text_analysis
                
                # 提取整体情感和主题
                if text_analysis:
                    analysis_result["overall_sentiment"] = text_analysis.get("sentiment", {})
                    analysis_result["overall_topics"] = text_analysis.get("topic", {}).get("top_topics", [])
                    analysis_result["keywords"] = text_analysis.get("keywords", [])
                    analysis_result["summary"] = text_analysis.get("summary", "")
            
            # 图像分析
            if self.enable_image_analysis:
                # 从原始新闻数据中获取图像
                raw_images = news_data.get("images", [])
                
                # 或者从处理后的新闻数据中获取图像
                processed_images = news_data.get("processed_images", [])
                
                # 合并图像来源
                all_images = []
                if raw_images:
                    all_images.extend(raw_images)
                if processed_images:
                    # 如果processed_images包含URL或路径，提取出来
                    for img_info in processed_images:
                        if isinstance(img_info, dict) and "url" in img_info:
                            all_images.append(img_info["url"])
                        elif isinstance(img_info, str):
                            all_images.append(img_info)
                
                # 对每张图像进行分析
                if all_images:
                    image_analysis_results = self.perform_batch_image_analysis(all_images[:5])  # 限制分析的图像数量
                    analysis_result["image_analysis"] = image_analysis_results
            
            # 多模态分析（整合文本和图像分析结果）
            analysis_result["multimodal_analysis"] = self.perform_multimodal_analysis(
                analysis_result["text_analysis"],
                analysis_result["image_analysis"]
            )
            
            # 计算综合得分
            analysis_result["comprehensive_score"] = self.calculate_comprehensive_score(analysis_result)
            
            self.logger.debug(f"新闻分析完成: {news_data.get('title', '无标题')}")
            return analysis_result
            
        except Exception as e:
            self.logger.error(f"分析新闻时出错: {str(e)}", exc_info=True)
            return None
    
    def perform_text_analysis(self, text):
        """执行文本分析"""
        try:
            text_analysis = {}
            
            # 情感分析
            sentiment_result = self.text_model.analyze_sentiment(text)
            text_analysis["sentiment"] = sentiment_result
            
            # 主题分类
            topic_result = self.text_model.classify_topic(text)
            text_analysis["topic"] = topic_result
            
            # 关键词提取
            keywords = self.text_model.extract_keywords(text, top_k=15)
            text_analysis["keywords"] = keywords
            
            # 文本摘要
            summary = self.text_model.summarize_text(text, max_length=200)
            text_analysis["summary"] = summary
            
            # 文本统计
            tokens = tokenize_text(text)
            text_analysis["statistics"] = {
                "word_count": len(tokens),
                "unique_word_count": len(set(tokens)),
                "sentence_count": text.count('。') + text.count('!') + text.count('?'),
                "char_count": len(text)
            }
            
            return text_analysis
            
        except Exception as e:
            self.logger.error(f"执行文本分析时出错: {str(e)}", exc_info=True)
            return {}
    
    def perform_image_analysis(self, image_source):
        """执行单张图像分析"""
        try:
            image_analysis = {
                "image_source": image_source,
                "analysis_time": datetime.now().isoformat()
            }
            
            # 图像分类
            classification_result = self.image_model.classify_image(image_source)
            if classification_result:
                image_analysis["classification"] = classification_result
            
            # 目标检测
            detection_result = self.image_model.detect_objects(image_source)
            if detection_result:
                image_analysis["object_detection"] = detection_result
            
            # 图像特征提取
            features_result = self.image_model.extract_image_features(image_source)
            if features_result:
                image_analysis["features"] = features_result
            
            # 图像安全性分析
            safety_result = self.image_model.analyze_image_safety(image_source)
            if safety_result:
                image_analysis["safety"] = safety_result
            
            return image_analysis
            
        except Exception as e:
            self.logger.error(f"执行图像分析时出错: {str(e)}", exc_info=True)
            return {"image_source": image_source, "error": str(e)}
    
    def perform_batch_image_analysis(self, image_sources):
        """批量执行图像分析"""
        results = []
        
        with ThreadPoolExecutor(max_workers=min(self.max_workers, 4)) as executor:  # 限制图像分析的线程数
            future_to_image = {executor.submit(self.perform_image_analysis, img_src): img_src for img_src in image_sources}
            
            for future in as_completed(future_to_image):
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                except Exception as e:
                    self.logger.error(f"批量图像分析时出错: {str(e)}", exc_info=True)
        
        return results
    
    def perform_multimodal_analysis(self, text_analysis, image_analysis_results):
        """执行多模态分析（整合文本和图像分析结果）"""
        try:
            multimodal_analysis = {
                "text_image_consistency": 0.0,
                "enhanced_topics": [],
                "enhanced_keywords": [],
                "multimodal_summary": ""
            }
            
            if not text_analysis or not image_analysis_results:
                return multimodal_analysis
            
            # 计算文本和图像的一致性
            text_topics = set()
            if "topic" in text_analysis and "top_topics" in text_analysis["topic"]:
                for topic in text_analysis["topic"]["top_topics"]:
                    text_topics.add(topic["topic_label"])
            
            image_topics = set()
            for img_analysis in image_analysis_results:
                if "classification" in img_analysis and "top_categories" in img_analysis["classification"]:
                    for category in img_analysis["classification"]["top_categories"]:
                        image_topics.add(category["category_label"])
                
                # 也考虑目标检测结果
                if "object_detection" in img_analysis and "detected_objects" in img_analysis["object_detection"]:
                    for obj in img_analysis["object_detection"]["detected_objects"]:
                        image_topics.add(obj["object_label"])
            
            # 计算交集大小
            intersection = text_topics.intersection(image_topics)
            if text_topics and image_topics:
                consistency_score = len(intersection) / max(len(text_topics), len(image_topics))
                multimodal_analysis["text_image_consistency"] = round(consistency_score, 4)
            
            # 增强的主题（结合文本和图像的主题）
            enhanced_topics = []
            all_topics = text_topics.union(image_topics)
            
            # 为每个主题计算重要性得分
            for topic in all_topics:
                topic_score = 0.0
                
                # 来自文本的分数
                if topic in text_topics:
                    for text_topic in text_analysis["topic"]["top_topics"]:
                        if text_topic["topic_label"] == topic:
                            topic_score += text_topic["score"] * 0.6  # 文本主题权重更高
                            break
                
                # 来自图像的分数
                img_scores = []
                for img_analysis in image_analysis_results:
                    # 分类得分
                    if "classification" in img_analysis and "top_categories" in img_analysis["classification"]:
                        for cat in img_analysis["classification"]["top_categories"]:
                            if cat["category_label"] == topic:
                                img_scores.append(cat["score"])
                                break
                    
                    # 目标检测得分
                    if "object_detection" in img_analysis and "detected_objects" in img_analysis["object_detection"]:
                        for obj in img_analysis["object_detection"]["detected_objects"]:
                            if obj["object_label"] == topic:
                                img_scores.append(obj["confidence"])
                                break
                
                if img_scores:
                    topic_score += sum(img_scores) / len(img_scores) * 0.4  # 图像主题权重较低
                
                if topic_score > 0:
                    enhanced_topics.append({
                        "topic": topic,
                        "score": round(topic_score, 4),
                        "sources": [
                            "text" if topic in text_topics else "",
                            "image" if topic in image_topics else ""
                        ]
                    })
            
            # 排序增强主题
            enhanced_topics.sort(key=lambda x: x["score"], reverse=True)
            multimodal_analysis["enhanced_topics"] = enhanced_topics[:5]  # 只保留前5个
            
            # 增强的关键词（这里简化处理）
            multimodal_analysis["enhanced_keywords"] = text_analysis.get("keywords", [])[:10]
            
            # 多模态摘要（结合文本摘要和图像内容）
            text_summary = text_analysis.get("summary", "")
            
            # 从图像分析中提取关键信息
            image_key_info = []
            for img_analysis in image_analysis_results:
                if "classification" in img_analysis and "main_category_label" in img_analysis["classification"]:
                    image_key_info.append(f"配图包含{img_analysis['classification']['main_category_label']}")
                
                if "object_detection" in img_analysis and "detected_objects" in img_analysis["object_detection"]:
                    if img_analysis["object_detection"]["detected_objects"]:
                        objects = ",".join([obj["object_label"] for obj in img_analysis["object_detection"]["detected_objects"][:3]])
                        image_key_info.append(f"图片中可见{objects}")
            
            # 生成多模态摘要
            if image_key_info:
                image_summary = "；".join(image_key_info[:2]) + "。"
                multimodal_summary = text_summary + " " + image_summary
            else:
                multimodal_summary = text_summary
            
            multimodal_analysis["multimodal_summary"] = multimodal_summary
            
            return multimodal_analysis
            
        except Exception as e:
            self.logger.error(f"执行多模态分析时出错: {str(e)}", exc_info=True)
            return {"error": str(e)}
    
    def calculate_comprehensive_score(self, analysis_result):
        """计算新闻的综合得分"""
        try:
            # 基础分数
            base_score = 5.0
            
            # 情感分数调整
            if analysis_result["overall_sentiment"]:
                sentiment_score = analysis_result["overall_sentiment"].get("confidence", 0.0)
                if analysis_result["overall_sentiment"]["sentiment_label"] == "正面":
                    base_score += sentiment_score * 1.0
                elif analysis_result["overall_sentiment"]["sentiment_label"] == "负面":
                    base_score -= sentiment_score * 0.5
            
            # 主题明确性调整
            if analysis_result["overall_topics"]:
                main_topic_score = analysis_result["overall_topics"][0].get("score", 0.0)
                base_score += main_topic_score * 2.0
            
            # 文本质量调整
            if analysis_result["text_analysis"] and "statistics" in analysis_result["text_analysis"]:
                stats = analysis_result["text_analysis"]["statistics"]
                # 文本长度适中（500-2000字）得分更高
                if 500 <= stats["char_count"] <= 2000:
                    base_score += 1.0
                elif stats["char_count"] > 2000:
                    base_score -= 0.5
                
                # 词汇丰富度
                if stats["word_count"] > 0:
                    richness = stats["unique_word_count"] / stats["word_count"]
                    base_score += richness * 2.0
            
            # 多模态一致性调整
            if analysis_result["multimodal_analysis"]:
                consistency = analysis_result["multimodal_analysis"].get("text_image_consistency", 0.0)
                base_score += consistency * 1.5
            
            # 图像质量调整
            if analysis_result["image_analysis"]:
                # 有图像比没有图像得分高
                base_score += min(1.0, len(analysis_result["image_analysis"]) * 0.3)
                
                # 图像安全性
                safe_images = 0
                for img_analysis in analysis_result["image_analysis"]:
                    if "safety" in img_analysis and img_analysis["safety"].get("is_safe", True):
                        safe_images += 1
                
                safety_ratio = safe_images / len(analysis_result["image_analysis"]) if analysis_result["image_analysis"] else 1.0
                base_score += safety_ratio * 0.5
            
            # 限制分数范围在0-10之间
            final_score = max(0.0, min(10.0, base_score))
            
            return round(final_score, 2)
            
        except Exception as e:
            self.logger.error(f"计算综合得分时出错: {str(e)}", exc_info=True)
            return 5.0  # 默认中间分数
    
    def analyze_all_news(self):
        """分析所有处理后的新闻数据"""
        self.logger.info("开始分析所有新闻数据...")
        
        # 加载处理后的数据
        processed_news = self.data_storage.load_all_processed_news()
        self.logger.info(f"加载了 {len(processed_news)} 条处理后的新闻数据")
        
        if not processed_news:
            self.logger.warning("没有找到处理后的新闻数据，跳过分析")
            return
        
        # 批量分析新闻
        batch_size = self.config.get("batch_size", 50)
        total_analyzed = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_news = {}
            
            for i in range(0, len(processed_news), batch_size):
                batch = processed_news[i:i+batch_size]
                self.logger.info(f"分析批次 {i//batch_size + 1}/{(len(processed_news)+batch_size-1)//batch_size}")
                
                # 提交分析任务
                for news in batch:
                    future = executor.submit(self.analyze_single_news, news)
                    future_to_news[future] = news.get("title", "无标题")
                
                # 处理分析结果
                for future in as_completed(future_to_news):
                    title = future_to_news[future]
                    try:
                        analysis_result = future.result()
                        if analysis_result:
                            # 保存分析结果
                            self.data_storage.save_analysis_result(analysis_result)
                            total_analyzed += 1
                            
                            if total_analyzed % 50 == 0:
                                self.logger.info(f"已分析 {total_analyzed} 条新闻")
                    except Exception as e:
                        self.logger.error(f"处理新闻分析结果时出错 ({title}): {str(e)}", exc_info=True)
            
        # 生成分析报告
        self.generate_analysis_report()
        
        self.logger.info(f"新闻分析完成！共分析 {total_analyzed} 条新闻")
    
    def generate_analysis_report(self):
        """生成总体分析报告"""
        self.logger.info("开始生成分析报告...")
        
        # 加载所有分析结果
        analysis_results = self.data_storage.load_all_analysis_results()
        
        if not analysis_results:
            self.logger.warning("没有找到分析结果，跳过报告生成")
            return
        
        # 计算统计指标
        report = {
            "generated_at": datetime.now().isoformat(),
            "total_news_analyzed": len(analysis_results),
            "sentiment_distribution": {},
            "topic_distribution": {},
            "source_distribution": {},
            "average_comprehensive_score": 0.0,
            "top_rated_news": [],
            "lowest_rated_news": []
        }
        
        # 统计情感分布
        for result in analysis_results:
            if result["overall_sentiment"]:
                sentiment_label = result["overall_sentiment"].get("sentiment_label", "未知")
                report["sentiment_distribution"][sentiment_label] = \
                    report["sentiment_distribution"].get(sentiment_label, 0) + 1
        
        # 统计主题分布
        topic_counter = {}
        for result in analysis_results:
            if result["overall_topics"]:
                main_topic = result["overall_topics"][0].get("topic_label", "未知")
                topic_counter[main_topic] = topic_counter.get(main_topic, 0) + 1
        
        # 转换为列表格式
        report["topic_distribution"] = [
            {"topic": topic, "count": count}
            for topic, count in topic_counter.items()
        ]
        report["topic_distribution"].sort(key=lambda x: x["count"], reverse=True)
        
        # 统计来源分布
        for result in analysis_results:
            source = result.get("source", "未知")
            report["source_distribution"][source] = \
                report["source_distribution"].get(source, 0) + 1
        
        # 计算平均综合得分
        scores = [result.get("comprehensive_score", 0.0) for result in analysis_results]
        if scores:
            report["average_comprehensive_score"] = round(sum(scores) / len(scores), 2)
        
        # 找出评分最高和最低的新闻
        scored_news = [(result.get("comprehensive_score", 0.0), result) for result in analysis_results]
        scored_news.sort(key=lambda x: x[0], reverse=True)
        
        # 保留前10条最高评分的新闻
        report["top_rated_news"] = [
            {
                "title": news["title"],
                "score": score,
                "source": news["source"],
                "sentiment": news["overall_sentiment"].get("sentiment_label", "未知") if news["overall_sentiment"] else "未知"
            }
            for score, news in scored_news[:10]
        ]
        
        # 保留前10条最低评分的新闻
        report["lowest_rated_news"] = [
            {
                "title": news["title"],
                "score": score,
                "source": news["source"],
                "sentiment": news["overall_sentiment"].get("sentiment_label", "未知") if news["overall_sentiment"] else "未知"
            }
            for score, news in scored_news[-10:]
        ]
        report["lowest_rated_news"].reverse()  # 按分数升序排列
        
        # 保存报告
        report_path = os.path.join(self.analysis_results_dir, "news_analysis_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"分析报告已保存到 {report_path}")
        return report

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "data_dir": "../../data",
        "max_workers": 4,
        "batch_size": 20,
        "enable_text_analysis": True,
        "enable_image_analysis": True
    }
    
    analyzer = NewsAnalyzer(config)
    
    # 测试单条新闻分析
    # sample_news = {
    #     "title": "人工智能技术在新闻领域的应用取得重大突破",
    #     "content": "近日，人工智能技术在新闻领域的应用取得重大突破。研究人员开发了一种新型的AI新闻写作系统，能够在几秒钟内生成高质量的新闻报道...",
    #     "url": "https://example.com/news/123",
    #     "source_name": "示例新闻网",
    #     "category": "科技",
    #     "publish_time": "2025-09-15T10:00:00"
    # }
    # 
    # result = analyzer.analyze_single_news(sample_news)
    # print(f"分析结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
    
    # 分析所有新闻
    analyzer.analyze_all_news()