#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ConfigManager模块
负责系统配置的读取、验证和管理
"""

import os
import sys
import logging
import json
import yaml
from datetime import datetime
from typing import Dict, Any, Optional, List, Union

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

class ConfigManager:
    """配置管理类，提供配置的读取、验证和更新功能"""
    
    def __init__(self, config_path: str = None):
        """初始化配置管理器"""
        # 默认配置文件路径
        default_config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "config")
        
        self.config_path = config_path if config_path else default_config_path
        self.logger = logging.getLogger("ConfigManager")
        
        # 确保配置目录存在
        self._ensure_config_directory()
        
        # 默认配置文件路径
        self.default_config_file = os.path.join(self.config_path, "default_config.json")
        self.user_config_file = os.path.join(self.config_path, "user_config.json")
        self.local_config_file = os.path.join(self.config_path, "local_config.json")
        self.env_config_file = os.path.join(self.config_path, "env_config.yaml")
        
        # 配置缓存
        self.config_cache = {}
        
        # 默认配置模板
        self.default_config_template = self._get_default_config_template()
        
        # 初始化配置文件
        self._init_config_files()
        
        # 加载配置
        self.config = self._load_config()
        
        self.logger.info("配置管理器初始化完成")
    
    def _ensure_config_directory(self):
        """确保配置目录存在"""
        try:
            os.makedirs(self.config_path, exist_ok=True)
            self.logger.debug(f"确保配置目录存在: {self.config_path}")
        except Exception as e:
            self.logger.error(f"创建配置目录失败: {str(e)}", exc_info=True)
            raise
    
    def _get_default_config_template(self) -> Dict[str, Any]:
        """获取默认配置模板"""
        return {
            # 系统基本配置
            "system": {
                "name": "NewsAI_Analyzer",
                "version": "1.0.0",
                "debug": False,
                "log_level": "INFO",
                "log_file": "logs/news_ai_analyzer.log",
                "max_workers": 4,
                "timeout": 30
            },
            
            # 数据存储配置
            "data": {
                "data_dir": "data",
                "enable_cache": True,
                "cache_size": 1000,
                "batch_size": 32,
                "auto_backup": True,
                "backup_interval_days": 7,
                "max_backups": 5
            },
            
            # 爬虫配置
            "crawler": {
                "enabled": True,
                "max_retries": 3,
                "retry_delay": 5,
                "timeout": 30,
                "request_interval": 1,
                "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/96.0.4664.110 Safari/537.36",
                "proxy_enabled": False,
                "proxies": {},
                "sources": {
                    "xinhua": {
                        "enabled": True,
                        "url": "https://www.xinhuanet.com/",
                        "categories": ["politics", "economy", "technology", "culture", "sports"],
                        "max_articles_per_category": 50
                    },
                    "people": {
                        "enabled": True,
                        "url": "http://www.people.com.cn/",
                        "categories": ["politics", "economy", "technology", "culture", "education"],
                        "max_articles_per_category": 50
                    },
                    "netease": {
                        "enabled": True,
                        "url": "https://www.163.com/",
                        "categories": ["news", "tech", "sports", "finance", "auto"],
                        "max_articles_per_category": 50
                    },
                    "sina": {
                        "enabled": True,
                        "url": "https://www.sina.com.cn/",
                        "categories": ["news", "tech", "sports", "finance", "entertainment"],
                        "max_articles_per_category": 50
                    }
                }
            },
            
            # 数据预处理配置
            "preprocessing": {
                "enabled": True,
                "clean_html": True,
                "remove_stopwords": True,
                "lemmatize": True,
                "normalize_whitespace": True,
                "max_length": 10000,
                "min_length": 100,
                "enable_tfidf": True,
                "tfidf_max_features": 5000,
                "enable_word2vec": False,
                "word2vec_dim": 300
            },
            
            # 模型配置
            "models": {
                "text": {
                    "enabled": True,
                    "model_name": "bert-base-chinese",
                    "max_seq_length": 512,
                    "batch_size": 16,
                    "learning_rate": 2e-5,
                    "num_epochs": 3,
                    "cache_dir": "models/cache",
                    "fine_tune": False,
                    "sentiment_analysis": {
                        "enabled": True,
                        "positive_threshold": 0.6,
                        "negative_threshold": 0.4
                    },
                    "topic_modeling": {
                        "enabled": True,
                        "num_topics": 10,
                        "top_n_words": 10
                    },
                    "keyword_extraction": {
                        "enabled": True,
                        "top_n": 10
                    },
                    "summarization": {
                        "enabled": True,
                        "max_length": 150,
                        "min_length": 50,
                        "length_penalty": 1.0,
                        "num_beams": 4
                    }
                },
                "image": {
                    "enabled": True,
                    "model_name": "resnet50",
                    "image_size": 224,
                    "batch_size": 32,
                    "learning_rate": 0.001,
                    "num_epochs": 5,
                    "pretrained": True,
                    "fine_tune": False,
                    "category_classification": {
                        "enabled": True,
                        "confidence_threshold": 0.7
                    },
                    "object_detection": {
                        "enabled": True,
                        "confidence_threshold": 0.5
                    },
                    "feature_extraction": {
                        "enabled": True
                    },
                    "safe_search": {
                        "enabled": True
                    }
                },
                "multimodal": {
                    "enabled": True,
                    "fusion_method": "late",
                    "weights": {
                        "text": 0.6,
                        "image": 0.4
                    }
                }
            },
            
            # 推荐系统配置
            "recommendation": {
                "enabled": True,
                "method": "content_based",  # content_based, collaborative_filtering, hybrid
                "n_recommendations": 10,
                "update_interval_minutes": 60,
                "user_profiling": {
                    "enabled": True,
                    "update_interval_days": 1
                },
                "similarity_metric": "cosine",  # cosine, euclidean, manhattan
                "cold_start_strategy": "popular_based",  # popular_based, random, content_based
                "enable_diversity": True,
                "diversity_factor": 0.3,
                "enable_serendipity": True,
                "serendipity_factor": 0.1
            },
            
            # API服务配置
            "api": {
                "enabled": True,
                "host": "0.0.0.0",
                "port": 5000,
                "debug": False,
                "threaded": True,
                "workers": 4,
                "timeout": 60,
                "cors_enabled": True,
                "api_key_required": False,
                "auth_method": "none",  # none, api_key, oauth2
                "rate_limit": {
                    "enabled": False,
                    "requests_per_minute": 100
                },
                "swagger_enabled": True,
                "swagger_url": "/swagger"
            },
            
            # 定时任务配置
            "scheduler": {
                "enabled": True,
                "crawl_schedule": "0 */3 * * *",  # 每3小时爬取一次
                "process_schedule": "15 */3 * * *",  # 每3小时处理一次
                "analyze_schedule": "30 */3 * * *",  # 每3小时分析一次
                "recommend_schedule": "45 */3 * * *",  # 每3小时更新推荐一次
                "backup_schedule": "0 2 * * 0"  # 每周日凌晨2点备份一次
            },
            
            # 第三方服务配置
            "third_party": {
                "openai": {
                    "enabled": False,
                    "api_key": "",
                    "model": "gpt-3.5-turbo",
                    "max_tokens": 1000,
                    "temperature": 0.7
                },
                "huggingface": {
                    "enabled": False,
                    "api_key": "",
                    "cache_dir": "models/huggingface"
                },
                "baidu_ai": {
                    "enabled": False,
                    "app_id": "",
                    "api_key": "",
                    "secret_key": ""
                },
                "tencent_ai": {
                    "enabled": False,
                    "app_id": "",
                    "app_key": ""
                }
            },
            
            # 监控和日志配置
            "monitoring": {
                "enabled": False,
                "metrics_port": 9100,
                "log_metrics": True,
                "alerting": {
                    "enabled": False,
                    "email_notifications": False,
                    "slack_notifications": False
                }
            },
            
            # 安全配置
            "security": {
                "cors_origins": ["*"],
                "csrf_protection": False,
                "xss_protection": True,
                "content_security_policy": "default-src 'self'",
                "session_timeout": 3600,
                "encryption_enabled": False,
                "ssl_enabled": False,
                "ssl_cert_path": "",
                "ssl_key_path": ""
            }
        }
    
    def _init_config_files(self):
        """初始化配置文件"""
        try:
            # 创建默认配置文件（如果不存在）
            if not os.path.exists(self.default_config_file):
                with open(self.default_config_file, "w", encoding="utf-8") as f:
                    json.dump(self.default_config_template, f, ensure_ascii=False, indent=2)
                self.logger.info(f"创建默认配置文件: {self.default_config_file}")
            
            # 创建用户配置文件（如果不存在）
            if not os.path.exists(self.user_config_file):
                with open(self.user_config_file, "w", encoding="utf-8") as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
                self.logger.info(f"创建用户配置文件: {self.user_config_file}")
            
            # 创建本地配置文件（如果不存在）
            if not os.path.exists(self.local_config_file):
                with open(self.local_config_file, "w", encoding="utf-8") as f:
                    json.dump({}, f, ensure_ascii=False, indent=2)
                self.logger.info(f"创建本地配置文件: {self.local_config_file}")
            
            # 创建环境配置文件（如果不存在）
            if not os.path.exists(self.env_config_file):
                with open(self.env_config_file, "w", encoding="utf-8") as f:
                    yaml.dump({}, f, default_flow_style=False, allow_unicode=True)
                self.logger.info(f"创建环境配置文件: {self.env_config_file}")
            
        except Exception as e:
            self.logger.error(f"初始化配置文件失败: {str(e)}", exc_info=True)
            raise
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件，按照优先级合并配置"""
        try:
            # 1. 加载默认配置
            default_config = self._load_json_file(self.default_config_file)
            
            # 2. 加载用户配置
            user_config = self._load_json_file(self.user_config_file)
            
            # 3. 加载本地配置
            local_config = self._load_json_file(self.local_config_file)
            
            # 4. 加载环境配置
            env_config = self._load_yaml_file(self.env_config_file)
            
            # 5. 合并配置（优先级：环境配置 > 本地配置 > 用户配置 > 默认配置）
            merged_config = self._merge_configs(
                default_config,
                user_config,
                local_config,
                env_config
            )
            
            # 6. 验证配置
            self._validate_config(merged_config)
            
            return merged_config
            
        except Exception as e:
            self.logger.error(f"加载配置失败: {str(e)}", exc_info=True)
            raise
    
    def _load_json_file(self, file_path: str) -> Dict[str, Any]:
        """加载JSON配置文件"""
        try:
            if not os.path.exists(file_path):
                self.logger.warning(f"配置文件不存在: {file_path}")
                return {}
            
            with open(file_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            
            self.logger.debug(f"成功加载JSON配置文件: {file_path}")
            return config
            
        except json.JSONDecodeError as e:
            self.logger.error(f"解析JSON配置文件失败: {file_path}, 错误: {str(e)}", exc_info=True)
            return {}
        except Exception as e:
            self.logger.error(f"加载配置文件失败: {file_path}, 错误: {str(e)}", exc_info=True)
            return {}
    
    def _load_yaml_file(self, file_path: str) -> Dict[str, Any]:
        """加载YAML配置文件"""
        try:
            if not os.path.exists(file_path):
                self.logger.warning(f"配置文件不存在: {file_path}")
                return {}
            
            with open(file_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
            
            # 确保返回字典类型
            config = config if config is not None else {}
            
            self.logger.debug(f"成功加载YAML配置文件: {file_path}")
            return config
            
        except yaml.YAMLError as e:
            self.logger.error(f"解析YAML配置文件失败: {file_path}, 错误: {str(e)}", exc_info=True)
            return {}
        except Exception as e:
            self.logger.error(f"加载配置文件失败: {file_path}, 错误: {str(e)}", exc_info=True)
            return {}
    
    def _merge_configs(self, *configs: Dict[str, Any]) -> Dict[str, Any]:
        """深度合并多个配置字典"""
        result = {}
        
        for config in configs:
            for key, value in config.items():
                if key in result:
                    # 如果两者都是字典，递归合并
                    if isinstance(result[key], dict) and isinstance(value, dict):
                        result[key] = self._merge_configs(result[key], value)
                    # 否则，用新值覆盖旧值
                    else:
                        result[key] = value
                else:
                    result[key] = value
        
        return result
    
    def _validate_config(self, config: Dict[str, Any]) -> None:
        """验证配置的有效性"""
        try:
            # 验证必填配置项
            required_sections = ["system", "data", "crawler", "preprocessing", "models", "recommendation", "api"]
            for section in required_sections:
                if section not in config:
                    self.logger.error(f"配置缺少必要部分: {section}")
                    raise ValueError(f"配置缺少必要部分: {section}")
            
            # 验证系统配置
            if "log_level" in config["system"]:
                valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
                log_level = config["system"]["log_level"].upper()
                if log_level not in valid_log_levels:
                    self.logger.warning(f"无效的日志级别: {log_level}，使用默认值: INFO")
                    config["system"]["log_level"] = "INFO"
            
            # 验证API配置
            if "port" in config["api"]:
                port = config["api"]["port"]
                if not isinstance(port, int) or port < 0 or port > 65535:
                    self.logger.error(f"无效的API端口: {port}")
                    raise ValueError(f"无效的API端口: {port}")
            
            # 验证爬虫配置
            if "request_interval" in config["crawler"]:
                interval = config["crawler"]["request_interval"]
                if not isinstance(interval, (int, float)) or interval < 0:
                    self.logger.error(f"无效的请求间隔: {interval}")
                    raise ValueError(f"无效的请求间隔: {interval}")
            
            # 验证推荐系统配置
            if "method" in config["recommendation"]:
                valid_methods = ["content_based", "collaborative_filtering", "hybrid"]
                method = config["recommendation"]["method"]
                if method not in valid_methods:
                    self.logger.warning(f"无效的推荐方法: {method}，使用默认值: content_based")
                    config["recommendation"]["method"] = "content_based"
            
            self.logger.info("配置验证通过")
            
        except Exception as e:
            self.logger.error(f"配置验证失败: {str(e)}", exc_info=True)
            raise
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，支持点分隔符访问嵌套配置"""
        try:
            # 检查缓存
            if key in self.config_cache:
                return self.config_cache[key]
            
            # 解析键路径
            parts = key.split(".")
            value = self.config
            
            for part in parts:
                if isinstance(value, dict) and part in value:
                    value = value[part]
                else:
                    return default
            
            # 更新缓存
            self.config_cache[key] = value
            
            return value
            
        except Exception as e:
            self.logger.error(f"获取配置失败: {key}, 错误: {str(e)}", exc_info=True)
            return default
    
    def set(self, key: str, value: Any) -> bool:
        """设置配置值，支持点分隔符访问嵌套配置"""
        try:
            # 解析键路径
            parts = key.split(".")
            config = self.config
            
            # 遍历路径，找到目标位置
            for i, part in enumerate(parts[:-1]):
                if part not in config or not isinstance(config[part], dict):
                    config[part] = {}
                config = config[part]
            
            # 设置值
            config[parts[-1]] = value
            
            # 清除缓存
            self.config_cache = {}
            
            self.logger.debug(f"设置配置: {key} = {value}")
            return True
            
        except Exception as e:
            self.logger.error(f"设置配置失败: {key}, 错误: {str(e)}", exc_info=True)
            return False
    
    def has(self, key: str) -> bool:
        """检查配置是否存在"""
        try:
            # 解析键路径
            parts = key.split(".")
            value = self.config
            
            for part in parts:
                if isinstance(value, dict) and part in value:
                    value = value[part]
                else:
                    return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"检查配置存在性失败: {key}, 错误: {str(e)}", exc_info=True)
            return False
    
    def update(self, config: Dict[str, Any]) -> bool:
        """更新配置"""
        try:
            # 合并配置
            self.config = self._merge_configs(self.config, config)
            
            # 验证配置
            self._validate_config(self.config)
            
            # 清除缓存
            self.config_cache = {}
            
            self.logger.info("配置更新成功")
            return True
            
        except Exception as e:
            self.logger.error(f"更新配置失败: {str(e)}", exc_info=True)
            return False
    
    def save_user_config(self, config: Dict[str, Any] = None) -> bool:
        """保存用户配置"""
        try:
            # 如果未提供配置，则保存当前用户配置
            if config is None:
                user_config = self._load_json_file(self.user_config_file)
            else:
                user_config = config
            
            # 保存配置到文件
            with open(self.user_config_file, "w", encoding="utf-8") as f:
                json.dump(user_config, f, ensure_ascii=False, indent=2)
            
            # 重新加载配置
            self.config = self._load_config()
            
            self.logger.info(f"用户配置已保存到: {self.user_config_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"保存用户配置失败: {str(e)}", exc_info=True)
            return False
    
    def save_local_config(self, config: Dict[str, Any] = None) -> bool:
        """保存本地配置"""
        try:
            # 如果未提供配置，则保存当前本地配置
            if config is None:
                local_config = self._load_json_file(self.local_config_file)
            else:
                local_config = config
            
            # 保存配置到文件
            with open(self.local_config_file, "w", encoding="utf-8") as f:
                json.dump(local_config, f, ensure_ascii=False, indent=2)
            
            # 重新加载配置
            self.config = self._load_config()
            
            self.logger.info(f"本地配置已保存到: {self.local_config_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"保存本地配置失败: {str(e)}", exc_info=True)
            return False
    
    def reset_to_default(self) -> bool:
        """重置配置为默认值"""
        try:
            # 清空用户配置和本地配置
            empty_config = {}
            
            # 保存空的用户配置
            with open(self.user_config_file, "w", encoding="utf-8") as f:
                json.dump(empty_config, f, ensure_ascii=False, indent=2)
            
            # 保存空的本地配置
            with open(self.local_config_file, "w", encoding="utf-8") as f:
                json.dump(empty_config, f, ensure_ascii=False, indent=2)
            
            # 重新加载配置
            self.config = self._load_config()
            
            self.logger.info("配置已重置为默认值")
            return True
            
        except Exception as e:
            self.logger.error(f"重置配置失败: {str(e)}", exc_info=True)
            return False
    
    def export_config(self, export_path: str) -> bool:
        """导出当前配置"""
        try:
            # 确保导出目录存在
            export_dir = os.path.dirname(export_path)
            if export_dir and not os.path.exists(export_dir):
                os.makedirs(export_dir, exist_ok=True)
            
            # 导出配置到文件
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"配置已导出到: {export_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"导出配置失败: {str(e)}", exc_info=True)
            return False
    
    def import_config(self, import_path: str) -> bool:
        """导入配置"""
        try:
            # 检查导入文件是否存在
            if not os.path.exists(import_path):
                self.logger.error(f"导入文件不存在: {import_path}")
                return False
            
            # 加载导入的配置
            imported_config = self._load_json_file(import_path)
            
            # 合并配置
            self.config = self._merge_configs(self.config, imported_config)
            
            # 验证配置
            self._validate_config(self.config)
            
            # 清除缓存
            self.config_cache = {}
            
            self.logger.info(f"配置已从: {import_path} 导入")
            return True
            
        except Exception as e:
            self.logger.error(f"导入配置失败: {str(e)}", exc_info=True)
            return False
    
    def get_all(self) -> Dict[str, Any]:
        """获取所有配置"""
        return self.config.copy()
    
    def refresh(self) -> bool:
        """刷新配置，重新从文件加载"""
        try:
            # 重新加载配置
            self.config = self._load_config()
            
            # 清除缓存
            self.config_cache = {}
            
            self.logger.info("配置已刷新")
            return True
            
        except Exception as e:
            self.logger.error(f"刷新配置失败: {str(e)}", exc_info=True)
            return False
    
    def get_config_summary(self) -> Dict[str, Any]:
        """获取配置摘要"""
        try:
            summary = {
                "system": {
                    "name": self.get("system.name"),
                    "version": self.get("system.version"),
                    "debug": self.get("system.debug"),
                    "log_level": self.get("system.log_level")
                },
                "data": {
                    "data_dir": self.get("data.data_dir"),
                    "enable_cache": self.get("data.enable_cache"),
                    "cache_size": self.get("data.cache_size")
                },
                "api": {
                    "host": self.get("api.host"),
                    "port": self.get("api.port"),
                    "debug": self.get("api.debug")
                },
                "crawler": {
                    "enabled": self.get("crawler.enabled"),
                    "sources": list(self.get("crawler.sources", {}).keys())
                },
                "models": {
                    "text": {
                        "enabled": self.get("models.text.enabled"),
                        "model_name": self.get("models.text.model_name")
                    },
                    "image": {
                        "enabled": self.get("models.image.enabled"),
                        "model_name": self.get("models.image.model_name")
                    }
                }
            }
            
            return summary
            
        except Exception as e:
            self.logger.error(f"获取配置摘要失败: {str(e)}", exc_info=True)
            return {}
    
    def get_log_config(self) -> Dict[str, Any]:
        """获取日志配置"""
        try:
            log_config = {
                "level": self.get("system.log_level", "INFO"),
                "file": self.get("system.log_file", "logs/news_ai_analyzer.log"),
                "debug": self.get("system.debug", False)
            }
            
            return log_config
            
        except Exception as e:
            self.logger.error(f"获取日志配置失败: {str(e)}", exc_info=True)
            return {
                "level": "INFO",
                "file": "logs/news_ai_analyzer.log",
                "debug": False
            }
    
    def get_api_config(self) -> Dict[str, Any]:
        """获取API配置"""
        try:
            api_config = {
                "host": self.get("api.host", "0.0.0.0"),
                "port": self.get("api.port", 5000),
                "debug": self.get("api.debug", False),
                "threaded": self.get("api.threaded", True),
                "workers": self.get("api.workers", 4),
                "timeout": self.get("api.timeout", 60),
                "cors_enabled": self.get("api.cors_enabled", True),
                "swagger_enabled": self.get("api.swagger_enabled", True),
                "swagger_url": self.get("api.swagger_url", "/swagger")
            }
            
            return api_config
            
        except Exception as e:
            self.logger.error(f"获取API配置失败: {str(e)}", exc_info=True)
            return {
                "host": "0.0.0.0",
                "port": 5000,
                "debug": False,
                "threaded": True,
                "workers": 4,
                "timeout": 60,
                "cors_enabled": True,
                "swagger_enabled": True,
                "swagger_url": "/swagger"
            }
    
    def get_crawler_config(self, source_name: str = None) -> Union[Dict[str, Any], None]:
        """获取爬虫配置，如果指定了来源名称，则返回特定来源的配置"""
        try:
            if source_name:
                # 获取特定来源的配置
                sources = self.get("crawler.sources", {})
                if source_name in sources:
                    return sources[source_name]
                else:
                    self.logger.warning(f"未找到来源配置: {source_name}")
                    return None
            else:
                # 获取所有爬虫配置
                crawler_config = {
                    "enabled": self.get("crawler.enabled", True),
                    "max_retries": self.get("crawler.max_retries", 3),
                    "retry_delay": self.get("crawler.retry_delay", 5),
                    "timeout": self.get("crawler.timeout", 30),
                    "request_interval": self.get("crawler.request_interval", 1),
                    "user_agent": self.get("crawler.user_agent"),
                    "proxy_enabled": self.get("crawler.proxy_enabled", False),
                    "proxies": self.get("crawler.proxies", {}),
                    "sources": self.get("crawler.sources", {})
                }
                
                return crawler_config
                
        except Exception as e:
            self.logger.error(f"获取爬虫配置失败: {str(e)}", exc_info=True)
            return None
    
    def get_model_config(self, model_type: str = None) -> Union[Dict[str, Any], None]:
        """获取模型配置，如果指定了模型类型，则返回特定类型的配置"""
        try:
            if model_type:
                # 获取特定类型的模型配置
                models = self.get("models", {})
                if model_type in models:
                    return models[model_type]
                else:
                    self.logger.warning(f"未找到模型配置: {model_type}")
                    return None
            else:
                # 获取所有模型配置
                return self.get("models", {})
                
        except Exception as e:
            self.logger.error(f"获取模型配置失败: {str(e)}", exc_info=True)
            return None
    
    def get_recommendation_config(self) -> Dict[str, Any]:
        """获取推荐系统配置"""
        try:
            recommendation_config = {
                "enabled": self.get("recommendation.enabled", True),
                "method": self.get("recommendation.method", "content_based"),
                "n_recommendations": self.get("recommendation.n_recommendations", 10),
                "update_interval_minutes": self.get("recommendation.update_interval_minutes", 60),
                "similarity_metric": self.get("recommendation.similarity_metric", "cosine"),
                "cold_start_strategy": self.get("recommendation.cold_start_strategy", "popular_based"),
                "enable_diversity": self.get("recommendation.enable_diversity", True),
                "diversity_factor": self.get("recommendation.diversity_factor", 0.3),
                "enable_serendipity": self.get("recommendation.enable_serendipity", True),
                "serendipity_factor": self.get("recommendation.serendipity_factor", 0.1)
            }
            
            return recommendation_config
            
        except Exception as e:
            self.logger.error(f"获取推荐系统配置失败: {str(e)}", exc_info=True)
            return {
                "enabled": True,
                "method": "content_based",
                "n_recommendations": 10,
                "update_interval_minutes": 60,
                "similarity_metric": "cosine",
                "cold_start_strategy": "popular_based",
                "enable_diversity": True,
                "diversity_factor": 0.3,
                "enable_serendipity": True,
                "serendipity_factor": 0.1
            }
    
    def get_third_party_config(self, service_name: str = None) -> Union[Dict[str, Any], None]:
        """获取第三方服务配置，如果指定了服务名称，则返回特定服务的配置"""
        try:
            if service_name:
                # 获取特定服务的配置
                third_party = self.get("third_party", {})
                if service_name in third_party:
                    return third_party[service_name]
                else:
                    self.logger.warning(f"未找到第三方服务配置: {service_name}")
                    return None
            else:
                # 获取所有第三方服务配置
                return self.get("third_party", {})
                
        except Exception as e:
            self.logger.error(f"获取第三方服务配置失败: {str(e)}", exc_info=True)
            return None

# 示例用法
if __name__ == "__main__":
    # 创建配置管理器实例
    config_manager = ConfigManager()
    
    # 获取配置
    system_name = config_manager.get("system.name")
    api_port = config_manager.get("api.port")
    
    print(f"系统名称: {system_name}")
    print(f"API端口: {api_port}")
    
    # 获取配置摘要
    summary = config_manager.get_config_summary()
    print("\n配置摘要:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    
    # 设置配置
    # config_manager.set("system.debug", True)
    # print(f"更新后的debug模式: {config_manager.get('system.debug')}")
    
    # 导出配置
    # config_manager.export_config("config_backup.json")
    
    # 获取日志配置
    # log_config = config_manager.get_log_config()
    # print(f"\n日志配置: {log_config}")