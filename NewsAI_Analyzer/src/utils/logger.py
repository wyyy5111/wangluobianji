#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Logger模块
负责系统日志的配置、记录和管理
"""

import os
import sys
import logging
import logging.handlers
import datetime
import traceback
from typing import Dict, Any, Optional, Union
import threading
import io
import json

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

class LoggerManager:
    """日志管理类，提供统一的日志记录功能"""
    
    # 单例模式实例
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        """实现单例模式"""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(LoggerManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self, config: Dict[str, Any] = None):
        """初始化日志管理器"""
        # 防止重复初始化
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        # 默认配置
        default_config = {
            "log_level": "INFO",
            "log_file": "logs/news_ai_analyzer.log",
            "max_bytes": 10*1024*1024,  # 10MB
            "backup_count": 5,
            "console_logging": True,
            "file_logging": True,
            "debug": False,
            "log_format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            "date_format": "%Y-%m-%d %H:%M:%S"
        }
        
        # 合并配置
        self.config = config if config else default_config
        self.config = {**default_config, **self.config}
        
        # 初始化日志器字典
        self.loggers = {}
        
        # 确保日志目录存在
        self._ensure_log_directory()
        
        # 初始化根日志器
        self._init_root_logger()
        
        self._initialized = True
        
        # 记录初始化信息
        self.get_logger("LoggerManager").info("日志管理器初始化完成")
    
    def _ensure_log_directory(self):
        """确保日志目录存在"""
        try:
            log_file = self.config.get("log_file", "logs/news_ai_analyzer.log")
            log_dir = os.path.dirname(log_file)
            
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
        except Exception as e:
            print(f"创建日志目录失败: {str(e)}", file=sys.stderr)
    
    def _init_root_logger(self):
        """初始化根日志器"""
        try:
            # 获取根日志器
            root_logger = logging.getLogger()
            
            # 设置根日志级别
            log_level = getattr(logging, self.config.get("log_level", "INFO").upper(), logging.INFO)
            root_logger.setLevel(log_level)
            
            # 清除已有的处理器
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)
            
            # 创建格式化器
            log_format = self.config.get("log_format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            date_format = self.config.get("date_format", "%Y-%m-%d %H:%M:%S")
            formatter = logging.Formatter(log_format, date_format)
            
            # 添加控制台处理器（如果启用）
            if self.config.get("console_logging", True):
                console_handler = logging.StreamHandler(sys.stdout)
                console_handler.setFormatter(formatter)
                root_logger.addHandler(console_handler)
            
            # 添加文件处理器（如果启用）
            if self.config.get("file_logging", True):
                log_file = self.config.get("log_file", "logs/news_ai_analyzer.log")
                max_bytes = self.config.get("max_bytes", 10*1024*1024)
                backup_count = self.config.get("backup_count", 5)
                
                # 创建滚动文件处理器
                file_handler = logging.handlers.RotatingFileHandler(
                    log_file,
                    maxBytes=max_bytes,
                    backupCount=backup_count,
                    encoding="utf-8"
                )
                file_handler.setFormatter(formatter)
                root_logger.addHandler(file_handler)
            
        except Exception as e:
            print(f"初始化根日志器失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def get_logger(self, name: str = "root") -> logging.Logger:
        """获取指定名称的日志器"""
        try:
            # 如果日志器已经存在，直接返回
            if name in self.loggers:
                return self.loggers[name]
            
            # 创建新的日志器
            logger = logging.getLogger(name)
            
            # 设置日志级别（继承根日志器的级别）
            log_level = getattr(logging, self.config.get("log_level", "INFO").upper(), logging.INFO)
            logger.setLevel(log_level)
            
            # 保存到字典中
            self.loggers[name] = logger
            
            return logger
            
        except Exception as e:
            print(f"获取日志器失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            # 返回根日志器作为备选
            return logging.getLogger()
    
    def set_log_level(self, level: Union[str, int]):
        """设置全局日志级别"""
        try:
            # 转换日志级别
            if isinstance(level, str):
                log_level = getattr(logging, level.upper(), logging.INFO)
            else:
                log_level = level
            
            # 更新配置
            self.config["log_level"] = logging.getLevelName(log_level)
            
            # 更新根日志器级别
            root_logger = logging.getLogger()
            root_logger.setLevel(log_level)
            
            # 更新所有已创建的日志器级别
            for logger in self.loggers.values():
                logger.setLevel(log_level)
            
            self.get_logger("LoggerManager").info(f"全局日志级别已设置为: {logging.getLevelName(log_level)}")
            
        except Exception as e:
            print(f"设置日志级别失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def enable_debug_mode(self):
        """启用调试模式"""
        try:
            self.config["debug"] = True
            self.set_log_level(logging.DEBUG)
            self.get_logger("LoggerManager").debug("调试模式已启用")
        except Exception as e:
            print(f"启用调试模式失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def disable_debug_mode(self):
        """禁用调试模式"""
        try:
            self.config["debug"] = False
            self.set_log_level(self.config.get("original_log_level", "INFO"))
            self.get_logger("LoggerManager").info("调试模式已禁用")
        except Exception as e:
            print(f"禁用调试模式失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def is_debug_mode(self) -> bool:
        """检查是否处于调试模式"""
        return self.config.get("debug", False)
    
    def log_exception(self, logger_name: str, exception: Exception, extra_info: Dict[str, Any] = None):
        """记录异常信息"""
        try:
            logger = self.get_logger(logger_name)
            
            # 构建异常信息
            exc_type = type(exception).__name__
            exc_message = str(exception)
            stack_trace = traceback.format_exc()
            
            # 构建日志消息
            log_message = f"异常: {exc_type} - {exc_message}\n堆栈跟踪:\n{stack_trace}"
            
            # 如果有额外信息，添加到日志消息中
            if extra_info:
                log_message += f"\n额外信息: {json.dumps(extra_info, ensure_ascii=False, indent=2)}"
            
            # 记录异常
            logger.error(log_message)
            
        except Exception as e:
            print(f"记录异常失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def log_dict(self, logger_name: str, data: Dict[str, Any], level: str = "INFO", message: str = ""):
        """记录字典类型数据"""
        try:
            logger = self.get_logger(logger_name)
            
            # 将字典转换为格式化的JSON字符串
            formatted_data = json.dumps(data, ensure_ascii=False, indent=2)
            
            # 构建日志消息
            log_message = f"{message}\n{formatted_data}" if message else formatted_data
            
            # 根据级别记录日志
            if level.upper() == "DEBUG":
                logger.debug(log_message)
            elif level.upper() == "INFO":
                logger.info(log_message)
            elif level.upper() == "WARNING" or level.upper() == "WARN":
                logger.warning(log_message)
            elif level.upper() == "ERROR":
                logger.error(log_message)
            elif level.upper() == "CRITICAL" or level.upper() == "FATAL":
                logger.critical(log_message)
            else:
                logger.info(log_message)
            
        except Exception as e:
            print(f"记录字典数据失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def log_object(self, logger_name: str, obj: Any, level: str = "INFO", message: str = ""):
        """记录对象信息"""
        try:
            logger = self.get_logger(logger_name)
            
            # 获取对象的类名
            class_name = obj.__class__.__name__
            
            # 尝试将对象转换为字典
            try:
                # 如果对象有__dict__属性，使用它
                if hasattr(obj, '__dict__'):
                    obj_dict = {k: v for k, v in obj.__dict__.items() 
                               if not k.startswith('_') or k in ['_name', '_level']}
                # 如果对象是可序列化的，尝试直接序列化
                else:
                    obj_dict = json.loads(json.dumps(obj))
            except Exception:
                # 如果无法序列化，使用字符串表示
                obj_dict = str(obj)
            
            # 构建日志消息
            base_message = f"对象信息 - 类名: {class_name}"
            if message:
                base_message = f"{message} - {base_message}"
            
            # 记录对象信息
            self.log_dict(logger_name, obj_dict, level, base_message)
            
        except Exception as e:
            print(f"记录对象信息失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def start_performance_logging(self, logger_name: str, operation_name: str) -> Dict[str, Any]:
        """开始性能日志记录"""
        try:
            # 记录开始时间
            start_time = datetime.datetime.now()
            
            # 返回上下文信息，用于结束时使用
            return {
                "logger_name": logger_name,
                "operation_name": operation_name,
                "start_time": start_time,
                "start_timestamp": datetime.datetime.timestamp(start_time)
            }
            
        except Exception as e:
            print(f"开始性能日志记录失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return None
    
    def end_performance_logging(self, context: Dict[str, Any], extra_info: Dict[str, Any] = None):
        """结束性能日志记录并输出结果"""
        try:
            if not context:
                return
            
            # 获取结束时间
            end_time = datetime.datetime.now()
            start_time = context.get("start_time")
            
            if not start_time:
                return
            
            # 计算耗时
            duration = (end_time - start_time).total_seconds()
            
            # 构建日志消息
            operation_name = context.get("operation_name", "未知操作")
            message = f"操作 '{operation_name}' 执行完成，耗时: {duration:.4f} 秒"
            
            # 准备日志数据
            log_data = {
                "operation": operation_name,
                "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S.%f"),
                "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S.%f"),
                "duration_seconds": duration
            }
            
            # 添加额外信息
            if extra_info:
                log_data.update(extra_info)
            
            # 记录性能日志
            self.log_dict(context.get("logger_name", "Performance"), log_data, "INFO", message)
            
        except Exception as e:
            print(f"结束性能日志记录失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def capture_logs(self, logger_name: str, func, *args, **kwargs) -> Dict[str, Any]:
        """捕获函数执行过程中的日志"""
        try:
            # 创建内存流处理器
            stream = io.StringIO()
            handler = logging.StreamHandler(stream)
            
            # 获取日志器并添加处理器
            logger = self.get_logger(logger_name)
            logger.addHandler(handler)
            
            # 执行函数
            result = None
            exception = None
            try:
                result = func(*args, **kwargs)
            except Exception as e:
                exception = e
                self.log_exception(logger_name, e)
            
            # 刷新处理器并获取日志内容
            handler.flush()
            logs = stream.getvalue()
            
            # 移除处理器
            logger.removeHandler(handler)
            stream.close()
            
            # 返回结果
            return {
                "result": result,
                "logs": logs,
                "exception": exception,
                "success": exception is None
            }
            
        except Exception as e:
            print(f"捕获日志失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {
                "result": None,
                "logs": "",
                "exception": e,
                "success": False
            }
    
    def add_file_handler(self, logger_name: str, file_path: str, level: str = "INFO",
                        max_bytes: int = 10*1024*1024, backup_count: int = 5):
        """为指定日志器添加文件处理器"""
        try:
            # 获取日志器
            logger = self.get_logger(logger_name)
            
            # 确保日志目录存在
            log_dir = os.path.dirname(file_path)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
            
            # 创建滚动文件处理器
            handler = logging.handlers.RotatingFileHandler(
                file_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8"
            )
            
            # 设置日志级别
            log_level = getattr(logging, level.upper(), logging.INFO)
            handler.setLevel(log_level)
            
            # 设置格式化器
            log_format = self.config.get("log_format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            date_format = self.config.get("date_format", "%Y-%m-%d %H:%M:%S")
            formatter = logging.Formatter(log_format, date_format)
            handler.setFormatter(formatter)
            
            # 添加处理器
            logger.addHandler(handler)
            
            self.get_logger("LoggerManager").info(f"已为日志器 '{logger_name}' 添加文件处理器: {file_path}")
            
        except Exception as e:
            print(f"添加文件处理器失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def add_console_handler(self, logger_name: str, level: str = "INFO"):
        """为指定日志器添加控制台处理器"""
        try:
            # 获取日志器
            logger = self.get_logger(logger_name)
            
            # 创建控制台处理器
            handler = logging.StreamHandler(sys.stdout)
            
            # 设置日志级别
            log_level = getattr(logging, level.upper(), logging.INFO)
            handler.setLevel(log_level)
            
            # 设置格式化器
            log_format = self.config.get("log_format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            date_format = self.config.get("date_format", "%Y-%m-%d %H:%M:%S")
            formatter = logging.Formatter(log_format, date_format)
            handler.setFormatter(formatter)
            
            # 添加处理器
            logger.addHandler(handler)
            
            self.get_logger("LoggerManager").info(f"已为日志器 '{logger_name}' 添加控制台处理器")
            
        except Exception as e:
            print(f"添加控制台处理器失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def remove_all_handlers(self, logger_name: str):
        """移除指定日志器的所有处理器"""
        try:
            if logger_name in self.loggers:
                logger = self.loggers[logger_name]
                for handler in logger.handlers[:]:
                    logger.removeHandler(handler)
                
                self.get_logger("LoggerManager").info(f"已移除日志器 '{logger_name}' 的所有处理器")
            
        except Exception as e:
            print(f"移除处理器失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def get_logger_config(self, logger_name: str) -> Dict[str, Any]:
        """获取指定日志器的配置信息"""
        try:
            if logger_name not in self.loggers:
                return {}
            
            logger = self.loggers[logger_name]
            
            # 获取日志器配置
            config = {
                "name": logger.name,
                "level": logging.getLevelName(logger.level),
                "handlers": []
            }
            
            # 获取处理器信息
            for handler in logger.handlers:
                handler_info = {
                    "type": handler.__class__.__name__
                }
                
                # 获取文件处理器的额外信息
                if isinstance(handler, logging.FileHandler):
                    handler_info["file_path"] = handler.baseFilename
                    if hasattr(handler, "maxBytes"):
                        handler_info["max_bytes"] = handler.maxBytes
                    if hasattr(handler, "backupCount"):
                        handler_info["backup_count"] = handler.backupCount
                
                # 获取格式化器信息
                if hasattr(handler, "formatter") and handler.formatter:
                    handler_info["format"] = handler.formatter._fmt
                    handler_info["date_format"] = handler.formatter.datefmt
                
                config["handlers"].append(handler_info)
            
            return config
            
        except Exception as e:
            print(f"获取日志器配置失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {}
    
    def get_all_loggers(self) -> Dict[str, Dict[str, Any]]:
        """获取所有已创建的日志器信息"""
        try:
            all_loggers = {}
            
            for logger_name in self.loggers:
                all_loggers[logger_name] = self.get_logger_config(logger_name)
            
            return all_loggers
            
        except Exception as e:
            print(f"获取所有日志器信息失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            return {}
    
    def shutdown(self):
        """关闭日志系统"""
        try:
            # 记录关闭信息
            self.get_logger("LoggerManager").info("日志系统正在关闭")
            
            # 关闭所有日志处理器
            logging.shutdown()
            
            # 清空日志器字典
            self.loggers.clear()
            
            # 重置初始化状态
            self._initialized = False
            
        except Exception as e:
            print(f"关闭日志系统失败: {str(e)}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    def __del__(self):
        """析构函数，确保日志系统正确关闭"""
        try:
            if hasattr(self, '_initialized') and self._initialized:
                self.shutdown()
        except:
            pass

# 创建全局日志管理器实例
global_logger_manager = None

def get_logger_manager(config: Dict[str, Any] = None) -> LoggerManager:
    """获取全局日志管理器实例"""
    global global_logger_manager
    
    if global_logger_manager is None:
        global_logger_manager = LoggerManager(config)
    
    return global_logger_manager

def get_logger(name: str = "root", config: Dict[str, Any] = None) -> logging.Logger:
    """获取指定名称的日志器（快捷函数）"""
    logger_manager = get_logger_manager(config)
    return logger_manager.get_logger(name)

def log_debug(name: str, message: str, *args, **kwargs):
    """记录调试日志（快捷函数）"""
    get_logger(name).debug(message, *args, **kwargs)

def log_info(name: str, message: str, *args, **kwargs):
    """记录信息日志（快捷函数）"""
    get_logger(name).info(message, *args, **kwargs)

def log_warning(name: str, message: str, *args, **kwargs):
    """记录警告日志（快捷函数）"""
    get_logger(name).warning(message, *args, **kwargs)

def log_error(name: str, message: str, *args, **kwargs):
    """记录错误日志（快捷函数）"""
    get_logger(name).error(message, *args, **kwargs)

def log_critical(name: str, message: str, *args, **kwargs):
    """记录严重错误日志（快捷函数）"""
    get_logger(name).critical(message, *args, **kwargs)

def log_exception(name: str, exception: Exception, extra_info: Dict[str, Any] = None):
    """记录异常日志（快捷函数）"""
    logger_manager = get_logger_manager()
    logger_manager.log_exception(name, exception, extra_info)

def log_dict(name: str, data: Dict[str, Any], level: str = "INFO", message: str = ""):
    """记录字典日志（快捷函数）"""
    logger_manager = get_logger_manager()
    logger_manager.log_dict(name, data, level, message)

# 示例用法
if __name__ == "__main__":
    # 创建日志管理器配置
    log_config = {
        "log_level": "DEBUG",
        "log_file": "../../logs/news_ai_analyzer.log",
        "console_logging": True,
        "file_logging": True
    }
    
    # 初始化日志管理器
    logger_manager = LoggerManager(log_config)
    
    # 获取日志器
    logger = logger_manager.get_logger("ExampleLogger")
    
    # 记录不同级别的日志
    logger.debug("这是一条调试日志")
    logger.info("这是一条信息日志")
    logger.warning("这是一条警告日志")
    logger.error("这是一条错误日志")
    
    # 记录字典数据
    data = {"key1": "value1", "key2": [1, 2, 3], "key3": {"nested": "value"}}
    logger_manager.log_dict("ExampleLogger", data, "INFO", "记录字典数据示例")
    
    # 记录异常
    try:
        result = 1 / 0
    except Exception as e:
        logger_manager.log_exception("ExampleLogger", e, {"operation": "division"})
    
    # 性能日志记录
    perf_context = logger_manager.start_performance_logging("ExampleLogger", "测试性能")
    # 模拟一些操作
    import time
    time.sleep(0.5)
    logger_manager.end_performance_logging(perf_context, {"items_processed": 100})
    
    # 捕获函数执行日志
    def test_function(a, b):
        logger.info(f"执行测试函数，参数: {a}, {b}")
        return a + b
    
    capture_result = logger_manager.capture_logs("ExampleLogger", test_function, 5, 3)
    print(f"\n捕获结果:")
    print(f"函数返回值: {capture_result['result']}")
    print(f"捕获的日志:\n{capture_result['logs']}")
    
    # 获取所有日志器信息
    all_loggers = logger_manager.get_all_loggers()
    print(f"\n所有日志器信息:")
    print(json.dumps(all_loggers, ensure_ascii=False, indent=2))
    
    # 关闭日志系统
    logger_manager.shutdown()