#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
异常处理模块
定义系统中使用的自定义异常类
"""

import traceback
from typing import Optional, Dict, Any, Union, List
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

class BaseException(Exception):
    """基础异常类，所有自定义异常的父类"""
    
    def __init__(self, message: str = "", error_code: int = 500, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        """
        初始化基础异常
        
        Args:
            message: 异常消息
            error_code: 错误码
            details: 详细信息
            original_exception: 原始异常
        """
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.original_exception = original_exception
        self.timestamp = None  # 将在日志中设置
        self.stack_trace = traceback.format_exc()
    
    def to_dict(self) -> Dict[str, Any]:
        """将异常转换为字典格式"""
        result = {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "error_code": self.error_code,
        }
        
        if self.details:
            result["details"] = self.details
        
        if self.timestamp:
            result["timestamp"] = self.timestamp
        
        if self.original_exception:
            result["original_error_type"] = self.original_exception.__class__.__name__
            result["original_message"] = str(self.original_exception)
        
        return result
    
    def __str__(self) -> str:
        """返回异常的字符串表示"""
        base_str = f"{self.__class__.__name__}({self.error_code}): {self.message}"
        
        if self.details:
            base_str += f" Details: {self.details}"
        
        if self.original_exception:
            base_str += f" Original: {self.original_exception}"
        
        return base_str

# 数据收集相关异常
class DataCollectionException(BaseException):
    """数据收集异常基类"""
    
    def __init__(self, message: str = "数据收集失败", error_code: int = 501, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(message, error_code, details, original_exception)

class CrawlerException(DataCollectionException):
    """爬虫异常"""
    
    def __init__(self, message: str = "爬虫执行失败", error_code: int = 502, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 source: Optional[str] = None, 
                 url: Optional[str] = None):
        additional_details = {}
        if source:
            additional_details["source"] = source
        if url:
            additional_details["url"] = url
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class APIException(CrawlerException):
    """API调用异常"""
    
    def __init__(self, message: str = "API调用失败", error_code: int = 503, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 api_name: Optional[str] = None, 
                 endpoint: Optional[str] = None, 
                 response_status: Optional[int] = None):
        additional_details = {}
        if api_name:
            additional_details["api_name"] = api_name
        if endpoint:
            additional_details["endpoint"] = endpoint
        if response_status:
            additional_details["response_status"] = response_status
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class RateLimitExceededException(APIException):
    """API速率限制异常"""
    
    def __init__(self, message: str = "API调用频率过高", error_code: int = 429, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 retry_after: Optional[int] = None):
        additional_details = {}
        if retry_after is not None:
            additional_details["retry_after"] = retry_after
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class AuthenticationException(APIException):
    """认证异常"""
    
    def __init__(self, message: str = "认证失败", error_code: int = 401, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(message, error_code, details, original_exception)

# 数据预处理相关异常
class DataProcessingException(BaseException):
    """数据预处理异常基类"""
    
    def __init__(self, message: str = "数据预处理失败", error_code: int = 510, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(message, error_code, details, original_exception)

class DataCleaningException(DataProcessingException):
    """数据清洗异常"""
    
    def __init__(self, message: str = "数据清洗失败", error_code: int = 511, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 data_id: Optional[str] = None):
        additional_details = {}
        if data_id:
            additional_details["data_id"] = data_id
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class DataValidationException(DataProcessingException):
    """数据验证异常"""
    
    def __init__(self, message: str = "数据验证失败", error_code: int = 400, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 validation_errors: Optional[Dict[str, str]] = None):
        additional_details = {}
        if validation_errors:
            additional_details["validation_errors"] = validation_errors
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class FeatureExtractionException(DataProcessingException):
    """特征提取异常"""
    
    def __init__(self, message: str = "特征提取失败", error_code: int = 512, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 feature_type: Optional[str] = None):
        additional_details = {}
        if feature_type:
            additional_details["feature_type"] = feature_type
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

# 模型相关异常
class ModelException(BaseException):
    """模型异常基类"""
    
    def __init__(self, message: str = "模型处理失败", error_code: int = 520, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(message, error_code, details, original_exception)

class ModelLoadException(ModelException):
    """模型加载异常"""
    
    def __init__(self, message: str = "模型加载失败", error_code: int = 521, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 model_path: Optional[str] = None):
        additional_details = {}
        if model_path:
            additional_details["model_path"] = model_path
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ModelPredictionException(ModelException):
    """模型预测异常"""
    
    def __init__(self, message: str = "模型预测失败", error_code: int = 522, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 model_name: Optional[str] = None):
        additional_details = {}
        if model_name:
            additional_details["model_name"] = model_name
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ModelTrainingException(ModelException):
    """模型训练异常"""
    
    def __init__(self, message: str = "模型训练失败", error_code: int = 523, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 model_name: Optional[str] = None, 
                 epoch: Optional[int] = None):
        additional_details = {}
        if model_name:
            additional_details["model_name"] = model_name
        if epoch is not None:
            additional_details["epoch"] = epoch
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ModelEvaluationException(ModelException):
    """模型评估异常"""
    
    def __init__(self, message: str = "模型评估失败", error_code: int = 524, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 model_name: Optional[str] = None):
        additional_details = {}
        if model_name:
            additional_details["model_name"] = model_name
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

# 存储相关异常
class StorageException(BaseException):
    """存储异常基类"""
    
    def __init__(self, message: str = "数据存储操作失败", error_code: int = 530, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(message, error_code, details, original_exception)

class DatabaseException(StorageException):
    """数据库异常"""
    
    def __init__(self, message: str = "数据库操作失败", error_code: int = 531, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 operation: Optional[str] = None, 
                 query: Optional[str] = None):
        additional_details = {}
        if operation:
            additional_details["operation"] = operation
        if query:
            # 为了安全，不存储完整查询，只存储部分信息或类型
            additional_details["query_type"] = query[:50] + "..." if len(query) > 50 else query
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class FileStorageException(StorageException):
    """文件存储异常"""
    
    def __init__(self, message: str = "文件操作失败", error_code: int = 532, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 file_path: Optional[str] = None, 
                 operation: Optional[str] = None):
        additional_details = {}
        if file_path:
            additional_details["file_path"] = file_path
        if operation:
            additional_details["operation"] = operation
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class CacheException(StorageException):
    """缓存异常"""
    
    def __init__(self, message: str = "缓存操作失败", error_code: int = 533, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 cache_key: Optional[str] = None, 
                 operation: Optional[str] = None):
        additional_details = {}
        if cache_key:
            additional_details["cache_key"] = cache_key
        if operation:
            additional_details["operation"] = operation
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

# 推荐系统相关异常
class RecommendationException(BaseException):
    """推荐系统异常基类"""
    
    def __init__(self, message: str = "推荐系统操作失败", error_code: int = 540, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(message, error_code, details, original_exception)

class UserProfileException(RecommendationException):
    """用户画像异常"""
    
    def __init__(self, message: str = "用户画像处理失败", error_code: int = 541, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 user_id: Optional[str] = None):
        additional_details = {}
        if user_id:
            additional_details["user_id"] = user_id
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class SimilarityCalculationException(RecommendationException):
    """相似度计算异常"""
    
    def __init__(self, message: str = "相似度计算失败", error_code: int = 542, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 item_id: Optional[str] = None):
        additional_details = {}
        if item_id:
            additional_details["item_id"] = item_id
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

# API服务相关异常
class APIException(BaseException):
    """API服务异常基类"""
    
    def __init__(self, message: str = "API服务错误", error_code: int = 550, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 endpoint: Optional[str] = None, 
                 method: Optional[str] = None):
        additional_details = {}
        if endpoint:
            additional_details["endpoint"] = endpoint
        if method:
            additional_details["method"] = method
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class RequestValidationException(APIException):
    """请求验证异常"""
    
    def __init__(self, message: str = "请求参数验证失败", error_code: int = 400, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 invalid_params: Optional[Dict[str, str]] = None):
        additional_details = {}
        if invalid_params:
            additional_details["invalid_params"] = invalid_params
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ResourceNotFoundException(APIException):
    """资源未找到异常"""
    
    def __init__(self, message: str = "请求的资源不存在", error_code: int = 404, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 resource_type: Optional[str] = None, 
                 resource_id: Optional[str] = None):
        additional_details = {}
        if resource_type:
            additional_details["resource_type"] = resource_type
        if resource_id:
            additional_details["resource_id"] = resource_id
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ForbiddenException(APIException):
    """权限不足异常"""
    
    def __init__(self, message: str = "权限不足，无法访问该资源", error_code: int = 403, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 required_permission: Optional[str] = None):
        additional_details = {}
        if required_permission:
            additional_details["required_permission"] = required_permission
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ServiceUnavailableException(APIException):
    """服务不可用异常"""
    
    def __init__(self, message: str = "服务暂时不可用", error_code: int = 503, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 retry_after: Optional[int] = None):
        additional_details = {}
        if retry_after is not None:
            additional_details["retry_after"] = retry_after
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

# 配置管理相关异常
class ConfigException(BaseException):
    """配置异常基类"""
    
    def __init__(self, message: str = "配置错误", error_code: int = 560, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(message, error_code, details, original_exception)

class ConfigFileNotFoundException(ConfigException):
    """配置文件未找到异常"""
    
    def __init__(self, message: str = "配置文件未找到", error_code: int = 561, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 config_file_path: Optional[str] = None):
        additional_details = {}
        if config_file_path:
            additional_details["config_file_path"] = config_file_path
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ConfigParseException(ConfigException):
    """配置解析异常"""
    
    def __init__(self, message: str = "配置文件解析失败", error_code: int = 562, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 config_file_path: Optional[str] = None, 
                 error_line: Optional[int] = None):
        additional_details = {}
        if config_file_path:
            additional_details["config_file_path"] = config_file_path
        if error_line is not None:
            additional_details["error_line"] = error_line
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

class ConfigValidationException(ConfigException):
    """配置验证异常"""
    
    def __init__(self, message: str = "配置验证失败", error_code: int = 563, 
                 details: Optional[Dict[str, Any]] = None, 
                 original_exception: Optional[Exception] = None, 
                 invalid_keys: Optional[List[str]] = None):
        additional_details = {}
        if invalid_keys:
            additional_details["invalid_keys"] = invalid_keys
        
        if details:
            additional_details.update(details)
        
        super().__init__(message, error_code, additional_details, original_exception)

# 工具函数
class ExceptionHandler:
    """异常处理器类"""
    
    @staticmethod
    def handle_exception(exception: Exception, 
                        default_message: str = "操作失败", 
                        default_error_code: int = 500) -> Dict[str, Any]:
        """
        统一处理异常，返回标准格式的错误信息
        
        Args:
            exception: 异常对象
            default_message: 默认错误消息
            default_error_code: 默认错误码
        
        Returns:
            标准格式的错误信息字典
        """
        # 如果是自定义异常，直接转换为字典
        if isinstance(exception, BaseException):
            return exception.to_dict()
        
        # 处理内置异常
        error_info = {
            "error_type": exception.__class__.__name__,
            "message": str(exception) or default_message,
            "error_code": default_error_code,
            "stack_trace": traceback.format_exc()
        }
        
        # 根据异常类型设置特定错误码
        if isinstance(exception, ValueError):
            error_info["error_code"] = 400
        elif isinstance(exception, TypeError):
            error_info["error_code"] = 400
        elif isinstance(exception, KeyError):
            error_info["error_code"] = 400
        elif isinstance(exception, FileNotFoundError):
            error_info["error_code"] = 404
        elif isinstance(exception, PermissionError):
            error_info["error_code"] = 403
        elif isinstance(exception, MemoryError):
            error_info["error_code"] = 507  # Insufficient Storage
        
        return error_info
    
    @staticmethod
    def is_http_error(error_code: int) -> bool:
        """判断错误码是否为HTTP错误码"""
        return 400 <= error_code < 600
    
    @staticmethod
    def get_http_status(error_code: int) -> int:
        """获取对应的HTTP状态码"""
        if 400 <= error_code < 600:
            return error_code
        elif error_code >= 500:
            return 500  # Internal Server Error
        else:
            return 400  # Bad Request
    
    @staticmethod
    def wrap_exception(func):
        """装饰器：包装函数，捕获并处理异常"""
        import functools
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # 处理异常
                error_info = ExceptionHandler.handle_exception(e)
                
                # 记录日志
                from .logger import get_logger
                logger = get_logger(func.__name__)
                logger.error(f"函数执行失败: {error_info['message']}")
                logger.debug(f"异常详情: {error_info}")
                
                # 返回错误信息
                return {
                    "success": False,
                    "error": error_info
                }
        
        return wrapper

# 示例用法
if __name__ == "__main__":
    # 测试自定义异常
    try:
        raise CrawlerException("爬取新华网失败", source="新华网", url="http://www.xinhuanet.com/")
    except BaseException as e:
        print(f"捕获到自定义异常: {e}")
        print(f"异常详情字典: {e.to_dict()}")
    
    # 测试异常处理器
    try:
        1 / 0
    except Exception as e:
        error_info = ExceptionHandler.handle_exception(e)
        print(f"\n内置异常处理结果: {error_info}")
    
    # 测试装饰器
    @ExceptionHandler.wrap_exception
    def test_function(a, b):
        return a / b
    
    result1 = test_function(10, 2)
    print(f"\n正常执行结果: {result1}")
    
    result2 = test_function(10, 0)
    print(f"异常执行结果: {result2}")