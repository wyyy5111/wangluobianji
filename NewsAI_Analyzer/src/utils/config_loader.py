#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ConfigLoader模块
负责加载和解析配置文件
"""

import json
import os
import logging
from typing import Dict, Any, Optional
import yaml
import configparser

class ConfigLoader:
    """JSON配置文件加载器"""

    @property
    def logger(self) -> logging.Logger:
        return logging.getLogger(__name__)

    @classmethod
    def load_config(cls, file_path: str | None = None) -> dict:
        """加载并返回JSON配置文件"""
        default_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'config.json'))
        config_path = file_path or os.environ.get('NEWSAI_CONFIG_PATH') or default_path
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            return config
        except FileNotFoundError:
            logging.error('配置文件不存在: %s', config_path)
            raise
        except json.JSONDecodeError:
            logging.error('配置文件格式错误: %s', config_path)
            raise
    
    def load_json_config(self, file_path: str) -> Optional[Dict[str, Any]]:
        """加载JSON格式的配置文件"""
        try:
            if not os.path.exists(file_path):
                self.logger.error(f"配置文件不存在: {file_path}")
                return None
            
            with open(file_path, 'r', encoding='utf-8') as file:
                config = json.load(file)
                self.logger.info(f"成功加载JSON配置文件: {file_path}")
                return config
        except json.JSONDecodeError as e:
            self.logger.error(f"JSON配置文件格式错误: {str(e)}")
            return None
        except Exception as e:
            self.logger.error(f"加载JSON配置文件时出错: {str(e)}")
            return None
    
    def load_yaml_config(self, file_path: str) -> Optional[Dict[str, Any]]:
        """加载YAML格式的配置文件"""
        try:
            if not os.path.exists(file_path):
                self.logger.error(f"配置文件不存在: {file_path}")
                return None
            
            with open(file_path, 'r', encoding='utf-8') as file:
                config = yaml.safe_load(file)
                self.logger.info(f"成功加载YAML配置文件: {file_path}")
                return config
        except yaml.YAMLError as e:
            self.logger.error(f"YAML配置文件格式错误: {str(e)}")
            return None
        except Exception as e:
            self.logger.error(f"加载YAML配置文件时出错: {str(e)}")
            return None
    
    def load_ini_config(self, file_path: str) -> Optional[configparser.ConfigParser]:
        """加载INI格式的配置文件"""
        try:
            if not os.path.exists(file_path):
                self.logger.error(f"配置文件不存在: {file_path}")
                return None
            
            config = configparser.ConfigParser()
            config.read(file_path, encoding='utf-8')
            self.logger.info(f"成功加载INI配置文件: {file_path}")
            return config
        except configparser.Error as e:
            self.logger.error(f"INI配置文件格式错误: {str(e)}")
            return None
        except Exception as e:
            self.logger.error(f"加载INI配置文件时出错: {str(e)}")
            return None
    
    def load_config_by_ext(self, file_path: str) -> Optional[Any]:
        """根据文件扩展名自动选择加载方法（实例方法）"""
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        
        if ext == '.json':
            return self.load_json_config(file_path)
        elif ext in ['.yaml', '.yml']:
            return self.load_yaml_config(file_path)
        elif ext == '.ini':
            return self.load_ini_config(file_path)
        else:
            self.logger.error(f"不支持的配置文件格式: {ext}")
            return None
    
    def save_json_config(self, config: Dict[str, Any], file_path: str) -> bool:
        """保存配置为JSON格式"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, 'w', encoding='utf-8') as file:
                json.dump(config, file, ensure_ascii=False, indent=4)
                self.logger.info(f"成功保存JSON配置文件: {file_path}")
                return True
        except Exception as e:
            self.logger.error(f"保存JSON配置文件时出错: {str(e)}")
            return False
    
    def save_yaml_config(self, config: Dict[str, Any], file_path: str) -> bool:
        """保存配置为YAML格式"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, 'w', encoding='utf-8') as file:
                yaml.dump(config, file, allow_unicode=True, default_flow_style=False)
                self.logger.info(f"成功保存YAML配置文件: {file_path}")
                return True
        except Exception as e:
            self.logger.error(f"保存YAML配置文件时出错: {str(e)}")
            return False
    
    def merge_configs(self, base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
        """合并两个配置字典，override_config中的值会覆盖base_config中的同名值"""
        result = base_config.copy()
        
        for key, value in override_config.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                # 如果两个都是字典，则递归合并
                result[key] = self.merge_configs(result[key], value)
            else:
                # 否则直接覆盖
                result[key] = value
        
        return result
    
    def validate_config(self, config: Dict[str, Any], required_keys: Dict[str, type]) -> bool:
        """验证配置是否包含所有必需的键"""
        try:
            for key, key_type in required_keys.items():
                if key not in config:
                    self.logger.error(f"配置缺少必需的键: {key}")
                    return False
                if not isinstance(config[key], key_type):
                    self.logger.error(f"配置键 {key} 的类型错误，应为 {key_type.__name__}，实际为 {type(config[key]).__name__}")
                    return False
            
            self.logger.info("配置验证通过")
            return True
        except Exception as e:
            self.logger.error(f"验证配置时出错: {str(e)}")
            return False
    
    def get_config_value(self, config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
        """通过点分隔的键路径获取配置值"""
        try:
            keys = key_path.split('.')
            value = config
            
            for key in keys:
                if isinstance(value, dict) and key in value:
                    value = value[key]
                else:
                    return default
            
            return value
        except Exception as e:
            self.logger.error(f"获取配置值时出错: {str(e)}")
            return default

# 创建一个全局的配置加载器实例
config_loader = ConfigLoader()

# 提供快捷函数
def load_config(file_path: str = None) -> dict:
    """加载配置文件的快捷函数"""
    return ConfigLoader.load_config(file_path=file_path)

def load_json_config(file_path: str) -> Optional[Dict[str, Any]]:
    """加载JSON配置文件的快捷函数"""
    return config_loader.load_json_config(file_path)

def load_yaml_config(file_path: str) -> Optional[Dict[str, Any]]:
    """加载YAML配置文件的快捷函数"""
    return config_loader.load_yaml_config(file_path)

def get_config_value(config: Dict[str, Any], key_path: str, default: Any = None) -> Any:
    """获取配置值的快捷函数"""
    return config_loader.get_config_value(config, key_path, default)