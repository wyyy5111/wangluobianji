#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
测试配置管理器模块
"""

import os
import sys
import unittest
import tempfile
import shutil
import json
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入被测模块
from src.utils.config_manager import ConfigManager
from src.utils.exceptions import ConfigFileNotFoundException, ConfigParseException, ConfigValidationException

class TestConfigManager(unittest.TestCase):
    """测试配置管理器类"""
    
    def setUp(self):
        """测试前的设置"""
        # 创建临时目录
        self.test_dir = tempfile.mkdtemp()
        
        # 创建测试配置文件
        self.test_config_file = os.path.join(self.test_dir, "test_config.json")
        
        # 准备测试配置数据
        self.test_config = {
            "system": {
                "version": "1.0.0",
                "debug": false,
                "log_level": "INFO"
            },
            "data": {
                "raw_news_dir": "data/raw/news",
                "processed_news_dir": "data/processed/news"
            },
            "crawler": {
                "enabled_sources": ["xinhua", "people"],
                "request_timeout": 10
            }
        }
        
        # 写入测试配置文件
        with open(self.test_config_file, 'w', encoding='utf-8') as f:
            json.dump(self.test_config, f, ensure_ascii=False, indent=2)
        
        # 准备默认配置
        self.default_config = {
            "system": {
                "version": "0.0.1",
                "debug": true,
                "log_level": "DEBUG",
                "max_workers": 4
            },
            "data": {
                "raw_news_dir": "data/raw",
                "processed_news_dir": "data/processed",
                "database_path": "data/database.db"
            }
        }
    
    def tearDown(self):
        """测试后的清理"""
        # 删除临时目录
        shutil.rmtree(self.test_dir)
    
    def test_init_with_file(self):
        """测试从配置文件初始化"""
        # 使用测试配置文件初始化
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 验证配置是否正确加载
        self.assertEqual(config_manager.get("system.version"), "1.0.0")
        self.assertEqual(config_manager.get("system.debug"), False)
        self.assertEqual(config_manager.get("system.log_level"), "INFO")
        self.assertEqual(config_manager.get("data.raw_news_dir"), "data/raw/news")
        self.assertEqual(config_manager.get("crawler.enabled_sources"), ["xinhua", "people"])
    
    def test_init_with_default_config(self):
        """测试使用默认配置初始化"""
        # 使用默认配置初始化
        config_manager = ConfigManager(default_config=self.default_config)
        
        # 验证默认配置是否正确加载
        self.assertEqual(config_manager.get("system.version"), "0.0.1")
        self.assertEqual(config_manager.get("system.debug"), True)
        self.assertEqual(config_manager.get("system.log_level"), "DEBUG")
        self.assertEqual(config_manager.get("data.raw_news_dir"), "data/raw")
        self.assertEqual(config_manager.get("data.database_path"), "data/database.db")
    
    def test_init_with_file_and_defaults(self):
        """测试同时使用配置文件和默认配置初始化"""
        # 同时使用配置文件和默认配置
        config_manager = ConfigManager(config_file=self.test_config_file, default_config=self.default_config)
        
        # 验证配置合并是否正确（配置文件的配置应覆盖默认配置）
        self.assertEqual(config_manager.get("system.version"), "1.0.0")  # 来自配置文件
        self.assertEqual(config_manager.get("system.debug"), False)       # 来自配置文件
        self.assertEqual(config_manager.get("system.max_workers"), 4)    # 来自默认配置
        self.assertEqual(config_manager.get("data.raw_news_dir"), "data/raw/news")  # 来自配置文件
        self.assertEqual(config_manager.get("data.database_path"), "data/database.db")  # 来自默认配置
    
    def test_get_nested_config(self):
        """测试获取嵌套配置项"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 测试获取嵌套配置
        system_config = config_manager.get("system")
        self.assertIsInstance(system_config, dict)
        self.assertEqual(system_config["version"], "1.0.0")
        
        # 测试使用点号表示法获取深层嵌套配置
        timeout = config_manager.get("crawler.request_timeout")
        self.assertEqual(timeout, 10)
        
        # 测试获取不存在的配置项，返回默认值
        not_exist = config_manager.get("not.exist.config", default="default_value")
        self.assertEqual(not_exist, "default_value")
        
        # 测试获取不存在的配置项，不指定默认值，返回None
        none_value = config_manager.get("not.exist.config")
        self.assertIsNone(none_value)
    
    def test_set_config(self):
        """测试设置配置项"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 测试设置简单配置项
        config_manager.set("system.debug", True)
        self.assertEqual(config_manager.get("system.debug"), True)
        
        # 测试设置嵌套配置项
        config_manager.set("data.temp_dir", "data/temp")
        self.assertEqual(config_manager.get("data.temp_dir"), "data/temp")
        
        # 测试设置深层嵌套配置项
        config_manager.set("crawler.headers.User-Agent", "Test-Agent")
        self.assertEqual(config_manager.get("crawler.headers.User-Agent"), "Test-Agent")
        
        # 测试设置整个配置分支
        new_crawler_config = {
            "enabled_sources": ["xinhua", "people", "netease"],
            "request_timeout": 15
        }
        config_manager.set("crawler", new_crawler_config)
        self.assertEqual(config_manager.get("crawler.enabled_sources"), ["xinhua", "people", "netease"])
        self.assertEqual(config_manager.get("crawler.request_timeout"), 15)
    
    def test_load_config(self):
        """测试加载配置文件"""
        config_manager = ConfigManager()
        
        # 测试加载配置文件
        config_manager.load_config(self.test_config_file)
        self.assertEqual(config_manager.get("system.version"), "1.0.0")
        self.assertEqual(config_manager.get("data.raw_news_dir"), "data/raw/news")
        
        # 测试加载不存在的配置文件，应该抛出异常
        with self.assertRaises(ConfigFileNotFoundException):
            config_manager.load_config("not_exist_config.json")
            
        # 测试加载无效的JSON文件
        invalid_json_file = os.path.join(self.test_dir, "invalid_json.json")
        with open(invalid_json_file, 'w', encoding='utf-8') as f:
            f.write("{invalid json}")
        
        with self.assertRaises(ConfigParseException):
            config_manager.load_config(invalid_json_file)
    
    def test_save_config(self):
        """测试保存配置文件"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 修改一些配置
        config_manager.set("system.version", "1.1.0")
        config_manager.set("system.debug", True)
        
        # 保存到新文件
        new_config_file = os.path.join(self.test_dir, "new_config.json")
        config_manager.save_config(new_config_file)
        
        # 验证保存是否成功
        with open(new_config_file, 'r', encoding='utf-8') as f:
            saved_config = json.load(f)
        
        self.assertEqual(saved_config["system"]["version"], "1.1.0")
        self.assertEqual(saved_config["system"]["debug"], True)
        self.assertEqual(saved_config["data"]["raw_news_dir"], "data/raw/news")
    
    def test_validate_config(self):
        """测试验证配置"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 定义验证规则
        validation_rules = {
            "system": {
                "version": {"type": "string", "required": True},
                "debug": {"type": "boolean", "required": True},
                "log_level": {"type": "string", "required": True, "allowed_values": ["DEBUG", "INFO", "WARNING", "ERROR"]}
            },
            "data": {
                "raw_news_dir": {"type": "string", "required": True},
                "processed_news_dir": {"type": "string", "required": True}
            },
            "crawler": {
                "enabled_sources": {"type": "list", "required": True},
                "request_timeout": {"type": "number", "required": True, "min": 1}
            }
        }
        
        # 测试验证通过的情况
        is_valid, errors = config_manager.validate_config(validation_rules)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
        
        # 修改配置使其验证失败
        config_manager.set("system.log_level", "INVALID_LEVEL")
        config_manager.set("crawler.request_timeout", 0)
        
        # 测试验证失败的情况
        is_valid, errors = config_manager.validate_config(validation_rules)
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
        self.assertIn("system.log_level", errors)
        self.assertIn("crawler.request_timeout", errors)
    
    def test_merge_configs(self):
        """测试合并配置"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 准备要合并的配置
        new_config = {
            "system": {
                "debug": True,
                "new_param": "new_value"
            },
            "data": {
                "new_data_param": "data_value"
            },
            "new_section": {
                "param1": "value1",
                "param2": "value2"
            }
        }
        
        # 合并配置
        config_manager.merge_configs(new_config)
        
        # 验证合并结果
        self.assertEqual(config_manager.get("system.version"), "1.0.0")  # 保持不变
        self.assertEqual(config_manager.get("system.debug"), True)       # 被更新
        self.assertEqual(config_manager.get("system.new_param"), "new_value")  # 新增
        self.assertEqual(config_manager.get("data.new_data_param"), "data_value")  # 新增
        self.assertEqual(config_manager.get("new_section.param1"), "value1")  # 新增section
    
    def test_get_all_configs(self):
        """测试获取所有配置"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 获取所有配置
        all_configs = config_manager.get_all_configs()
        
        # 验证配置完整性
        self.assertIsInstance(all_configs, dict)
        self.assertIn("system", all_configs)
        self.assertIn("data", all_configs)
        self.assertIn("crawler", all_configs)
        
        # 验证配置内容
        self.assertEqual(all_configs["system"]["version"], "1.0.0")
        self.assertEqual(all_configs["data"]["raw_news_dir"], "data/raw/news")
        self.assertEqual(all_configs["crawler"]["enabled_sources"], ["xinhua", "people"])
    
    def test_export_config(self):
        """测试导出配置"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 导出配置到JSON字符串
        json_str = config_manager.export_config(format="json")
        
        # 验证导出结果
        exported_config = json.loads(json_str)
        self.assertEqual(exported_config["system"]["version"], "1.0.0")
        self.assertEqual(exported_config["data"]["raw_news_dir"], "data/raw/news")
        
        # 导出配置到YAML字符串（如果支持）
        try:
            yaml_str = config_manager.export_config(format="yaml")
            self.assertIsInstance(yaml_str, str)
            self.assertGreater(len(yaml_str), 0)
        except Exception as e:
            # 如果没有安装pyyaml库，跳过这个测试
            if "pyyaml" in str(e).lower():
                self.skipTest("pyyaml库未安装，跳过YAML导出测试")
            else:
                raise
    
    def test_import_config(self):
        """测试导入配置"""
        config_manager = ConfigManager()
        
        # 从JSON字符串导入配置
        json_str = json.dumps(self.test_config)
        config_manager.import_config(json_str, format="json")
        
        # 验证导入结果
        self.assertEqual(config_manager.get("system.version"), "1.0.0")
        self.assertEqual(config_manager.get("data.raw_news_dir"), "data/raw/news")
        
        # 从YAML字符串导入配置（如果支持）
        try:
            import yaml
            yaml_str = yaml.dump(self.test_config)
            config_manager = ConfigManager()  # 重新初始化
            config_manager.import_config(yaml_str, format="yaml")
            
            # 验证导入结果
            self.assertEqual(config_manager.get("system.version"), "1.0.0")
            self.assertEqual(config_manager.get("data.raw_news_dir"), "data/raw/news")
        except ImportError:
            # 如果没有安装pyyaml库，跳过这个测试
            self.skipTest("pyyaml库未安装，跳过YAML导入测试")
    
    def test_get_section(self):
        """测试获取配置节"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 获取system配置节
        system_section = config_manager.get_section("system")
        self.assertIsInstance(system_section, dict)
        self.assertEqual(system_section["version"], "1.0.0")
        self.assertEqual(system_section["debug"], False)
        
        # 获取不存在的配置节，返回空字典
        not_exist_section = config_manager.get_section("not_exist_section")
        self.assertIsInstance(not_exist_section, dict)
        self.assertEqual(len(not_exist_section), 0)
    
    def test_set_section(self):
        """测试设置配置节"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 设置新的配置节
        new_section = {
            "param1": "value1",
            "param2": "value2"
        }
        config_manager.set_section("new_section", new_section)
        
        # 验证设置结果
        self.assertEqual(config_manager.get("new_section.param1"), "value1")
        self.assertEqual(config_manager.get("new_section.param2"), "value2")
        
        # 覆盖已有的配置节
        updated_system = {
            "version": "2.0.0",
            "debug": True
        }
        config_manager.set_section("system", updated_system)
        
        # 验证覆盖结果
        self.assertEqual(config_manager.get("system.version"), "2.0.0")
        self.assertEqual(config_manager.get("system.debug"), True)
        # 注意：这里原来的system.log_level应该被删除了，因为整个section被替换了
        self.assertIsNone(config_manager.get("system.log_level"))
    
    def test_has_config(self):
        """测试检查配置项是否存在"""
        config_manager = ConfigManager(config_file=self.test_config_file)
        
        # 测试存在的配置项
        self.assertTrue(config_manager.has_config("system"))
        self.assertTrue(config_manager.has_config("system.version"))
        self.assertTrue(config_manager.has_config("crawler.enabled_sources"))
        
        # 测试不存在的配置项
        self.assertFalse(config_manager.has_config("not_exist"))
        self.assertFalse(config_manager.has_config("system.not_exist_param"))
        self.assertFalse(config_manager.has_config("not_exist_section.param"))

# 运行测试
if __name__ == "__main__":
    unittest.main()