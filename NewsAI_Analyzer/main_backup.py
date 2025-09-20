#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
新闻AI分析系统主入口
"""

import argparse
from src.utils.config_loader import load_config

class NewsAISystem:
    def __init__(self, config):
        self.config = config

    def run(self):
        print("系统启动成功！当前配置：")
        print(self.config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='新闻AI分析系统')
    parser.add_argument('--check-config', action='store_true', help='验证配置文件有效性')
    args = parser.parse_args()

    try:
        config = load_config()
        if args.check_config:
            print("配置文件验证通过！")
            exit(0)
        
        system = NewsAISystem(config)
        system.run()
    except Exception as e:
        print(f"系统启动失败: {str(e)}")
        exit(1)