#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ProxyManager模块
负责管理和验证爬虫使用的代理IP
"""

import logging
import random
import time
import requests
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Optional

class ProxyManager:
    """代理管理器，负责提供和验证代理IP"""
    
    def __init__(self, config):
        """初始化代理管理器"""
        self.config = config
        self.logger = logging.getLogger("ProxyManager")
        self.proxies_pool = []
        self.valid_proxies = []
        self.last_validation_time = 0
        self.validation_interval = config.get("proxy_validation_interval", 3600)  # 3600秒 = 1小时
        
        # 从配置中加载代理
        self.load_proxies()
        
    def load_proxies(self):
        """从配置中加载代理列表"""
        try:
            # 如果配置中提供了代理列表，则加载
            self.proxies_pool = self.config.get("proxies", [])
            
            # 如果没有提供代理列表，初始化一个空列表
            if not self.proxies_pool:
                self.logger.info("没有配置代理，将直接连接")
        except Exception as e:
            self.logger.error(f"加载代理配置时出错: {str(e)}")
    
    def get_proxy(self) -> Optional[Dict[str, str]]:
        """获取一个有效的代理"""
        # 检查是否需要重新验证代理
        current_time = time.time()
        if current_time - self.last_validation_time > self.validation_interval:
            self.validate_proxies()
            self.last_validation_time = current_time
        
        # 如果有有效的代理，随机返回一个
        if self.valid_proxies:
            return random.choice(self.valid_proxies)
        
        # 如果没有有效的代理，返回None（直接连接）
        return None
    
    def validate_proxies(self):
        """验证代理池中的所有代理"""
        if not self.proxies_pool:
            self.valid_proxies = []
            return
        
        self.logger.info(f"开始验证{len(self.proxies_pool)}个代理")
        
        # 使用线程池并发验证代理
        new_valid_proxies = []
        
        with ThreadPoolExecutor(max_workers=min(10, len(self.proxies_pool))) as executor:
            # 提交所有验证任务
            future_to_proxy = {executor.submit(self._is_proxy_valid, proxy): proxy for proxy in self.proxies_pool}
            
            # 收集结果
            for future in future_to_proxy:
                proxy = future_to_proxy[future]
                try:
                    if future.result():
                        new_valid_proxies.append(proxy)
                except Exception as e:
                    self.logger.error(f"验证代理时出错: {str(e)}")
        
        self.valid_proxies = new_valid_proxies
        self.logger.info(f"代理验证完成，有效代理数量: {len(self.valid_proxies)}")
    
    def _is_proxy_valid(self, proxy: Dict[str, str]) -> bool:
        """检查单个代理是否有效"""
        try:
            # 使用代理访问一个可靠的网站
            test_url = self.config.get("proxy_test_url", "http://www.baidu.com")
            timeout = self.config.get("proxy_test_timeout", 5)
            
            response = requests.get(test_url, proxies=proxy, timeout=timeout)
            return response.status_code == 200
        except Exception:
            return False
    
    def add_proxy(self, proxy: Dict[str, str]):
        """添加一个新的代理到代理池"""
        if proxy not in self.proxies_pool:
            self.proxies_pool.append(proxy)
            # 立即验证这个新代理
            if self._is_proxy_valid(proxy):
                self.valid_proxies.append(proxy)
                self.logger.info(f"添加了一个有效的代理: {proxy}")
            else:
                self.logger.warning(f"添加的代理无效: {proxy}")
    
    def remove_proxy(self, proxy: Dict[str, str]):
        """从代理池中移除一个代理"""
        if proxy in self.proxies_pool:
            self.proxies_pool.remove(proxy)
        if proxy in self.valid_proxies:
            self.valid_proxies.remove(proxy)
    
    def get_proxy_stats(self) -> Dict[str, int]:
        """获取代理统计信息"""
        return {
            "total_proxies": len(self.proxies_pool),
            "valid_proxies": len(self.valid_proxies)
        }
    
    def get_random_user_agent(self) -> str:
        """获取一个随机的User-Agent"""
        # 常用的User-Agent列表
        user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Firefox/89.0 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edge/91.0.864.59 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Firefox/89.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.1 Safari/605.1.15"
        ]
        
        return random.choice(user_agents)
    
    def get_headers(self) -> Dict[str, str]:
        """获取标准的请求头"""
        return {
            "User-Agent": self.get_random_user_agent(),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.8,en-US;q=0.5,en;q=0.3",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1"
        }