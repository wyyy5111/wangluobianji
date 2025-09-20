#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""运行所有测试"""

import os
import sys
import unittest
import argparse
import logging
from datetime import datetime

from src.utils.logger import LoggerManager

# 使用项目统一的日志管理器
logger = LoggerManager().get_logger("NewsAI_Analyzer_Tests")

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def run_all_tests():
    """运行所有测试"""
    # 记录开始时间
    start_time = datetime.now()
    logger.info(f"开始运行所有测试 - {start_time}")
    
    # 查找所有测试文件
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tests')
    test_files = [f for f in os.listdir(test_dir) if f.startswith('test_') and f.endswith('.py')]
    
    # 创建测试加载器
    test_loader = unittest.TestLoader()
    test_suite = unittest.TestSuite()
    
    # 添加所有测试到测试套件
    for test_file in test_files:
        try:
            # 导入测试模块
            module_name = f"tests.{test_file[:-3]}"  # 去掉.py扩展名
            __import__(module_name)
            module = sys.modules[module_name]
            
            # 添加模块中的所有测试
            tests = test_loader.loadTestsFromModule(module)
            test_suite.addTests(tests)
            logger.info(f"已加载测试: {test_file}")
        except Exception as e:
            logger.error(f"加载测试{test_file}时出错: {str(e)}")
    
    # 运行测试
    logger.info(f"开始执行测试套件，共{test_suite.countTestCases()}个测试用例")
    
    # 创建测试运行器
    test_runner = unittest.TextTestRunner(verbosity=2)
    
    # 运行测试套件
    result = test_runner.run(test_suite)
    
    # 记录结束时间和执行时间
    end_time = datetime.now()
    execution_time = end_time - start_time
    logger.info(f"测试执行完毕 - {end_time}")
    logger.info(f"总执行时间: {execution_time}")
    
    # 输出测试结果统计
    logger.info(f"运行的测试数: {result.testsRun}")
    logger.info(f"失败的测试数: {len(result.failures)}")
    logger.info(f"出错的测试数: {len(result.errors)}")
    logger.info(f"跳过的测试数: {len(result.skipped) if hasattr(result, 'skipped') else 0}")
    
    # 输出失败的测试详情
    if result.failures:
        logger.error("\n失败的测试详情:")
        for test, error in result.failures:
            logger.error(f"测试: {test.id()}")
            logger.error(f"错误: {error}")
            logger.error("-")
    
    # 输出错误的测试详情
    if result.errors:
        logger.error("\n出错的测试详情:")
        for test, error in result.errors:
            logger.error(f"测试: {test.id()}")
            logger.error(f"错误: {error}")
            logger.error("-")
    
    # 根据测试结果返回状态码
    if result.wasSuccessful():
        logger.info("✅ 所有测试通过!")
        return 0
    else:
        logger.error("❌ 有测试未通过!")
        return 1

def run_specific_test(test_name):
    """运行特定的测试"""
    # 记录开始时间
    start_time = datetime.now()
    logger.info(f"开始运行测试: {test_name} - {start_time}")
    
    # 创建测试加载器
    test_loader = unittest.TestLoader()
    
    try:
        # 检查是测试模块名还是测试类名
        if '.' in test_name:
            # 格式: module.TestClass.test_method 或 module.TestClass
            parts = test_name.split('.')
            if len(parts) == 3:
                # module.TestClass.test_method
                module_name, class_name, method_name = parts
                module_name = f"tests.{module_name}" if not module_name.startswith('tests.') else module_name
                __import__(module_name)
                module = sys.modules[module_name]
                test_class = getattr(module, class_name)
                test_method = getattr(test_class, method_name)
                test_suite = unittest.TestSuite([test_class(method_name)])
            elif len(parts) == 2:
                # module.TestClass
                module_name, class_name = parts
                module_name = f"tests.{module_name}" if not module_name.startswith('tests.') else module_name
                __import__(module_name)
                module = sys.modules[module_name]
                test_class = getattr(module, class_name)
                test_suite = test_loader.loadTestsFromTestCase(test_class)
        else:
            # 假设是测试模块名
            module_name = f"tests.{test_name}" if not test_name.startswith('tests.') else test_name
            __import__(module_name)
            module = sys.modules[module_name]
            test_suite = test_loader.loadTestsFromModule(module)
        
        # 创建测试运行器
        test_runner = unittest.TextTestRunner(verbosity=2)
        
        # 运行测试套件
        result = test_runner.run(test_suite)
        
        # 记录结束时间和执行时间
        end_time = datetime.now()
        execution_time = end_time - start_time
        logger.info(f"测试执行完毕 - {end_time}")
        logger.info(f"总执行时间: {execution_time}")
        
        # 输出测试结果统计
        logger.info(f"运行的测试数: {result.testsRun}")
        logger.info(f"失败的测试数: {len(result.failures)}")
        logger.info(f"出错的测试数: {len(result.errors)}")
        
        # 根据测试结果返回状态码
        if result.wasSuccessful():
            logger.info(f"✅ 测试 {test_name} 通过!")
            return 0
        else:
            logger.error(f"❌ 测试 {test_name} 未通过!")
            return 1
    except Exception as e:
        logger.error(f"运行测试 {test_name} 时出错: {str(e)}")
        return 1

if __name__ == "__main__":
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="运行NewsAI_Analyzer项目的测试")
    
    # 添加命令行参数
    parser.add_argument("--test", type=str, help="指定要运行的测试名称，格式可以是: module, module.TestClass, 或 module.TestClass.test_method")
    parser.add_argument("--verbose", action="store_true", help="启用详细输出")
    
    # 解析命令行参数
    args = parser.parse_args()
    
    # 如果启用了详细输出，设置日志级别为DEBUG
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # 根据参数运行测试
    if args.test:
        exit_code = run_specific_test(args.test)
    else:
        exit_code = run_all_tests()
    
    # 设置退出码
    sys.exit(exit_code)