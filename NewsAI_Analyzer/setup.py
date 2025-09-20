#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""NewsAI_Analyzer项目安装脚本"""

import os
import sys
from setuptools import setup, find_packages

# 确保使用UTF-8编码
if sys.version_info[0] < 3:
    reload(sys)
    sys.setdefaultencoding('utf-8')

# 获取项目根目录
HERE = os.path.abspath(os.path.dirname(__file__))

# 读取README.md作为项目描述
with open(os.path.join(HERE, 'README.md'), 'r', encoding='utf-8') as f:
    LONG_DESCRIPTION = f.read()

# 读取requirements.txt作为项目依赖
with open(os.path.join(HERE, 'requirements.txt'), 'r', encoding='utf-8') as f:
    INSTALL_REQUIRES = [line.strip() for line in f if line.strip() and not line.startswith('#')]

# 项目元数据
setup(
    # 项目名称
    name='NewsAI_Analyzer',
    
    # 项目版本
    version='1.0.0',
    
    # 项目描述
    description='基于人工智能的新闻分析与推荐系统',
    long_description=LONG_DESCRIPTION,
    long_description_content_type='text/markdown',
    
    # 项目URL
    url='https://github.com/yourusername/NewsAI_Analyzer',
    
    # 项目作者信息
    author='Your Name',
    author_email='your.email@example.com',
    
    # 项目许可证
    license='MIT',
    
    # 项目分类器
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.6',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Software Development :: Libraries :: Python Modules',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Text Processing :: Linguistic',
        'Topic :: Internet :: WWW/HTTP :: Indexing/Search',
    ],
    
    # 项目关键字
    keywords='news, ai, analysis, recommendation, crawler, nlp, machine-learning',
    
    # 项目包
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    
    # 项目依赖
    install_requires=INSTALL_REQUIRES,
    
    # 额外依赖
    extras_require={
        'dev': [
            'pytest>=6.0',
            'pytest-cov>=2.12',
            'flake8>=4.0',
            'black>=22.0',
            'isort>=5.0',
            'mypy>=0.930',
        ],
        'test': [
            'pytest>=6.0',
            'pytest-cov>=2.12',
        ],
        'docs': [
            'sphinx>=4.0',
            'sphinx_rtd_theme>=1.0',
            'sphinx-autodoc-typehints>=1.12',
        ],
    },
    
    # 项目入口点
    entry_points={
        'console_scripts': [
            'news_ai_analyzer=main:main',
            'news_ai_crawler=src.data_collection.news_crawler:main',
            'news_ai_processor=src.preprocessing.data_processor:main',
            'news_ai_server=src.api.api_service:run_server',
        ],
    },
    
    # 项目数据文件
    package_data={
        '': ['*.json', '*.yml', '*.yaml', '*.ini'],
    },
    
    # 项目包含的非Python文件
    include_package_data=True,
    
    # 项目Python版本要求
    python_requires='>=3.6',
    
    # 项目测试套件
    test_suite='tests',
    
    # 项目zip_safe标志
    zip_safe=False,
    
    # 项目平台要求
    platforms=['any'],
    
    # 项目下载URL
    download_url='https://github.com/yourusername/NewsAI_Analyzer/archive/refs/tags/v1.0.0.tar.gz',
    
    # 项目命令类
    cmdclass={},
    
    # 项目setup_requires
    setup_requires=[],
    
    # 项目提供的其他资源
    provides=[
        'NewsAI_Analyzer',
    ],
    
    # 项目需求的其他包
    requires=[],
)

# 显示安装完成信息
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'install':
    print("\n" + "=" * 70)
    print("  NewsAI_Analyzer 安装完成!")
    print("=" * 70)
    print("\n可用命令:")
    print("  - news_ai_analyzer: 运行主程序")
    print("  - news_ai_crawler: 运行新闻爬虫")
    print("  - news_ai_processor: 运行数据处理器")
    print("  - news_ai_server: 运行API服务器")
    print("\n运行测试:")
    print("  python -m pytest")
    print("=" * 70 + "\n")