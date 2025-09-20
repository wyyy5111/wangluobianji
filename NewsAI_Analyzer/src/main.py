#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
该文件已弃用：请使用顶层入口 NewsAI_Analyzer/main.py
为避免混淆，本文件仅作转发调用。
"""

import os
import sys

# 顶层 NewsAI_Analyzer 目录（包含 main.py）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

try:
    from main import main as entry_main
except Exception as e:
    raise RuntimeError("请使用顶层入口运行：python NewsAI_Analyzer/main.py") from e

if __name__ == "__main__":
    print("提示：该入口已合并为顶层 NewsAI_Analyzer/main.py，正在为你转发执行...")
    entry_main()