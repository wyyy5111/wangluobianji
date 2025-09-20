#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TextUtils模块
提供文本处理的通用工具函数
"""

import re
import string
import jieba
import jieba.analyse
from typing import List, Dict, Set, Optional
import logging
import unicodedata

# 配置jieba分词
jieba.setLogLevel(logging.INFO)

class TextUtils:
    """文本处理工具类"""
    
    # 中文常用停用词列表
    CHINESE_STOPWORDS = {
        '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要',
        '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '我们', '来', '到', '对', '上', '着', '地', '得', '而',
        '于', '把', '向', '往', '与', '同', '跟', '吧', '吗', '呢', '啊', '呀', '之', '以', '可', '其', '所', '为', '凡',
        '等', '此', '但', '则', '或', '既', '及', '抑', '然', '且', '若', '因', '由', '凭', '据', '按', '照', '依', '据',
        '根据', '鉴于', '基于', '随着', '通过', '经过', '因为', '由于', '以便', '以免', '为了', '关于', '对于', '至于',
        '于是', '因此', '所以', '然而', '但是', '可是', '不过', '只是', '另外', '此外', '而且', '并且', '或者', '还是',
        '要么', '与其', '不如', '宁可', '尽管', '不管', '无论', '即使', '虽然', '既然', '要是', '如果', '假如', '倘若',
        '倘使', '只要', '只有', '除非', '否则', '以便', '以免', '为了', '所以', '因此', '从而', '因而', '进而', '反而',
        '其实', '实际', '的确', '确实', '简直', '完全', '绝对', '十分', '非常', '格外', '特别', '尤其', '更加', '越',
        '越', '愈', '略微', '稍微', '几乎', '将近', '大约', '大概', '恰好', '刚好', '刚刚', '已经', '曾经', '早已', '一向',
        '一直', '始终', '永远', '仍然', '还', '再', '又', '也', '同样', '同样地', '一样', '一致', '一起', '一同', '一道',
        '一齐', '共同', '相互', '彼此', '各', '每', '某个', '某些', '有的', '有些', '其他', '另外', '此外', '除此以外',
        '之类', '等等', '表示', '表明', '说明', '认为', '觉得', '感觉', '感到', '以为', '知道', '了解', '认识', '明白',
        '懂得', '理解', '掌握', '学会', '看见', '看到', '听见', '听到', '发现', '发明', '创造', '制造', '制作', '生产',
        '产生', '出现', '呈现', '展现', '表现', '显示', '展示', '体现', '反映', '表达', '传达', '传递', '传播', '宣传',
        '推广', '发扬', '发挥', '运用', '应用', '使用', '利用', '采用', '采取', '选取', '选择', '挑选', '选出', '确定',
        '决定', '制定', '规定', '制度', '体制', '机制', '系统', '体系', '组织', '机构', '团体', '群体', '个人', '人们',
        '人民', '群众', '大众', '公众', '社会', '国家', '政府', '企业', '公司', '单位', '部门', '组织', '机构', '团体',
        '群体', '个人', '人们', '人民', '群众', '大众', '公众', '社会', '国家', '政府', '企业', '公司', '单位', '部门'
    }
    
    @staticmethod
    def clean_text(text: str) -> str:
        """清理文本，去除无用字符"""
        if not text or not isinstance(text, str):
            return ""
        
        # 转换为字符串
        text = str(text)
        
        # 移除HTML标签
        text = re.sub(r'<[^>]+>', '', text)
        
        # 移除URL
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # 移除电子邮件地址
        text = re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}', '', text)
        
        # 移除多余的空格、换行符和制表符
        text = re.sub(r'\s+', ' ', text)
        
        # 移除特殊字符，但保留中文字符、英文字母、数字和常见标点
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9,.!?，。！？:：;；"\'\s]', '', text)
        
        # 标准化空白字符
        text = text.strip()
        
        return text
    
    @staticmethod
    def tokenize_text(text: str, language: str = 'zh') -> List[str]:
        """对文本进行分词"""
        if not text:
            return []
        
        if language == 'zh':
            # 中文分词使用jieba
            return list(jieba.cut(text))
        else:
            # 英文分词（简单空格分词）
            return text.lower().translate(str.maketrans('', '', string.punctuation)).split()
    
    @staticmethod
    def remove_stopwords(tokens: List[str], language: str = 'zh') -> List[str]:
        """移除停用词"""
        if language == 'zh':
            return [token for token in tokens if token and token not in TextUtils.CHINESE_STOPWORDS]
        else:
            # 这里可以添加英文停用词处理
            return tokens
    
    @staticmethod
    def extract_keywords(text: str, top_k: int = 10, with_weight: bool = False) -> List[str]:
        """提取文本关键词"""
        if not text:
            return []
        
        try:
            # 使用jieba的TF-IDF提取关键词
            if with_weight:
                return jieba.analyse.extract_tags(text, topK=top_k, withWeight=True)
            else:
                return jieba.analyse.extract_tags(text, topK=top_k)
        except Exception as e:
            logging.error(f"提取关键词时出错: {str(e)}")
            return []
    
    @staticmethod
    def calculate_text_similarity(text1: str, text2: str) -> float:
        """计算文本相似度（简单实现）"""
        if not text1 or not text2:
            return 0.0
        
        # 分词并移除停用词
        tokens1 = set(TextUtils.remove_stopwords(TextUtils.tokenize_text(text1)))
        tokens2 = set(TextUtils.remove_stopwords(TextUtils.tokenize_text(text2)))
        
        # 计算Jaccard相似度
        if not tokens1 and not tokens2:
            return 1.0
        
        intersection = len(tokens1 & tokens2)
        union = len(tokens1 | tokens2)
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def normalize_text(text: str) -> str:
        """标准化文本"""
        if not text:
            return ""
        
        # 统一全角字符为半角
        text = TextUtils._full_to_half(text)
        
        # 转换为小写
        text = text.lower()
        
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    @staticmethod
    def _full_to_half(text: str) -> str:
        """将全角字符转换为半角字符"""
        result = []
        for char in text:
            code = ord(char)
            # 全角空格转半角空格
            if code == 0x3000:
                code = 0x0020
            # 全角字符(0xFF01-0xFF5E)转半角字符(0x21-0x7E)
            elif 0xFF01 <= code <= 0xFF5E:
                code -= 0xFEE0
            result.append(chr(code))
        return ''.join(result)
    
    @staticmethod
    def truncate_text(text: str, max_length: int, suffix: str = '...') -> str:
        """截断文本到指定长度"""
        if not text or len(text) <= max_length:
            return text
        
        if max_length <= len(suffix):
            return suffix[:max_length]
        
        return text[:max_length - len(suffix)] + suffix
    
    @staticmethod
    def count_words(text: str, language: str = 'zh') -> int:
        """统计文本字数"""
        if not text:
            return 0
        
        if language == 'zh':
            # 中文按字符计数
            return len(text)
        else:
            # 英文按单词计数
            return len(text.strip().split())
    
    @staticmethod
    def remove_duplicate_sentences(text: str) -> str:
        """移除重复的句子"""
        if not text:
            return ""
        
        # 简单的句子分割（基于常见的中文和英文句号）
        sentences = re.split(r'[。.!！？?]', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # 使用集合去重
        seen = set()
        unique_sentences = []
        
        for sentence in sentences:
            if sentence not in seen:
                seen.add(sentence)
                unique_sentences.append(sentence)
        
        return '。'.join(unique_sentences)

# 为了兼容原有的导入方式，提供单独的函数

def clean_text(text: str) -> str:
    """清理文本的快捷函数"""
    return TextUtils.clean_text(text)

def tokenize_text(text: str, language: str = 'zh') -> List[str]:
    """分词的快捷函数"""
    return TextUtils.tokenize_text(text, language)

def remove_stopwords(tokens: List[str], language: str = 'zh') -> List[str]:
    """移除停用词的快捷函数"""
    return TextUtils.remove_stopwords(tokens, language)

def extract_keywords(text: str, top_k: int = 10, with_weight: bool = False) -> List[str]:
    """提取关键词的快捷函数"""
    return TextUtils.extract_keywords(text, top_k, with_weight)