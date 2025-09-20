#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TextModel模块
负责处理新闻文本的分析，包括情感分析、主题提取等
"""

import os
import sys
import logging
import numpy as np
try:
    import tensorflow as tf
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.layers import (
        Input, Dense, Dropout, LSTM, Embedding,
        Bidirectional, GlobalAveragePooling1D, Reshape, Concatenate
    )
except Exception:
    tf = None
    Model = None
    load_model = None
    Input = Dense = Dropout = LSTM = Embedding = Bidirectional = GlobalAveragePooling1D = Reshape = Concatenate = None
from transformers import BertTokenizer, BertForSequenceClassification
try:
    from transformers import TFBertModel
except Exception:
    TFBertModel = None
import pickle
import json
from datetime import datetime

# 新增：尝试导入PyTorch与HF自动模型
try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification
except Exception:
    torch = None

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.text_utils import clean_text, tokenize_text
from src.utils.data_storage import DataStorage
from src.utils.config_loader import ConfigLoader

class TextModel:
    """文本模型类，负责处理新闻文本的分析任务"""
    
    def __init__(self, config):
        """初始化文本模型"""
        self.config = config
        self.logger = logging.getLogger("TextModel")
        self.data_storage = DataStorage(config)
        
        # 模型保存路径
        self.models_dir = os.path.join(self.config.get("data_dir", "data"), "models")
        os.makedirs(self.models_dir, exist_ok=True)
        
        # BERT模型配置
        self.bert_model_name = self.config.get("bert_model_name", "bert-base-chinese")
        self.max_seq_length = self.config.get("max_seq_length", 512)
        # 新增：离线/本地仅加载开关
        self.local_files_only = bool(self.config.get("local_files_only", False))
        if self.local_files_only:
            # 强制Transformers离线模式，避免任何联网请求
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        
        # 情感分析模型路径
        self.sentiment_model_path = os.path.join(self.models_dir, "sentiment_model")
        
        # 主题模型路径
        self.topic_model_path = os.path.join(self.models_dir, "topic_model")
        
        # 初始化模型变量
        self.tokenizer = None
        self.bert_model = None
        self.sentiment_model = None
        self.topic_model = None

        # 新增：Torch 后端控制
        self.use_torch_backend = False
        self.torch_device = 'cpu'
        self.sentiment_torch_model = None
        self.topic_torch_model = None
        
        # 类别标签
        self.sentiment_labels = {0: "负面", 1: "中性", 2: "正面"}
        self.topic_labels = {
            0: "政治", 1: "经济", 2: "文化", 3: "科技",
            4: "体育", 5: "教育", 6: "医疗", 7: "娱乐",
            8: "国际", 9: "其他"
        }
        # 降级标记
        self._fallback_used = False
    
    def load_tokenizer(self):
        """加载BERT分词器"""
        if self.tokenizer is None:
            self.logger.info(f"加载BERT分词器: {self.bert_model_name}")
            try:
                self.tokenizer = BertTokenizer.from_pretrained(self.bert_model_name, local_files_only=self.local_files_only)
            except Exception as e:
                self.logger.error(f"加载BERT分词器失败: {str(e)}", exc_info=True)
                # 使用本地缓存的分词器（如果有）
                local_tokenizer_path = os.path.join(self.models_dir, "tokenizer")
                if os.path.exists(local_tokenizer_path):
                    self.logger.info(f"尝试加载本地分词器: {local_tokenizer_path}")
                    self.tokenizer = BertTokenizer.from_pretrained(local_tokenizer_path, local_files_only=True)
        return self.tokenizer
    
    def load_bert_base_model(self):
        """加载基础BERT模型"""
        if self.bert_model is None:
            self.logger.info(f"加载BERT基础模型: {self.bert_model_name}")
            try:
                if TFBertModel is None:
                    raise RuntimeError("TFBertModel 不可用（可能未安装TensorFlow或transformers[tf]），无法加载TF版BERT模型")
                self.bert_model = TFBertModel.from_pretrained(self.bert_model_name, local_files_only=self.local_files_only)
            except Exception as e:
                self.logger.error(f"加载BERT基础模型失败: {str(e)}", exc_info=True)
                # 使用本地缓存的模型（如果有）
                local_bert_path = os.path.join(self.models_dir, "bert_base")
                if os.path.exists(local_bert_path) and TFBertModel is not None:
                    self.logger.info(f"尝试加载本地BERT模型: {local_bert_path}")
                    self.bert_model = TFBertModel.from_pretrained(local_bert_path, local_files_only=True)
        return self.bert_model
    
    def build_sentiment_model(self):
        """构建情感分析模型"""
        self.logger.info("构建情感分析模型...")
        
        # 加载基础BERT模型
        self.load_bert_base_model()
        
        # 若BERT不可用，使用轻量级降级模型，保持相同输入签名
        if self.bert_model is None:
            self.logger.warning("BERT基础模型不可用，情感分析将使用轻量级降级模型（Embedding + 池化），仅用于演示/占位。")
            model = self._build_lightweight_sentiment_model()
            self.sentiment_model = model
            return model
        
        # 定义模型输入
        input_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='input_ids')
        attention_mask = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='attention_mask')
        token_type_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='token_type_ids')
        
        # 获取BERT输出
        bert_output = self.bert_model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        
        # 使用[CLS]标记的输出进行分类
        cls_output = bert_output.pooler_output
        
        # 添加分类层
        x = Dropout(0.3)(cls_output)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        output = Dense(len(self.sentiment_labels), activation='softmax')(x)
        
        # 构建完整模型
        model = Model(inputs=[input_ids, attention_mask, token_type_ids], outputs=output)
        
        # 冻结BERT层（可选）
        if self.config.get("freeze_bert", False):
            for layer in self.bert_model.layers:
                layer.trainable = False
        
        # 编译模型
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.sentiment_model = model
        return model
    
    def build_topic_model(self):
        """构建主题分类模型"""
        self.logger.info("构建主题分类模型...")
        
        # 这里可以使用与情感分析类似的结构，或者根据需求调整
        self.load_bert_base_model()
        
        # 若BERT不可用，使用轻量级降级模型，保持相同输入签名
        if self.bert_model is None:
            self.logger.warning("BERT基础模型不可用，主题分类将使用轻量级降级模型（Embedding + 池化），仅用于演示/占位。")
            model = self._build_lightweight_topic_model()
            self.topic_model = model
            return model
        
        # 定义模型输入
        input_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='input_ids')
        attention_mask = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='attention_mask')
        token_type_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='token_type_ids')
        
        # 获取BERT输出
        bert_output = self.bert_model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        
        # 使用[CLS]标记的输出进行分类
        cls_output = bert_output.pooler_output
        
        # 添加分类层
        x = Dropout(0.3)(cls_output)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        output = Dense(len(self.topic_labels), activation='softmax')(x)
        
        # 构建完整模型
        model = Model(inputs=[input_ids, attention_mask, token_type_ids], outputs=output)
        
        # 冻结BERT层（可选）
        if self.config.get("freeze_bert_topic", False):
            for layer in self.bert_model.layers:
                layer.trainable = False
        
        # 编译模型
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.topic_model = model
        return model
    
    def _build_lightweight_sentiment_model(self):
        """当BERT不可用时，构建一个轻量级情感分析占位模型。
        该模型保留与BERT版相同的输入签名（input_ids, attention_mask, token_type_ids），
        仅实际使用 input_ids -> Embedding -> 平均池化 -> 全连接分类。
        """
        self._fallback_used = True
        # 确保分词器已加载以确定词表大小
        self.load_tokenizer()
        vocab_size = getattr(self.tokenizer, "vocab_size", 30522)
        embed_dim = int(self.config.get("fallback_embed_dim", 128))
        
        # 定义与BERT一致的三路输入
        input_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='input_ids')
        attention_mask = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='attention_mask')
        token_type_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='token_type_ids')
        
        # 仅使用 input_ids 进行表示学习
        x = Embedding(input_dim=vocab_size, output_dim=embed_dim, mask_zero=False)(input_ids)
        x = GlobalAveragePooling1D()(x)
        
        # 将另外两个输入以轻量方式接入计算图，避免未连接输入导致的错误
        am = Reshape((self.max_seq_length, 1))(attention_mask)
        am = GlobalAveragePooling1D()(am)
        tt = Reshape((self.max_seq_length, 1))(token_type_ids)
        tt = GlobalAveragePooling1D()(tt)
        
        x = Concatenate()([x, am, tt])
        x = Dropout(0.3)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        output = Dense(len(self.sentiment_labels), activation='softmax')(x)
        
        model = Model(inputs=[input_ids, attention_mask, token_type_ids], outputs=output)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        self.logger.warning("已启用情感分析轻量级降级模型（随机初始化，非生产精度）")
        return model
    
    def _build_lightweight_topic_model(self):
        """当BERT不可用时，构建一个轻量级主题分类占位模型。
        保持相同输入签名，仅使用 input_ids。"""
        self._fallback_used = True
        # 确保分词器已加载以确定词表大小
        self.load_tokenizer()
        vocab_size = getattr(self.tokenizer, "vocab_size", 30522)
        embed_dim = int(self.config.get("fallback_embed_dim", 128))
        
        input_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='input_ids')
        attention_mask = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='attention_mask')
        token_type_ids = Input(shape=(self.max_seq_length,), dtype=tf.int32, name='token_type_ids')
        
        x = Embedding(input_dim=vocab_size, output_dim=embed_dim, mask_zero=False)(input_ids)
        x = GlobalAveragePooling1D()(x)
        am = Reshape((self.max_seq_length, 1))(attention_mask)
        am = GlobalAveragePooling1D()(am)
        tt = Reshape((self.max_seq_length, 1))(token_type_ids)
        tt = GlobalAveragePooling1D()(tt)
        
        x = Concatenate()([x, am, tt])
        x = Dropout(0.3)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        output = Dense(len(self.topic_labels), activation='softmax')(x)
        
        model = Model(inputs=[input_ids, attention_mask, token_type_ids], outputs=output)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        self.logger.warning("已启用主题分类轻量级降级模型（随机初始化，非生产精度）")
        return model

    def _load_torch_models(self):
        """加载PyTorch版情感/主题分类模型（尽量不因单个任务失败而整体回退）"""
        if torch is None:
            raise RuntimeError("PyTorch 未安装")
        self.torch_device = 'cuda' if (hasattr(torch, 'cuda') and torch.cuda.is_available()) else 'cpu'

        # 优先加载情感分类（通常我们只有该任务的微调权重）
        model_name = self.bert_model_name
        self.logger.info(f"[PyTorch] 加载情感分类模型: {model_name} (num_labels={len(self.sentiment_labels)}) on {self.torch_device}")
        try:
            # 不强制覆盖 num_labels，优先使用预训练权重自带的分类头以避免离线权重尺寸不匹配
            self.sentiment_torch_model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                local_files_only=self.local_files_only
            )
            self.sentiment_torch_model.to(self.torch_device)
            self.sentiment_torch_model.eval()
        except Exception as e:
            self.logger.warning(f"[PyTorch] 情感分类模型加载失败: {e}")
            self.sentiment_torch_model = None

        # 主题分类模型
        self.logger.info(f"[PyTorch] 加载主题分类模型: {model_name} (num_labels={len(self.topic_labels)}) on {self.torch_device}")
        try:
            self.topic_torch_model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                # 对主题任务允许分类头尺寸不匹配，必要时随机初始化新头
                local_files_only=self.local_files_only,
                ignore_mismatched_sizes=True
            )
            self.topic_torch_model.to(self.torch_device)
            self.topic_torch_model.eval()
        except Exception as e:
            self.logger.warning(f"[PyTorch] 主题分类模型加载失败: {e}")
            self.topic_torch_model = None

        if self.sentiment_torch_model is None and self.topic_torch_model is None:
            self.logger.warning("[PyTorch] 两个任务的模型均未成功加载，将回退到 Keras/TensorFlow 分支或轻量级降级模型")
        else:
            self.use_torch_backend = True
            self.logger.info("文本分析将使用 PyTorch 后端（transformers AutoModelForSequenceClassification）")

    def load_model(self):
        """加载预训练模型"""
        self.logger.info("开始加载文本分析模型...")
        
        # 加载分词器
        self.load_tokenizer()
        
        # 优先尝试使用PyTorch后端
        if torch is not None:
            try:
                self._load_torch_models()
                self.use_torch_backend = True
                self.logger.info("文本分析将使用 PyTorch 后端（transformers AutoModelForSequenceClassification）")
            except Exception as e:
                self.logger.error(f"加载PyTorch文本模型失败，将回退至轻量级Keras占位模型: {str(e)}", exc_info=True)
                self.use_torch_backend = False
        else:
            self.logger.warning("未检测到PyTorch，文本分析将回退至轻量级Keras占位模型。")
            self.use_torch_backend = False
        
        # 当无法使用PyTorch时，构建/加载Keras模型
        if not self.use_torch_backend:
            # 尝试加载情感分析模型
            try:
                if os.path.exists(self.sentiment_model_path):
                    self.logger.info(f"加载预训练情感分析模型: {self.sentiment_model_path}")
                    self.sentiment_model = load_model(self.sentiment_model_path)
                else:
                    self.logger.info("未找到预训练情感分析模型，构建轻量级占位模型")
                    self.build_sentiment_model()
            except Exception as e:
                self.logger.error(f"加载情感分析模型失败: {str(e)}", exc_info=True)
                self.build_sentiment_model()
            
            # 尝试加载主题分类模型
            try:
                if os.path.exists(self.topic_model_path):
                    self.logger.info(f"加载预训练主题分类模型: {self.topic_model_path}")
                    self.topic_model = load_model(self.topic_model_path)
                else:
                    self.logger.info("未找到预训练主题分类模型，构建轻量级占位模型")
                    self.build_topic_model()
            except Exception as e:
                self.logger.error(f"加载主题分类模型失败: {str(e)}", exc_info=True)
                self.build_topic_model()
        
        self.logger.info("文本分析模型加载完成！")
    
    def tokenize_text(self, text):
        """对文本进行分词处理（支持无HF分词器的离线模式）"""
        if not self.tokenizer:
            self.load_tokenizer()
        # 若仍没有可用的HF tokenizer，则使用离线简易编码（TF张量）
        if not self.tokenizer:
            return self._simple_offline_tokenize(text, return_tensors='tf')
        # 使用HF tokenizer
        cleaned_text = clean_text(text)
        inputs = self.tokenizer.encode_plus(
            cleaned_text,
            add_special_tokens=True,
            max_length=self.max_seq_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors='tf'
        )
        return inputs
    
    def _simple_offline_tokenize(self, text, return_tensors='tf'):
        """在无HF分词器时的简易离线分词与编码，保留与BERT输入相同的签名。
        - 采用字符级/空白切分并通过哈希映射到固定词表大小（默认30522）。
        - 构造 [CLS](101) 与 [SEP](102)，PAD=0。
        return: { 'input_ids', 'attention_mask', 'token_type_ids' }
        """
        vocab_size = 30522
        max_len = int(self.max_seq_length)
        # 清洗
        text = clean_text(text or "")
        # 基础切分：中文逐字，其他按空白
        tokens = list(text.strip())
        # 将字符映射到ID（避免与特殊符冲突，映射范围从 103..vocab_size-1）
        mapped = []
        for t in tokens:
            h = abs(hash(t))
            mapped_id = 103 + (h % (vocab_size - 103))
            mapped.append(mapped_id)
        # 添加特殊符并截断/填充
        ids = [101] + mapped[: max_len - 2] + [102]
        pad_len = max_len - len(ids)
        if pad_len > 0:
            ids += [0] * pad_len
        attn = [1 if i != 0 else 0 for i in ids]
        token_type = [0] * max_len
        if return_tensors == 'pt' and torch is not None:
            import torch as _torch
            return {
                'input_ids': _torch.tensor([ids], dtype=_torch.long),
                'attention_mask': _torch.tensor([attn], dtype=_torch.long),
                'token_type_ids': _torch.tensor([token_type], dtype=_torch.long)
            }
        elif tf is not None:
            return {
                'input_ids': tf.convert_to_tensor([ids], dtype=tf.int32),
                'attention_mask': tf.convert_to_tensor([attn], dtype=tf.int32),
                'token_type_ids': tf.convert_to_tensor([token_type], dtype=tf.int32)
            }
        else:
            # 兜底：返回numpy数组，供可能的非TF推理路径使用
            import numpy as _np
            return {
                'input_ids': _np.asarray([ids], dtype=_np.int32),
                'attention_mask': _np.asarray([attn], dtype=_np.int32),
                'token_type_ids': _np.asarray([token_type], dtype=_np.int32)
            }
    
    def analyze_sentiment(self, text):
        """分析文本情感"""
        # 确保至少一种后端已加载
        if self.sentiment_torch_model is None and self.sentiment_model is None:
            self.load_model()
        
        if self.use_torch_backend and self.sentiment_torch_model is not None:
            try:
                cleaned_text = clean_text(text)
                if self.tokenizer is None:
                    inputs = self._simple_offline_tokenize(cleaned_text, return_tensors='pt')
                else:
                    inputs = self.tokenizer(
                        cleaned_text,
                        add_special_tokens=True,
                        max_length=self.max_seq_length,
                        padding='max_length',
                        truncation=True,
                        return_attention_mask=True,
                        return_token_type_ids=True,
                        return_tensors='pt'
                    )
                inputs = {k: v.to(self.torch_device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.sentiment_torch_model(**inputs)
                    logits = outputs.logits
                    probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
                sentiment_id = int(np.argmax(probs))
                sentiment_score = float(probs[sentiment_id])
                sentiment_label = self.sentiment_labels.get(sentiment_id, "未知")
                return {
                    "sentiment_id": sentiment_id,
                    "sentiment_label": sentiment_label,
                    "sentiment_score": sentiment_score,
                    "confidence": float(np.max(probs))
                }
            except Exception as e:
                self.logger.error(f"[PyTorch] 情感分析失败，回退至轻量级占位模型: {str(e)}", exc_info=True)
                self.use_torch_backend = False
                # 继续走Keras分支
        
        if not self.sentiment_model:
            # 若仍未就绪，则构建轻量级模型
            self.build_sentiment_model()
        
        try:
            # 分词处理
            inputs = self.tokenize_text(text)
            
            # 模型预测
            predictions = self.sentiment_model.predict({
                'input_ids': inputs['input_ids'],
                'attention_mask': inputs['attention_mask'],
                'token_type_ids': inputs['token_type_ids']
            })
            
            # 获取预测结果
            sentiment_id = np.argmax(predictions[0])
            sentiment_score = float(predictions[0][sentiment_id])
            sentiment_label = self.sentiment_labels.get(sentiment_id, "未知")
            
            return {
                "sentiment_id": int(sentiment_id),
                "sentiment_label": sentiment_label,
                "sentiment_score": sentiment_score,
                "confidence": float(np.max(predictions[0]))
            }
            
        except Exception as e:
            self.logger.error(f"情感分析出错: {str(e)}", exc_info=True)
            return {
                "sentiment_id": -1,
                "sentiment_label": "分析失败",
                "sentiment_score": 0.0,
                "confidence": 0.0
            }
    
    def classify_topic(self, text):
        """分类文本主题"""
        # 确保至少一种后端已加载
        if self.topic_torch_model is None and self.topic_model is None:
            self.load_model()
        
        if self.use_torch_backend and self.topic_torch_model is not None:
            try:
                cleaned_text = clean_text(text)
                if self.tokenizer is None:
                    inputs = self._simple_offline_tokenize(cleaned_text, return_tensors='pt')
                else:
                    inputs = self.tokenizer(
                        cleaned_text,
                        add_special_tokens=True,
                        max_length=self.max_seq_length,
                        padding='max_length',
                        truncation=True,
                        return_attention_mask=True,
                        return_token_type_ids=True,
                        return_tensors='pt'
                    )
                inputs = {k: v.to(self.torch_device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = self.topic_torch_model(**inputs)
                    logits = outputs.logits
                    probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
                topic_id = int(np.argmax(probs))
                topic_score = float(probs[topic_id])
                topic_label = self.topic_labels.get(topic_id, "未知")
                return {
                    "topic_id": topic_id,
                    "topic_label": topic_label,
                    "topic_score": topic_score,
                    "confidence": float(np.max(probs))
                }
            except Exception as e:
                self.logger.error(f"[PyTorch] 主题分类失败，回退至轻量级占位模型: {str(e)}", exc_info=True)
                self.use_torch_backend = False
                # 继续走Keras分支
        
        if not self.topic_model:
            # 若仍未就绪，则构建轻量级模型
            self.build_topic_model()
        
        try:
            # 分词处理
            inputs = self.tokenize_text(text)
            
            # 模型预测
            predictions = self.topic_model.predict({
                'input_ids': inputs['input_ids'],
                'attention_mask': inputs['attention_mask'],
                'token_type_ids': inputs['token_type_ids']
            })
            
            # 获取预测结果
            topic_id = np.argmax(predictions[0])
            topic_score = float(predictions[0][topic_id])
            topic_label = self.topic_labels.get(topic_id, "未知")
            
            return {
                "topic_id": int(topic_id),
                "topic_label": topic_label,
                "topic_score": topic_score,
                "confidence": float(np.max(predictions[0]))
            }
            
        except Exception as e:
            self.logger.error(f"主题分类出错: {str(e)}", exc_info=True)
            return {
                "topic_id": -1,
                "topic_label": "分析失败",
                "topic_score": 0.0,
                "confidence": 0.0
            }
    
    def extract_keywords(self, text, top_k=10):
        """提取文本关键词（基于TF-IDF或TextRank算法）"""
        try:
            # 这里使用简化的关键词提取方法
            # 实际项目中可以使用更复杂的算法如TextRank
            
            # 清洗和分词
            cleaned_text = clean_text(text)
            tokens = tokenize_text(cleaned_text)
            
            # 统计词频
            word_freq = {}
            for token in tokens:
                if len(token) > 1:  # 过滤单个字符
                    word_freq[token] = word_freq.get(token, 0) + 1
            
            # 排序并提取Top K关键词
            sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:top_k]
            
            # 计算总词数
            total_words = sum(word_freq.values())
            
            # 格式化结果
            keywords = [
                {
                    "word": word,
                    "frequency": freq,
                    "weight": round(freq / total_words, 4)
                }
                for word, freq in sorted_words
            ]
            
            return keywords
            
        except Exception as e:
            self.logger.error(f"关键词提取出错: {str(e)}", exc_info=True)
            return []
    
    def summarize_text(self, text, max_length=100):
        """文本摘要生成"""
        try:
            # 这里使用简化的摘要生成方法
            # 实际项目中可以使用更复杂的算法如TextRank或预训练的摘要模型
            
            # 清洗文本
            cleaned_text = clean_text(text)
            
            # 简单的摘要方法：取前N个字符
            if len(cleaned_text) <= max_length:
                summary = cleaned_text
            else:
                # 寻找句子边界进行截断
                summary = cleaned_text[:max_length]
                last_period = summary.rfind('。')
                if last_period > max_length * 0.7:  # 确保摘要至少有一定长度
                    summary = summary[:last_period + 1]
                else:
                    summary = summary + '...'
            
            return summary
            
        except Exception as e:
            self.logger.error(f"文本摘要生成出错: {str(e)}", exc_info=True)
            return "摘要生成失败"
    
    def save_models(self):
        """保存模型"""
        self.logger.info("保存文本分析模型...")
        
        # 保存分词器
        if self.tokenizer:
            tokenizer_path = os.path.join(self.models_dir, "tokenizer")
            self.tokenizer.save_pretrained(tokenizer_path)
            self.logger.info(f"分词器已保存到: {tokenizer_path}")
        
        # 保存情感分析模型
        if self.sentiment_model:
            self.sentiment_model.save(self.sentiment_model_path)
            self.logger.info(f"情感分析模型已保存到: {self.sentiment_model_path}")
        
        # 保存主题分类模型
        if self.topic_model:
            self.topic_model.save(self.topic_model_path)
            self.logger.info(f"主题分类模型已保存到: {self.topic_model_path}")
        
        # 保存标签映射
        labels_path = os.path.join(self.models_dir, "labels.json")
        with open(labels_path, "w", encoding="utf-8") as f:
            json.dump({
                "sentiment_labels": self.sentiment_labels,
                "topic_labels": self.topic_labels
            }, f, ensure_ascii=False, indent=2)
        
        self.logger.info("文本分析模型保存完成！")
    
    def train_models(self, training_data):
        """训练模型"""
        self.logger.info("开始训练文本分析模型...")
        
        # 这里应该包含完整的模型训练逻辑
        # 包括数据预处理、训练、验证、评估等步骤
        
        # 由于这是示例代码，这里只提供框架
        self.logger.warning("训练功能未完全实现，仅提供框架")
        
        # 实际项目中应该实现完整的训练流程
        
        # 保存训练好的模型
        self.save_models()
        
        self.logger.info("文本分析模型训练完成！")

# 示例用法
if __name__ == "__main__":
    # 简单配置示例
    config = {
        "data_dir": "../../data",
        "bert_model_name": "bert-base-chinese",
        "max_seq_length": 256,
        "freeze_bert": False
    }
    
    text_model = TextModel(config)
    text_model.load_model()
    
    # 测试文本
    sample_text = "人工智能技术在新闻领域的应用越来越广泛，不仅提高了新闻生产效率，还改善了用户体验。"
    
    # 分析情感
    sentiment_result = text_model.analyze_sentiment(sample_text)
    print(f"情感分析结果: {sentiment_result}")
    
    # 分类主题
    topic_result = text_model.classify_topic(sample_text)
    print(f"主题分类结果: {topic_result}")
    
    # 提取关键词
    keywords = text_model.extract_keywords(sample_text)
    print(f"关键词提取结果: {keywords}")
    
    # 生成摘要
    summary = text_model.summarize_text(sample_text)
    print(f"文本摘要: {summary}")