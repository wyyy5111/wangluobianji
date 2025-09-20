import json, os, sys, torch
from transformers import AutoModelForSequenceClassification
sys.path.append(r"C:\Users\33387\Desktop\每日算法2\Py0915\NewsAI_Analyzer")
from src.models.text_model import TextModel

with open(r"C:\Users\33387\Desktop\每日算法2\Py0915\NewsAI_Analyzer\config.json", 'r', encoding='utf-8') as f:
    cfg = json.load(f)

cfg["bert_model_name"] = r"C:\Users\33387\Desktop\每日算法2\Py0915\NewsAI_Analyzer\data\models\checkpoints\Erlangshen-Roberta-110M-Sentiment"
cfg["local_files_only"] = True

m = TextModel(cfg)
# 仅手动加载情感 PyTorch 模型，避免因主题模型导致整体回退
model_path = cfg["bert_model_name"]
print("Loading torch sentiment model from:", model_path)
m.sentiment_torch_model = AutoModelForSequenceClassification.from_pretrained(
    model_path, local_files_only=True
)
m.use_torch_backend = True
# 确保分词器可用
m.load_tokenizer()

samples = [
    "这款手机的做工非常精致，使用体验也很流畅，性价比很高。",
    "发布会宣布新的税收政策引发市场震荡，投资者情绪谨慎。",
    "服务态度太差了，我再也不会来了。"
]
for t in samples:
    out = m.analyze_sentiment(t)
    print(out)
