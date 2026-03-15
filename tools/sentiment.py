# -*- coding: utf-8 -*-
"""
情感分析工具
基于 snownlp 库进行中文情感分析
"""

from snownlp import SnowNLP
from typing import Dict, Any


def analyze_sentiment(text: str) -> Dict[str, Any]:
    """
    分析单条文本的情感
    
    Args:
        text: 评论文本
        
    Returns:
        {
            "sentiment": "positive" | "neutral" | "negative",
            "score": float,  # 0-1 之间的分数
            "label": str     # 中文标签
        }
    """
    if not text or not text.strip():
        return {
            "sentiment": "neutral",
            "score": 0.5,
            "label": "中性"
        }
    
    try:
        s = SnowNLP(text)
        score = s.sentiments
        
        if score > 0.6:
            sentiment = "positive"
            label = "正面"
        elif score < 0.4:
            sentiment = "negative"
            label = "负面"
        else:
            sentiment = "neutral"
            label = "中性"
            
        return {
            "sentiment": sentiment,
            "score": round(score, 3),
            "label": label
        }
    except Exception:
        return {
            "sentiment": "neutral",
            "score": 0.5,
            "label": "中性"
        }


def batch_analyze(comments: list) -> list:
    """
    批量分析多条评论的情感
    
    Args:
        comments: 评论列表
        
    Returns:
        带情感分析的评论列表
    """
    results = []
    for comment in comments:
        content = comment.get("content", "")
        sentiment_info = analyze_sentiment(content)
        
        result = comment.copy()
        result["sentiment"] = sentiment_info["sentiment"]
        result["sentiment_score"] = sentiment_info["score"]
        result["sentiment_label"] = sentiment_info["label"]
        
        results.append(result)
    
    return results


def get_sentiment_distribution(comments: list) -> Dict[str, int]:
    """
    统计情感分布
    
    Args:
        comments: 评论列表（需包含 sentiment 字段）
        
    Returns:
        {
            "positive": 数量,
            "neutral": 数量,
            "negative": 数量
        }
    """
    distribution = {
        "positive": 0,
        "neutral": 0,
        "negative": 0
    }
    
    for comment in comments:
        sentiment = comment.get("sentiment", "neutral")
        if sentiment in distribution:
            distribution[sentiment] += 1
    
    return distribution
