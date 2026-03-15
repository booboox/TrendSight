# -*- coding: utf-8 -*-
"""
评论分类工具
使用大模型 API 对评论进行分类：痛点、需求、建议、夸赞
"""

import json
import os
import requests
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime

API_KEY = "sk-illwaryzggigthvtruvhbgkphfcklyhzyeurjnipqcwjuhff"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"

DATA_DIR = Path(__file__).parent.parent / "data"


def get_cache_file(platform: str) -> Path:
    """获取缓存文件路径"""
    cache_dir = DATA_DIR / platform / "cache"
    cache_dir.mkdir(exist_ok=True, parents=True)
    return cache_dir / "category_classification.json"


def load_cached_results(platform: str) -> Dict[str, Any]:
    """加载缓存的分类结果"""
    cache_file = get_cache_file(platform)
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cached_results(platform: str, results: Dict[str, Any]):
    """保存分类结果到缓存"""
    cache_file = get_cache_file(platform)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def classify_single_comment(comment: str) -> Dict[str, Any]:
    """使用大模型分类单条评论"""
    if not comment or not comment.strip():
        return {"category": "other", "category_name": "其他", "confidence": 0}
    
    prompt = f"""你是一个评论分类器。请判断下面评论属于哪个类别。

评论内容：{comment}

分类标准：
A=痛点：用户表达的困难、问题、不满、抱怨、负面情绪
B=需求：用户想要的功能、产品、服务、请求帮助
C=建议：用户提出的改进意见、想法、看法
D=夸赞：用户的赞美、认可、满意、感谢
E=其他：不属于上面任何类别

注意：大部分评论都是普通的聊天回复，如果没有明显特征，选择"其他"。
只有明确表达感谢、赞美、认可的才选D。
只有明确提出想要什么功能/产品/帮助的才选B。
只有明确表达不满、问题、困难的才选A。
只有明确提出改进意见的才选C。

直接输出一个字母（A、B、C、D 或 E），不要任何解释。"""

    payload = {
        "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 50,
        "temperature": 0.3
    }
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post(API_URL, json=payload, headers=headers, timeout=60)
        result = response.json()
        
        if "choices" in result and len(result["choices"]) > 0:
            content = result["choices"][0]["message"]["content"].strip()
            
            content_upper = content.upper()
            if "A" in content_upper:
                return {"category": "pain_point", "category_name": "痛点", "confidence": 0.6}
            elif "B" in content_upper:
                return {"category": "need", "category_name": "需求", "confidence": 0.6}
            elif "C" in content_upper:
                return {"category": "suggestion", "category_name": "建议", "confidence": 0.6}
            elif "D" in content_upper:
                return {"category": "praise", "category_name": "夸赞", "confidence": 0.6}
            else:
                return {"category": "other", "category_name": "其他", "confidence": 0.6}
                
    except Exception as e:
        print(f"API error: {e}")
    
    return {"category": "other", "category_name": "其他", "confidence": 0}


def batch_classify_comments(comments: List[str], force: bool = False, platform: str = "dy") -> List[Dict[str, Any]]:
    """批量分类评论，优先使用缓存"""
    
    # 检查缓存
    cache = load_cached_results(platform)
    if not force and cache.get("results"):
        print(f"使用缓存的分类结果，共 {len(cache['results'])} 条")
        return cache["results"]
    
    # 重新分类
    results = []
    for i, comment in enumerate(comments):
        result = classify_single_comment(comment)
        results.append(result)
        print(f"[{i+1}/{len(comments)}] {comment[:25]}... -> {result['category_name']}")
    
    # 保存缓存
    save_cached_results(platform, {
        "results": results,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(results)
    })
    print(f"分类完成，已保存到缓存")
    
    return results


def classify_comment_with_llm(comments: List[Dict], force: bool = False, platform: str = "dy") -> List[Dict]:
    """为评论列表添加分类结果"""
    contents = [c.get("content", "") for c in comments]
    categories = batch_classify_comments(contents, force=force, platform=platform)
    
    results = []
    for comment, cat in zip(comments, categories):
        result = comment.copy()
        result["category"] = cat["category"]
        result["category_name"] = cat["category_name"]
        result["category_confidence"] = cat["confidence"]
        results.append(result)
    
    return results


def get_category_distribution(comments: List[Dict]) -> Dict[str, int]:
    """统计分类分布"""
    distribution = {
        "pain_point": 0,
        "need": 0,
        "suggestion": 0,
        "praise": 0,
        "other": 0
    }
    
    for comment in comments:
        cat = comment.get("category", "other")
        if cat in distribution:
            distribution[cat] += 1
    
    return distribution


def get_classification_status(platform: str = "dy") -> Dict[str, Any]:
    """获取分类状态"""
    cache = load_cached_results(platform)
    if cache:
        return {
            "has_results": True,
            "total": cache.get("total", 0),
            "updated_at": cache.get("updated_at", "")
        }
    return {
        "has_results": False,
        "total": 0,
        "updated_at": ""
    }
