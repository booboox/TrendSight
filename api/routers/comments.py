# -*- coding: utf-8 -*-
# Copyright (c) 2025 relakkes@gmail.com
#
# This file is part of MediaCrawler project.
# Repository: https://github.com/NanmiCoder/MediaCrawler/blob/main/api/routers/comments.py
# GitHub: https://github.com/NanmiCoder
# Licensed under NON-COMMERCIAL LEARNING LICENSE 1.1
#

# 声明：本代码仅供学习和研究目的使用。使用者应遵守以下原则：
# 1. 不得用于任何商业用途。
# 2. 使用时应遵守目标平台的使用条款和robots.txt规则。
# 3. 不得进行大规模爬取或对平台造成运营干扰。
# 4. 应合理控制请求频率，避免给目标平台带来不必要的负担。
# 5. 不得用于任何非法或不当的用途。
#
# 详细许可条款请参阅项目根目录下的LICENSE文件。
# 使用本代码即表示您同意遵守上述原则和LICENSE中的所有条款。

import os
import json
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from fastapi import APIRouter, Query, HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tools.sentiment import batch_analyze, get_sentiment_distribution
from tools.text_classifier import classify_comment_with_llm, get_category_distribution, get_classification_status

router = APIRouter(prefix="/comments", tags=["comments"])

DATA_DIR = Path(__file__).parent.parent.parent / "data"


PLATFORM_FOLDER_MAP = {
    "xhs": "xiaohongshu",
    "dy": "douyin",
    "ks": "kuaishou",
    "bili": "bilibili",
    "wb": "weibo",
    "tieba": "tieba",
    "zhihu": "zhihu"
}

PLATFORM_NAME_MAP = {
    "xhs": "小红书",
    "dy": "抖音",
    "ks": "快手",
    "bili": "B站",
    "wb": "微博",
    "tieba": "贴吧",
    "zhihu": "知乎"
}


def find_comment_files(platform: str = "dy") -> List[Path]:
    """Find all comment data files for a platform"""
    platform_folder = PLATFORM_FOLDER_MAP.get(platform, platform)
    platform_dir = DATA_DIR / platform_folder
    
    if not platform_dir.exists():
        return []
    
    comment_files = []
    for root, dirs, filenames in os.walk(platform_dir):
        root_path = Path(root)
        for filename in filenames:
            file_path = root_path / filename
            if "comment" in filename.lower() and file_path.suffix in (".json", ".jsonl"):
                comment_files.append(file_path)
    
    comment_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return comment_files


def load_comments_from_file(file_path: Path) -> List[Dict[str, Any]]:
    """Load comments from a single file"""
    comments = []
    try:
        if file_path.suffix == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    comments = data
                elif isinstance(data, dict):
                    comments = [data]
        elif file_path.suffix == ".jsonl":
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            comments.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
    except Exception:
        pass
    return comments


def filter_comments(comments: List[Dict[str, Any]], search: str = "", 
                   ip_location: str = "", min_likes: int = 0) -> List[Dict[str, Any]]:
    """Filter comments by search text, IP location, and minimum likes"""
    filtered = []
    
    for comment in comments:
        if search and search.lower() not in comment.get("content", "").lower():
            continue
        
        if ip_location and ip_location != "全部" and comment.get("ip_location", "") != ip_location:
            continue
        
        if min_likes > 0 and comment.get("like_count", 0) < min_likes:
            continue
        
        filtered.append(comment)
    
    return filtered


def format_comment(comment: Dict[str, Any]) -> Dict[str, Any]:
    """Format comment for frontend display"""
    create_time = comment.get("create_time", 0)
    if isinstance(create_time, str):
        try:
            create_time = int(create_time)
        except (ValueError, TypeError):
            create_time = 0
    
    sub_comment_count = comment.get("sub_comment_count", "0")
    if isinstance(sub_comment_count, str):
        try:
            sub_comment_count = int(sub_comment_count)
        except (ValueError, TypeError):
            sub_comment_count = 0
    
    return {
        "comment_id": comment.get("comment_id", ""),
        "content": comment.get("content", ""),
        "nickname": comment.get("nickname", "未知用户"),
        "avatar": comment.get("avatar", ""),
        "ip_location": comment.get("ip_location", "未知"),
        "like_count": comment.get("like_count", 0),
        "create_time": datetime.fromtimestamp(create_time).strftime("%Y-%m-%d %H:%M") if create_time else "",
        "sub_comment_count": sub_comment_count,
        "pictures": comment.get("pictures", "")
    }


@router.get("/list")
async def get_comments_list(
    platform: str = Query("dy", description="Platform: dy, xhs, ks, bili, wb, tieba, zhihu"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    search: str = Query("", description="Search keyword in comment content"),
    ip_location: str = Query("", description="Filter by IP location"),
    min_likes: int = Query(0, ge=0, description="Minimum likes"),
    content_id: str = Query("", description="Filter by content/video ID")
):
    """Get paginated comment list with filters"""
    comment_files = find_comment_files(platform)
    
    if not comment_files:
        return {
            "total": 0,
            "page": page,
            "page_size": page_size,
            "comments": []
        }
    
    all_comments = []
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        all_comments.extend(comments)
    
    if content_id:
        all_comments = [c for c in all_comments if str(c.get("aweme_id", "")) == content_id]
    
    filtered = filter_comments(all_comments, search, ip_location, min_likes)
    
    total = len(filtered)
    start = (page - 1) * page_size
    end = start + page_size
    page_comments = filtered[start:end]
    
    return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size,
            "comments": [format_comment(c) for c in page_comments]
        }


@router.get("/replies")
async def get_comment_replies(
    platform: str = Query("dy", description="Platform"),
    parent_comment_id: str = Query(..., description="Parent comment ID")
):
    """Get replies for a specific comment"""
    comment_files = find_comment_files(platform)
    
    replies = []
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        for comment in comments:
            if str(comment.get("parent_comment_id", "")) == parent_comment_id:
                replies.append(format_comment(comment))
    
    return {"replies": replies}


@router.get("/stats")
async def get_comments_stats(
    platform: str = Query("dy", description="Platform")
):
    """Get comment statistics"""
    comment_files = find_comment_files(platform)
    
    all_comments = []
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        all_comments.extend(comments)
    
    ip_locations = {}
    total_likes = 0
    hourly_dist = {}
    daily_dist = {}
    
    for comment in all_comments:
        ip = comment.get("ip_location", "未知")
        ip_locations[ip] = ip_locations.get(ip, 0) + 1
        total_likes += comment.get("like_count", 0)
        
        create_time = comment.get("create_time", 0)
        if isinstance(create_time, str):
            try:
                create_time = int(create_time)
            except (ValueError, TypeError):
                create_time = 0
        
        if create_time > 0:
            try:
                dt = datetime.fromtimestamp(create_time)
                hour_key = dt.strftime("%H:00")
                daily_key = dt.strftime("%Y-%m-%d")
                
                hourly_dist[hour_key] = hourly_dist.get(hour_key, 0) + 1
                daily_dist[daily_key] = daily_dist.get(daily_key, 0) + 1
            except Exception:
                pass
    
    top_ips = sorted(ip_locations.items(), key=lambda x: x[1], reverse=True)[:10]
    
    sorted_hourly = sorted(hourly_dist.items())
    full_hourly = []
    for h in range(24):
        hour_key = f"{h:02d}:00"
        count = dict(sorted_hourly).get(hour_key, 0)
        full_hourly.append({"hour": hour_key, "count": count})
    
    sorted_daily = sorted(daily_dist.items())[:30]
    
    return {
        "total_comments": len(all_comments),
        "unique_users": len(set(c.get("user_id", "") for c in all_comments)),
        "total_likes": total_likes,
        "ip_distribution": [{"location": k, "count": v} for k, v in top_ips],
        "hourly_distribution": full_hourly,
        "daily_distribution": [{"date": k, "count": v} for k, v in sorted_daily]
    }


@router.get("/sentiment")
async def get_sentiment_stats(
    platform: str = Query("dy", description="Platform")
):
    """Get sentiment analysis statistics"""
    comment_files = find_comment_files(platform)
    
    all_comments = []
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        all_comments.extend(comments)
    
    analyzed = batch_analyze(all_comments)
    distribution = get_sentiment_distribution(analyzed)
    
    total = len(analyzed)
    positive_pct = round(distribution["positive"] / total * 100, 1) if total > 0 else 0
    neutral_pct = round(distribution["neutral"] / total * 100, 1) if total > 0 else 0
    negative_pct = round(distribution["negative"] / total * 100, 1) if total > 0 else 0
    
    return {
        "total": total,
        "distribution": distribution,
        "percentages": {
            "positive": positive_pct,
            "neutral": neutral_pct,
            "negative": negative_pct
        }
    }


@router.get("/sentiment/analyze")
async def analyze_comments_sentiment(
    platform: str = Query("dy", description="Platform"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    search: str = Query("", description="Search keyword"),
    ip_location: str = Query("", description="Filter by IP location"),
    min_likes: int = Query(0, ge=0, description="Minimum likes"),
    content_id: str = Query("", description="Filter by content ID"),
    sentiment: str = Query("", description="Filter by sentiment: positive, neutral, negative")
):
    """Get comments with sentiment analysis"""
    comment_files = find_comment_files(platform)
    
    all_comments = []
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        all_comments.extend(comments)
    
    if content_id:
        all_comments = [c for c in all_comments if str(c.get("aweme_id", "")) == content_id]
    
    all_comments = filter_comments(all_comments, search, ip_location, min_likes)
    
    analyzed = batch_analyze(all_comments)
    
    if sentiment:
        analyzed = [c for c in analyzed if c.get("sentiment") == sentiment]
    
    total = len(analyzed)
    start = (page - 1) * page_size
    end = start + page_size
    
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "comments": analyzed[start:end]
    }


@router.get("/category/stats")
async def get_category_stats(
    platform: str = Query("dy", description="Platform")
):
    """Get comment category statistics using LLM"""
    status = get_classification_status(platform)
    
    if not status["has_results"]:
        return {
            "total": 0,
            "distribution": {"pain_point": 0, "need": 0, "suggestion": 0, "praise": 0, "other": 0},
            "status": "not_analyzed",
            "message": "点击上方'开始AI分析'按钮开始分类"
        }
    
    cache = load_cached_results(platform)
    if cache and "results" in cache:
        distribution = get_category_distribution(cache["results"])
        return {
            "total": status["total"],
            "distribution": distribution,
            "status": "cached",
            "updated_at": status["updated_at"]
        }
    
    return {
        "total": 0,
        "distribution": {"pain_point": 0, "need": 0, "suggestion": 0, "praise": 0, "other": 0},
        "status": "not_analyzed"
    }


@router.post("/category/analyze")
async def start_category_analysis(
    platform: str = Query("dy", description="Platform")
):
    """开始AI分析评论分类"""
    comment_files = find_comment_files(platform)
    
    all_comments = []
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        all_comments.extend(comments)
    
    analyzed = classify_comment_with_llm(all_comments[:100], force=True, platform=platform)
    distribution = get_category_distribution(analyzed)
    
    return {
        "total": len(analyzed),
        "distribution": distribution,
        "status": "analyzed",
        "message": f"分析完成！共 {len(analyzed)} 条评论"
    }


def load_cached_results(platform: str):
    """Load cached classification results"""
    from tools.text_classifier import load_cached_results as _load
    return _load(platform)


@router.get("/category/analyze")
async def analyze_comments_category(
    platform: str = Query("dy", description="Platform"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    category: str = Query("", description="Filter by category: pain_point, need, suggestion, praise, other")
):
    """Get comments with LLM category classification"""
    comment_files = find_comment_files(platform)
    
    all_comments = []
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        all_comments.extend(comments)
    
    all_comments = all_comments[:100]
    analyzed = classify_comment_with_llm(all_comments)
    
    if category:
        analyzed = [c for c in analyzed if c.get("category") == category]
    
    total = len(analyzed)
    start = (page - 1) * page_size
    end = start + page_size
    
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "comments": analyzed[start:end]
    }


@router.get("/platforms")
async def get_platforms():
    """Get available platforms"""
    platforms = []
    for key, name in PLATFORM_NAME_MAP.items():
        folder = PLATFORM_FOLDER_MAP[key]
        has_data = (DATA_DIR / folder).exists()
        platforms.append({
            "value": key,
            "label": name,
            "has_data": has_data
        })
    return {"platforms": platforms}


def find_content_files(platform: str = "dy") -> List[Path]:
    """Find all content data files for a platform"""
    platform_folder = PLATFORM_FOLDER_MAP.get(platform, platform)
    platform_dir = DATA_DIR / platform_folder
    
    if not platform_dir.exists():
        return []
    
    content_files = []
    for root, dirs, filenames in os.walk(platform_dir):
        root_path = Path(root)
        for filename in filenames:
            file_path = root_path / filename
            if ("content" in filename.lower() or "note" in filename.lower() or "video" in filename.lower()) \
               and file_path.suffix in (".json", ".jsonl"):
                content_files.append(file_path)
    
    content_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return content_files


def load_contents_from_file(file_path: Path) -> List[Dict[str, Any]]:
    """Load contents from a single file"""
    contents = []
    try:
        if file_path.suffix == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    contents = data
                elif isinstance(data, dict):
                    contents = [data]
        elif file_path.suffix == ".jsonl":
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            contents.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
    except Exception:
        pass
    return contents


def get_content_id_field(platform: str) -> str:
    """Get the content ID field name for a platform"""
    mapping = {
        "dy": "aweme_id",
        "xhs": "note_id",
        "ks": "video_id",
        "bili": "aid",
        "wb": "id",
        "tieba": "post_id",
        "zhihu": "answer_id"
    }
    return mapping.get(platform, "id")


def get_content_title_field(platform: str) -> str:
    """Get the content title field name for a platform"""
    mapping = {
        "dy": "title",
        "xhs": "title",
        "ks": "caption",
        "bili": "title",
        "wb": "content",
        "tieba": "title",
        "zhihu": "content"
    }
    return mapping.get(platform, "title")


@router.get("/contents")
async def get_contents_list(
    platform: str = Query("dy", description="Platform")
):
    """Get list of contents/videos with comment counts"""
    content_files = find_content_files(platform)
    
    if not content_files:
        return {"contents": []}
    
    id_field = get_content_id_field(platform)
    title_field = get_content_title_field(platform)
    
    contents = []
    for file_path in content_files[:3]:
        items = load_contents_from_file(file_path)
        for item in items:
            content_id = item.get(id_field)
            if not content_id:
                continue
            
            title = item.get(title_field, "")[:100]
            contents.append({
                "content_id": str(content_id),
                "title": title,
                "platform": platform
            })
    
    comment_files = find_comment_files(platform)
    content_ids = {c["content_id"] for c in contents}
    
    comment_counts = {}
    for file_path in comment_files[:5]:
        comments = load_comments_from_file(file_path)
        for comment in comments:
            aweme_id = comment.get("aweme_id")
            if aweme_id:
                comment_counts[str(aweme_id)] = comment_counts.get(str(aweme_id), 0) + 1
    
    for content in contents:
        cid = content["content_id"]
        content["comment_count"] = comment_counts.get(cid, 0)
    
    contents.sort(key=lambda x: x["comment_count"], reverse=True)
    
    return {"contents": contents[:50]}
