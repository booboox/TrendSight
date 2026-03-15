# -*- coding: utf-8 -*-
# Copyright (c) 2025 relakkes@gmail.com
#
# This file is part of MediaCrawler project.
# Repository: https://github.com/NanmiCoder/MediaCrawler/blob/main/api/routers/progress.py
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
import re
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

from fastapi import APIRouter

from ..services import crawler_manager

router = APIRouter(prefix="/progress", tags=["progress"])

DATA_DIR = Path(__file__).parent.parent.parent / "data"


def get_platform_folder(platform: str) -> str:
    """Get platform folder name"""
    if not platform:
        return "douyin"
    
    mapping = {
        "xhs": "xiaohongshu",
        "dy": "douyin",
        "ks": "kuaishou",
        "bili": "bilibili",
        "wb": "weibo",
        "tieba": "tieba",
        "zhihu": "zhihu"
    }
    return mapping.get(platform.lower(), platform.lower())


def count_records_in_file(file_path: Path) -> int:
    """Count records in json/jsonl file"""
    count = 0
    try:
        if file_path.suffix == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    count = len(data)
                elif isinstance(data, dict):
                    count = 1
        elif file_path.suffix == ".jsonl":
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        count += 1
    except Exception:
        pass
    return count


def get_today_data_files(platform: str) -> Dict[str, Any]:
    """Get today's data files for a platform"""
    today = datetime.now().strftime("%Y-%m-%d")
    platform_folder = get_platform_folder(platform)
    
    platform_dir = DATA_DIR / platform_folder
    if not platform_dir.exists():
        return {"content_count": 0, "comment_count": 0, "files": []}
    
    content_count = 0
    comment_count = 0
    files = []
    
    for root, dirs, filenames in os.walk(platform_dir):
        root_path = Path(root)
        for filename in filenames:
            file_path = root_path / filename
            if file_path.suffix not in (".json", ".jsonl"):
                continue
            
            # Check if today's file
            if today not in filename:
                continue
            
            count = count_records_in_file(file_path)
            files.append({
                "name": filename,
                "count": count
            })
            
            if "content" in filename.lower() or "note" in filename.lower() or "video" in filename.lower():
                content_count += count
            elif "comment" in filename.lower():
                comment_count += count
    
    return {
        "content_count": content_count,
        "comment_count": comment_count,
        "files": files
    }


def parse_progress_from_logs(logs: list) -> Dict[str, Any]:
    """Parse progress information from logs"""
    platform = crawler_manager.current_config.platform.value if crawler_manager.current_config else "unknown"
    crawler_type = crawler_manager.current_config.crawler_type.value if crawler_manager.current_config else "unknown"
    
    content_aweme_ids = set()
    comment_ids = set()
    
    for log in logs:
        msg = log.get("message", "")
        
        # Match douyin aweme id pattern
        aweme_match = re.search(r"(?:aweme_id|note_id|video_id|content_id)[\"']?\s*[:：]\s*[\"']?(\d+)", msg, re.IGNORECASE)
        if aweme_match:
            content_aweme_ids.add(aweme_match.group(1))
        
        # Match comment id pattern
        comment_match = re.search(r"(?:comment_id|评论)[\"']?\s*[:：]\s*[\"']?(\d+)", msg, re.IGNORECASE)
        if comment_match:
            comment_ids.add(comment_match.group(1))
    
    return {
        "detected_content_count": len(content_aweme_ids),
        "detected_comment_count": len(comment_ids)
    }


@router.get("/stats")
async def get_progress_stats():
    """Get crawling progress statistics"""
    status = crawler_manager.get_status()
    platform = status.get("platform") or "dy"
    
    # Get today's data
    data_info = get_today_data_files(platform)
    
    # Get target counts from config - use default values
    target_notes = 15
    target_comments = 200
    
    # Calculate progress based on actual saved data
    current_content = data_info["content_count"]
    current_comments = data_info["comment_count"]
    
    # For detail mode, we have specific IDs to crawl
    if crawler_manager.current_config and crawler_manager.current_config.crawler_type.value == "detail":
        specified_ids = crawler_manager.current_config.specified_ids
        if specified_ids:
            id_list = [id.strip() for id in specified_ids.split(",") if id.strip()]
            target_notes = len(id_list)
    
    # Calculate percentages
    content_progress = min(100, int((current_content / target_notes * 100) if target_notes > 0 else 0))
    comment_progress = min(100, int((current_comments / target_comments * 100) if target_comments > 0 else 0))
    
    return {
        "status": status.get("status", "idle"),
        "platform": platform,
        "crawler_type": status.get("crawler_type", "unknown"),
        "started_at": status.get("started_at"),
        "target": {
            "notes": target_notes,
            "comments": target_comments
        },
        "current": {
            "notes": current_content,
            "comments": current_comments
        },
        "progress": {
            "notes": content_progress,
            "comments": comment_progress,
            "overall": min(100, (content_progress + comment_progress) // 2)
        },
        "data_files": data_info["files"]
    }
