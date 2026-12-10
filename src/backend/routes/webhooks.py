import os
import sys
from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

# Ensure agent/src directory is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(os.path.dirname(current_dir))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from config import logger
from services.scheduler import ai_news_scheduler
from services.dedup_service import dedup_service

router = APIRouter(prefix="/api/webhooks", tags=["webhooks"])



class WebhookConfigRequest(BaseModel):
    enabled: Optional[bool] = Field(None, description="Enable or pause automated background posting scheduler.")
    interval_seconds: Optional[int] = Field(None, description="Frequency interval in seconds between posts (minimum 60s).")
    search_topic: Optional[str] = Field(None, description="Search query/topic used by web_search to discover AI news.")
    dedup_depth: Optional[int] = Field(None, description="Number of recent posts to evaluate for deduplication.")
    similarity_threshold: Optional[float] = Field(None, description="Cosine similarity threshold (0.0 to 1.0) for deduplication rejection.")
    account_handle: Optional[str] = Field(None, description="Target Instagram account handle.")


@router.get("/status")
@router.get("/config")
def get_webhook_status():
    """Retrieve current AI News Webhook scheduler configuration and execution status."""
    try:
        return ai_news_scheduler.get_status()
    except Exception as e:
        logger.exception("Error reading webhook status")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/config")
def update_webhook_config(request: WebhookConfigRequest):
    """Dynamically update AI News Webhook posting interval, search topic, or enabled status at runtime."""
    try:
        new_params = request.dict(exclude_unset=True)
        if "interval_seconds" in new_params and new_params["interval_seconds"] is not None:
            if new_params["interval_seconds"] < 60:
                raise HTTPException(status_code=400, detail="interval_seconds must be at least 60 seconds.")

        updated_config = ai_news_scheduler.update_config(new_params)
        return {
            "status": "success",
            "message": "Webhook scheduler settings updated successfully.",
            "config": ai_news_scheduler.get_status()
        }
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        logger.exception("Error updating webhook config")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/trigger-ai-news")
async def trigger_ai_news_post():
    """Manually trigger an immediate AI news search, deduplication check, and Instagram post."""
    try:
        result = await ai_news_scheduler.execute_job()
        return {
            "message": "AI News posting job executed successfully.",
            "result": result
        }
    except Exception as e:
        logger.exception("Error triggering AI news post")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history")
def get_post_history(limit: int = 10):
    """Retrieve history of posted Instagram items."""
    try:
        posts = dedup_service.get_recent_posts(limit=limit)
        return {
            "count": len(posts),
            "posts": [
                {
                    "id": p["id"],
                    "topic": p["topic"],
                    "caption": p["caption"],
                    "posted_at": p["posted_at"]
                }
                for p in posts
            ]
        }
    except Exception as e:
        logger.exception("Error fetching post history")
        raise HTTPException(status_code=500, detail=str(e))
