import os
import sys
import json
import asyncio
from datetime import datetime
from typing import Dict, Any, Optional

# Ensure parent directory is in path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from config import (
    logger,
    AI_NEWS_SCHEDULE_ENABLED,
    AI_NEWS_SCHEDULE_INTERVAL,
    AI_NEWS_SEARCH_TOPIC,
    AI_NEWS_DEDUP_DEPTH,
    AI_NEWS_SIMILARITY_THRESHOLD,
    AI_NEWS_CONFIG_PATH
)
from services.dedup_service import dedup_service
from tools.web_tools import web_search
from tools.instagram_tools import post_to_instagram
from key_manager import get_rotatable_llm
from langchain_core.messages import HumanMessage


class AINewsScheduler:
    """Asynchronous background task scheduler for periodic AI news Instagram posting.
    
    Reads and persists dynamic settings in workspace_files/webhook_config.json.
    """
    def __init__(self, config_path: str = AI_NEWS_CONFIG_PATH):
        self.config_path = config_path
        self._running: bool = False
        self._task: Optional[asyncio.Task] = None
        self._config: Dict[str, Any] = self.load_config()

    def load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file, falling back to config.py defaults."""
        defaults = {
            "enabled": AI_NEWS_SCHEDULE_ENABLED,
            "interval_seconds": AI_NEWS_SCHEDULE_INTERVAL,
            "search_topic": AI_NEWS_SEARCH_TOPIC,
            "dedup_depth": AI_NEWS_DEDUP_DEPTH,
            "similarity_threshold": AI_NEWS_SIMILARITY_THRESHOLD,
            "account_handle": "minebeautifuldreamworld",
            "last_run": None,
            "last_status": "initialized",
            "total_posts_created": 0,
            "run_initial_on_startup": True
        }


        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    defaults.update(saved)
            except Exception as e:
                logger.error(f"Error loading scheduler config from {self.config_path}: {e}")

        return defaults

    def save_config(self) -> None:
        """Persist current configuration dictionary to JSON file."""
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self._config, f, indent=2)
            logger.info(f"Saved scheduler config to {self.config_path}")
        except Exception as e:
            logger.error(f"Error saving scheduler config: {e}")

    def update_config(self, new_params: Dict[str, Any]) -> Dict[str, Any]:
        """Dynamically update scheduler settings at runtime."""
        for key, val in new_params.items():
            if val is not None and key in self._config:
                self._config[key] = val

        self.save_config()

        # If running and interval/enabled changed, restart task loop
        if self._running:
            self.stop()
            if self._config.get("enabled", True):
                self.start()

        return self._config

    def get_status(self) -> Dict[str, Any]:
        """Return comprehensive scheduler runtime status."""
        recent = dedup_service.get_recent_posts(limit=self._config.get("dedup_depth", 5))
        return {
            "running": self._running,
            "enabled": self._config.get("enabled", True),
            "interval_seconds": self._config.get("interval_seconds", 3600),
            "interval_minutes": self._config.get("interval_seconds", 3600) // 60,
            "search_topic": self._config.get("search_topic", ""),
            "dedup_depth": self._config.get("dedup_depth", 5),
            "similarity_threshold": self._config.get("similarity_threshold", 0.75),
            "account_handle": self._config.get("account_handle", "minebeautifuldreamworld"),
            "last_run": self._config.get("last_run"),
            "last_status": self._config.get("last_status"),
            "total_posts_created": self._config.get("total_posts_created", 0),
            "recent_posts_count": len(recent),
            "recent_posts": [
                {
                    "id": p["id"],
                    "topic": p["topic"],
                    "caption_preview": p["caption"][:100] + "...",
                    "posted_at": p["posted_at"]
                }
                for p in recent
            ]
        }

    def start(self) -> None:
        """Start the background posting task if enabled."""
        if self._running:
            logger.info("AI News Scheduler is already running.")
            return

        if not self._config.get("enabled", True):
            logger.info("AI News Scheduler is currently paused/disabled in configuration.")
            return

        self._running = True
        try:
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(self._run_loop())
            logger.info(f"Started AI News Scheduler loop (interval: {self._config.get('interval_seconds', 3600)}s).")
        except RuntimeError:
            logger.warning("No running asyncio event loop found to attach scheduler task.")

    def stop(self) -> None:
        """Stop the background scheduler task."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            self._task = None
            logger.info("Stopped AI News Scheduler loop.")

    async def _run_loop(self) -> None:
        """Periodic task loop executing every interval_seconds."""
        logger.info("AI News Scheduler task loop active.")
        
        # Execute an immediate initial post job on startup if enabled
        if self._config.get("run_initial_on_startup", True) and self._config.get("enabled", True):
            logger.info("Running initial AI news posting job on server startup...")
            try:
                await self.execute_job()
            except Exception as e:
                logger.error(f"Error during initial startup post job: {e}")

        while self._running:
            try:
                interval = self._config.get("interval_seconds", 3600)
                await asyncio.sleep(interval)
                if self._running and self._config.get("enabled", True):
                    await self.execute_job()
            except asyncio.CancelledError:
                logger.info("Scheduler task loop cancelled.")
                break
            except Exception as e:
                logger.error(f"Error in scheduler task loop: {e}")
                await asyncio.sleep(60)


    async def execute_job(self) -> Dict[str, Any]:
        """Execute the fetch news -> LLM synthesize with negative history -> vector search top 5 -> LLM evaluation -> max 5 retry pipeline."""
        base_topic = self._config.get("search_topic", "latest AI artificial intelligence news breakthroughs")
        account = self._config.get("account_handle", "minebeautifuldreamworld")

        logger.info(f"Executing scheduled AI news posting job for topic: '{base_topic}' (Max 5 attempts)")

        max_attempts = 5
        attempted_queries = []

        for attempt in range(1, max_attempts + 1):
            logger.info(f"--- AI News Generation Attempt {attempt}/{max_attempts} ---")
            try:
                # 1. Fetch content of last 5 posts for negative prompt context
                recent_posts = dedup_service.get_recent_posts(limit=5)
                past_posts_summary = ""
                if recent_posts:
                    past_posts_summary = "\n".join([
                        f"- Past Post #{idx+1} ({p['posted_at']}): Topic: {p['topic']} | Caption: {p['caption'][:150]}..."
                        for idx, p in enumerate(recent_posts)
                    ])
                else:
                    past_posts_summary = "None (No previous posts recorded yet)."

                # 2. Construct search query & perform web search
                search_query = base_topic
                if attempted_queries:
                    search_query += f" (avoid topics: {', '.join(attempted_queries[:3])})"

                logger.info(f"Searching web for: '{search_query}'")
                search_results = web_search.invoke({"query": search_query})

                # 3. Synthesize candidate news via LLM with past posts negative context
                gen_prompt = (
                    f"You are an expert AI & Tech Journalist.\n"
                    f"Search Query: '{search_query}'\n\n"
                    f"Web Search Results:\n"
                    f"{search_results[:3000]}\n\n"
                    f"PAST 5 PUBLISHED POSTS TO AVOID / DO NOT REPEAT:\n"
                    f"{past_posts_summary}\n\n"
                    f"Task: Write a compelling, fresh Instagram post about recent AI developments APART FROM the past 5 posts above.\n"
                    f"Include:\n"
                    f"- A bold headline\n"
                    f"- 3 clear bullet points of fresh news highlights\n"
                    f"- 4-5 relevant hashtags (#AI #Tech #Innovation #ArtificialIntelligence)\n"
                    f"Keep text clean, professional, and engaging."
                )

                llm = get_rotatable_llm()
                gen_res = await llm.ainvoke([HumanMessage(content=gen_prompt)])
                candidate_caption = gen_res.content if hasattr(gen_res, "content") else str(gen_res)

                # 4. Perform semantic search to fetch top 5 most similar past posts from database
                similar_posts = dedup_service.search_similar_posts(candidate_caption, limit=5)
                similar_summary = ""
                if similar_posts:
                    similar_summary = "\n".join([
                        f"Similar Past Post #{idx+1} (similarity score {p['similarity']:.2f}): Topic: {p['topic']} | Caption: {p['caption']}"
                        for idx, p in enumerate(similar_posts)
                    ])
                else:
                    similar_summary = "No similar past posts found."

                # 5. LLM Evaluator decides if content is unique or has new parts
                eval_prompt = (
                    f"You are a Content Uniqueness & Deduplication Evaluator.\n\n"
                    f"CANDIDATE POST:\n"
                    f"{candidate_caption}\n\n"
                    f"TOP 5 MOST SIMILAR PAST POSTS FROM DATABASE:\n"
                    f"{similar_summary}\n\n"
                    f"TASK:\n"
                    f"1. Evaluate if the CANDIDATE POST contains NEW or UNIQUE AI news/insights not covered in the past 5 posts.\n"
                    f"2. If ALL news points in the candidate post are completely identical/duplicate with past posts, set 'is_unique': false.\n"
                    f"3. If SOME or ALL parts contain NEW/UNIQUE information, set 'is_unique': true and refine 'final_caption' to focus on the unique news points.\n\n"
                    f"Respond strictly in valid JSON format:\n"
                    f"{{\n"
                    f'  "is_unique": true,\n'
                    f'  "reason": "Detailed explanation",\n'
                    f'  "final_caption": "Refined caption text with bold headline, bullets, and hashtags if is_unique is true, else null"\n'
                    f"}}"
                )

                eval_res = await llm.ainvoke([HumanMessage(content=eval_prompt)])
                eval_raw = eval_res.content if hasattr(eval_res, "content") else str(eval_res)

                # Parse JSON evaluation response
                is_unique = False
                reason = "Could not parse evaluation response"
                final_caption = candidate_caption

                try:
                    clean_json = eval_raw.strip()
                    if clean_json.startswith("```"):
                        lines = clean_json.split("\n")
                        clean_json = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
                    
                    eval_data = json.loads(clean_json)
                    is_unique = bool(eval_data.get("is_unique", False))
                    reason = str(eval_data.get("reason", ""))
                    if is_unique and eval_data.get("final_caption"):
                        final_caption = str(eval_data.get("final_caption"))
                except Exception as parse_err:
                    logger.warning(f"Error parsing LLM evaluation JSON: {parse_err}. Falling back to default uniqueness heuristic.")
                    top_sim = max([p["similarity"] for p in similar_posts], default=0.0)
                    is_unique = top_sim < 0.85
                    reason = f"Fallback heuristic check (max similarity {top_sim:.2f})"

                if is_unique:
                    logger.info(f"Attempt {attempt}/{max_attempts} PASSED uniqueness evaluation: {reason}")
                    
                    # Step 6: Post to Instagram
                    post_result = post_to_instagram.invoke({
                        "content": final_caption,
                        "topic": base_topic,
                        "username": account
                    })

                    # Step 7: Record to history database
                    post_id = dedup_service.record_post(topic=base_topic, caption=final_caption)

                    self._config["last_run"] = datetime.now().isoformat()
                    self._config["last_status"] = "success"
                    self._config["total_posts_created"] = self._config.get("total_posts_created", 0) + 1
                    self.save_config()

                    return {
                        "status": "success",
                        "attempts_used": attempt,
                        "post_id": post_id,
                        "topic": base_topic,
                        "caption": final_caption[:150] + "...",
                        "evaluation_reason": reason,
                        "details": post_result
                    }
                else:
                    logger.info(f"Attempt {attempt}/{max_attempts} REJECTED by evaluator: {reason}")
                    attempted_queries.append(f"Attempt_{attempt}_duplicate")

            except Exception as attempt_err:
                logger.error(f"Error in generation attempt {attempt}: {attempt_err}")

        fail_msg = f"Max retries ({max_attempts}) reached without finding unique AI news."
        logger.warning(fail_msg)
        self._config["last_run"] = datetime.now().isoformat()
        self._config["last_status"] = f"skipped: {fail_msg}"
        self.save_config()

        return {"status": "skipped", "reason": fail_msg, "attempts_used": max_attempts}


# Shared singleton instance

ai_news_scheduler = AINewsScheduler()
