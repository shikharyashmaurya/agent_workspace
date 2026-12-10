import os
import sys
import sqlite3
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional

# Ensure parent directory is in path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from config import logger, AI_NEWS_SIMILARITY_THRESHOLD, AI_NEWS_DEDUP_DEPTH
from tools.base import DB_PATH
from tools.vault_tools import get_embedding_model


class DeduplicationService:
    """Sliding window deduplication service for Instagram AI news posts.
    
    Stores post history in SQLite and checks candidate news against the N recent posts
    using sentence-transformer embedding cosine similarity.
    """
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Initialize the instagram_post_history table in chat_history.db."""
        conn = None
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS instagram_post_history (
                    id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    posted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    embedding BLOB
                )
            """)
            conn.commit()
        except Exception as e:
            logger.error(f"Error initializing instagram_post_history database: {e}")
        finally:
            if conn:
                conn.close()

    def get_recent_posts(self, limit: int = AI_NEWS_DEDUP_DEPTH) -> List[Dict[str, Any]]:
        """Retrieve the most recent N Instagram post entries from history."""
        conn = None
        posts = []
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, topic, caption, posted_at, embedding
                FROM instagram_post_history
                ORDER BY posted_at DESC
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            for r in rows:
                p_id, topic, caption, posted_at, emb_blob = r
                emb = None
                if emb_blob:
                    try:
                        emb = np.frombuffer(emb_blob, dtype=np.float32)
                    except Exception:
                        pass
                posts.append({
                    "id": p_id,
                    "topic": topic,
                    "caption": caption,
                    "posted_at": posted_at,
                    "embedding": emb
                })
        except Exception as e:
            logger.error(f"Error reading recent Instagram posts: {e}")
        finally:
            if conn:
                conn.close()
        return posts

    def search_similar_posts(self, candidate_text: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Perform semantic search against past posts and return the top K most similar items."""
        conn = None
        results = []
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, topic, caption, posted_at, embedding
                FROM instagram_post_history
                ORDER BY posted_at DESC
                LIMIT 100
            """)
            rows = cursor.fetchall()
            if not rows:
                return []

            model = get_embedding_model()
            cand_emb = np.array(model.encode(candidate_text, show_progress_bar=False), dtype=np.float32)
            cand_norm = np.linalg.norm(cand_emb)

            scored = []
            for r in rows:
                p_id, topic, caption, posted_at, emb_blob = r
                post_emb = None
                if emb_blob:
                    try:
                        post_emb = np.frombuffer(emb_blob, dtype=np.float32)
                    except Exception:
                        pass
                if post_emb is None:
                    post_emb = np.array(model.encode(f"{topic} {caption}", show_progress_bar=False), dtype=np.float32)

                post_norm = np.linalg.norm(post_emb)
                sim = 0.0
                if cand_norm > 0 and post_norm > 0:
                    sim = float(np.dot(cand_emb, post_emb) / (cand_norm * post_norm))

                scored.append({
                    "id": p_id,
                    "topic": topic,
                    "caption": caption,
                    "posted_at": posted_at,
                    "similarity": sim
                })

            scored.sort(key=lambda x: x["similarity"], reverse=True)
            results = scored[:limit]
        except Exception as e:
            logger.error(f"Error searching similar posts: {e}")
        finally:
            if conn:
                conn.close()

        return results

    def is_duplicate(
        self,
        candidate_text: str,
        threshold: float = AI_NEWS_SIMILARITY_THRESHOLD,
        limit: int = AI_NEWS_DEDUP_DEPTH
    ) -> Tuple[bool, Optional[str]]:
        """Legacy helper maintained for backward compatibility."""
        similar = self.search_similar_posts(candidate_text, limit=limit)
        for post in similar:
            if post["similarity"] >= threshold:
                reason = f"Duplicate detected! Similarity score {post['similarity']:.3f} >= threshold {threshold:.2f} compared to past post '{post['topic']}'"
                return True, reason
        return False, None


    def record_post(self, topic: str, caption: str, post_id: Optional[str] = None) -> str:
        """Log a newly published Instagram post into history with vector embedding."""
        if not post_id:
            import uuid
            post_id = f"ig_post_{int(datetime.now().timestamp())}_{uuid.uuid4().hex[:6]}"

        conn = None
        try:
            model = get_embedding_model()
            text_to_embed = f"{topic}\n{caption}"
            emb = np.array(model.encode(text_to_embed, show_progress_bar=False), dtype=np.float32)
            emb_blob = emb.tobytes()

            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO instagram_post_history (id, topic, caption, posted_at, embedding)
                VALUES (?, ?, ?, ?, ?)
            """, (post_id, topic.strip(), caption.strip(), datetime.now().isoformat(), emb_blob))
            conn.commit()
            logger.info(f"Recorded Instagram post '{post_id}' into history database.")
        except Exception as e:
            logger.error(f"Error recording post to history database: {e}")
        finally:
            if conn:
                conn.close()

        return post_id


# Shared singleton instance
dedup_service = DeduplicationService()
