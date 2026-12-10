import os
import sqlite3
import sqlite_vec
import sys
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from .base import logger, BASE_DIR
from . import base

_EMBEDDING_MODEL = None

def get_embedding_model():
    """Lazily downloads, caches, and returns the sentence-transformers model.
    The model is saved in the parent folder (exp) as requested by the user.
    """
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        import contextlib
        parent_dir = os.path.dirname(BASE_DIR)
        model_dir = os.path.join(parent_dir, "all-MiniLM-L6-v2")
        if not os.path.exists(model_dir):
            logger.info(f"Model not found at '{model_dir}'. Downloading sentence-transformers/all-MiniLM-L6-v2 from Hugging Face...")
            with open(os.devnull, "w") as fnull:
                with contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
                    from huggingface_hub import snapshot_download
                    snapshot_download(
                        repo_id="sentence-transformers/all-MiniLM-L6-v2",
                        local_dir=model_dir,
                        local_dir_use_symlinks=False
                    )
        logger.info(f"Loading embedding model from '{model_dir}'...")
        with open(os.devnull, "w") as fnull:
            with contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
                from sentence_transformers import SentenceTransformer
                _EMBEDDING_MODEL = SentenceTransformer(model_dir)
    return _EMBEDDING_MODEL

def get_vault_connection():
    """Creates a SQLite connection and loads the sqlite_vec extension."""
    conn = sqlite3.connect(base.DB_PATH)
    conn.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn

def init_vault_db():
    conn = None
    try:
        conn = get_vault_connection()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_vault (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Check if the table uses cosine distance metric. If not, drop and recreate it.
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='vec_memory_vault'")
        sql_row = cursor.fetchone()
        if sql_row and "distance_metric=cosine" not in sql_row[0]:
            logger.info("Rebuilding vec_memory_vault to use cosine distance metric...")
            cursor.execute("DROP TABLE IF EXISTS vec_memory_vault")
            conn.commit()

        # Create virtual table for vector search
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_memory_vault USING vec0(
                rowid INTEGER PRIMARY KEY,
                embedding float[384] distance_metric=cosine
            )
        """)
        conn.commit()
        
        # Check if there are any existing rows in memory_vault that aren't in vec_memory_vault
        cursor.execute("""
            SELECT id, topic, category, content FROM memory_vault
            WHERE id NOT IN (SELECT rowid FROM vec_memory_vault)
        """)
        missing_rows = cursor.fetchall()
        if missing_rows:
            logger.info(f"Found {len(missing_rows)} memory vault entries missing embeddings. Generating embeddings...")
            
            # Dynamically resolve get_embedding_model to support mock patching in tests
            tools_module = sys.modules[__package__]
            get_embedding_model_func = getattr(tools_module, "get_embedding_model")
            model = get_embedding_model_func()
            
            for r_id, topic, category, content in missing_rows:
                text_to_embed = f"Topic: {topic}\nCategory: {category}\nContent: {content}"
                emb = model.encode(text_to_embed, show_progress_bar=False).tolist()
                cursor.execute(
                    "INSERT INTO vec_memory_vault (rowid, embedding) VALUES (?, ?)",
                    (r_id, sqlite_vec.serialize_float32(emb))
                )
            conn.commit()
            logger.info("Successfully backfilled embeddings for existing memory vault entries.")
            
    except Exception as e:
        logger.error(f"Error initializing memory vault database: {e}")
    finally:
        if conn:
            conn.close()

_VAULT_DB_INITIALIZED = False

def ensure_vault_db_initialized():
    """Lazily initializes the memory vault database table and structure once."""
    global _VAULT_DB_INITIALIZED
    if not _VAULT_DB_INITIALIZED:
        init_vault_db()
        _VAULT_DB_INITIALIZED = True

@tool
def save_to_memory_vault(topic: str, category: str, content: str) -> str:
    """Save structured information, summaries, or Q&A concepts to the memory vault.
    
    The content should be nicely structured (e.g. Q&A pairs, bullet points, code examples) 
    using Markdown before saving.
    
    Args:
        topic: The specific subject or question (e.g. 'Python decorators').
        category: The general category (e.g. 'Programming', 'Science', 'General').
        content: The detailed structured content or summary.
        
        
    Returns:
        A success message with the topic and category.
    """
    logger.info(f"Saving concept to vault: Topic: '{topic}', Category: '{category}'")
    ensure_vault_db_initialized()
    conn = None
    try:
        conn = get_vault_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO memory_vault (topic, category, content) VALUES (?, ?, ?)",
            (topic.strip(), category.strip(), content.strip())
        )
        rowid = cursor.lastrowid
        
        # Compute and insert embedding
        text_to_embed = f"Topic: {topic.strip()}\nCategory: {category.strip()}\nContent: {content.strip()}"
        
        # Dynamically resolve get_embedding_model to support mock patching in tests
        tools_module = sys.modules[__package__]
        get_embedding_model_func = getattr(tools_module, "get_embedding_model")
        model = get_embedding_model_func()
        
        emb = model.encode(text_to_embed, show_progress_bar=False).tolist()
        
        # Connect to vec db using unified function and insert
        cursor.execute(
            "INSERT INTO vec_memory_vault (rowid, embedding) VALUES (?, ?)",
            (rowid, sqlite_vec.serialize_float32(emb))
        )
        
        conn.commit()
        return f"Successfully saved concept to your memory vault under Topic: '{topic}' and Category: '{category}'."
    except Exception as e:
        logger.error(f"Save memory vault error: {e}")
        return f"Error saving to memory vault: {e}"
    finally:
        if conn:
            conn.close()

class QueryMemoryVaultArgs(BaseModel):
    query: str = Field(
        description="The keyword search term to query topics or contents. MUST be a string. If not searching, use empty string ''."
    )
    category: str = Field(
        description="Filter entries by specific category. MUST be a string. If not filtering, use empty string ''."
    )
    random_select: str = Field(
        default="false",
        description="Whether to pick a random entry. MUST be 'true' or 'false' (case-insensitive)."
    )

@tool(args_schema=QueryMemoryVaultArgs)
def query_memory_vault(query: str, category: str, random_select: str = "false") -> str:
    """Query and search the memory vault for saved cards, concepts, summaries, or Q&As.
    
    You can query by keyword, category, or retrieve a random concept for revision.
    If multiple entries match, a list of matching entries will be returned for user selection.
    
    Args:
        query: The keyword search term to query topics or contents. MUST be a string. If not searching, use empty string "".
        category: Filter entries by specific category. MUST be a string. If not filtering, use empty string "".
        random_select: If True, retrieves exactly one random entry from matches (or all entries if no filters) (optional).
        
    Returns:
        A formatted list of matching topics, content details, or a disambiguation message.
    """
    logger.info(f"Querying memory vault. Query: '{query}', Category: '{category}', Random Select: {random_select}")
    ensure_vault_db_initialized()
    
    # Parse random_select string to boolean
    is_random = False
    if isinstance(random_select, bool):
        is_random = random_select
    elif isinstance(random_select, str):
        is_random = random_select.lower() == "true"
        
    conn = None
    try:
        conn = get_vault_connection()
        cursor = conn.cursor()
        
        if query:
            # Dynamically resolve get_embedding_model to support mock patching in tests
            tools_module = sys.modules[__package__]
            get_embedding_model_func = getattr(tools_module, "get_embedding_model")
            model = get_embedding_model_func()
            
            emb = model.encode(query.strip(), show_progress_bar=False).tolist()
            serialized_emb = sqlite_vec.serialize_float32(emb)
            
            if category:
                sql = """
                    WITH knn AS (
                        SELECT rowid, distance
                        FROM vec_memory_vault
                        WHERE embedding MATCH ?
                        ORDER BY distance
                        LIMIT 10
                    )
                    SELECT 
                        knn.rowid, 
                        knn.distance,
                        m.topic, 
                        m.category, 
                        m.content 
                    FROM knn
                    JOIN memory_vault m ON knn.rowid = m.id
                    WHERE m.category LIKE ?
                """
                params = [serialized_emb, f"%{category.strip()}%"]
            else:
                sql = """
                    WITH knn AS (
                        SELECT rowid, distance
                        FROM vec_memory_vault
                        WHERE embedding MATCH ?
                        ORDER BY distance
                        LIMIT 10
                    )
                    SELECT 
                        knn.rowid, 
                        knn.distance,
                        m.topic, 
                        m.category, 
                        m.content 
                    FROM knn
                    JOIN memory_vault m ON knn.rowid = m.id
                """
                params = [serialized_emb]
                
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            
            # Filter results by similarity threshold (Cosine distance < 0.55)
            filtered_rows = []
            for row in rows:
                r_id, dist, r_topic, r_cat, r_content = row
                if dist < 0.55:
                    filtered_rows.append((r_id, r_topic, r_cat, r_content))
            
            rows = filtered_rows
            
            # If we did vector search and random_select is requested, shuffle the retrieved semantic matches
            if is_random and rows:
                import random
                random.shuffle(rows)
                
        else:
            # Fallback to standard keyword/metadata database filtering
            sql = "SELECT id, topic, category, content FROM memory_vault WHERE 1=1"
            params = []
            
            if category:
                sql += " AND category LIKE ?"
                params.append(f"%{category.strip()}%")
                
            if is_random:
                sql += " ORDER BY RANDOM()"
                
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            # map back to uniform tuple format (id, topic, category, content)
            rows = [(r[0], r[1], r[2], r[3]) for r in rows]
            
        if not rows:
            return "No matching memory vault entries found."
            
        if is_random:
            # Return the first random match
            row = rows[0]
            return f"--- Random Concept from Memory Vault ---\nID: {row[0]}\nTopic: {row[1]}\nCategory: {row[2]}\nContent:\n{row[3]}"
            
        if len(rows) == 1:
            row = rows[0]
            return f"Found 1 entry in Memory Vault:\nID: {row[0]}\nTopic: {row[1]}\nCategory: {row[2]}\nContent:\n{row[3]}"
            
        # Multiple matches — return disambiguation report
        response = [f"Found {len(rows)} matching entries in the Memory Vault. Please ask the user to choose one by name, index, or request to choose randomly:"]
        for row in rows:
            response.append(f"- [{row[0]}] Topic: '{row[1]}' (Category: {row[2]})")
        return "\n".join(response)
        
    except Exception as e:
        logger.error(f"Query memory vault error: {e}")
        return f"Error querying memory vault: {e}"
    finally:
        if conn:
            conn.close()
