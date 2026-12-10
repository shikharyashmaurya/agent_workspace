import os
import sqlite3
import sqlite_vec
import sys
from langchain_core.tools import tool
from .base import logger, secure_path
from .vault_tools import ensure_vault_db_initialized, get_vault_connection

@tool
def ingest_document_to_vault(filename: str, category: str) -> str:
    """Parse a document (PDF, TXT, or MD) from the workspace or local file system, 
    split it into chunks, compute vector embeddings, and save it to the memory vault.
    
    Args:
        filename: The name of the file in workspace_files/ or its absolute path (e.g. 'report.pdf' or 'C:/docs/notes.txt').
        category: The category to file the document under (e.g. 'Project Documentation', 'Studies').
        
    Returns:
        A status message indicating success, number of chunks indexed, or an error.
    """
    logger.info(f"Ingesting document '{filename}' into memory vault under category '{category}'")
    ensure_vault_db_initialized()
    
    # 1. Resolve path securely or check absolute path
    if os.path.isabs(filename):
        full_path = filename
    else:
        full_path = secure_path(filename)
        
    if not os.path.exists(full_path):
        return f"Error: Document file '{filename}' does not exist at '{full_path}'."
        
    try:
        # 2. Extract text depending on file type
        ext = os.path.splitext(full_path)[1].lower()
        doc_text = ""
        
        if ext == '.pdf':
            from pypdf import PdfReader
            reader = PdfReader(full_path)
            pages_text = []
            for i, page in enumerate(reader.pages):
                txt = page.extract_text()
                if txt:
                    pages_text.append(f"[Page {i+1}]\n{txt}")
            doc_text = "\n\n".join(pages_text)
        elif ext in ['.txt', '.md', '.markdown', '.json', '.html']:
            with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                doc_text = f.read()
        else:
            return f"Error: Unsupported file extension '{ext}'. Only .pdf, .txt, .md, .markdown are supported."
            
        if not doc_text.strip():
            return f"Error: Document '{filename}' is empty or no text could be extracted."
            
        # 3. Chunk text (e.g., 800 characters chunks with 80 characters overlap)
        chunk_size = 800
        overlap = 80
        chunks = []
        
        text_len = len(doc_text)
        start = 0
        while start < text_len:
            end = start + chunk_size
            chunk = doc_text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += chunk_size - overlap
            
        if not chunks:
            return "Error: No chunks could be generated from document."
            
        # 4. Generate embeddings and insert into vault
        # Dynamically resolve get_embedding_model to support mock patching in tests
        tools_module = sys.modules[__package__]
        get_embedding_model_func = getattr(tools_module, "get_embedding_model")
        model = get_embedding_model_func()
        
        conn = get_vault_connection()
        cursor = conn.cursor()
        
        base_name = os.path.basename(full_path)
        
        chunks_inserted = 0
        for i, chunk_text in enumerate(chunks):
            topic = f"{base_name} - Part {i+1}"
            # Embed content
            text_to_embed = f"Topic: {topic}\nCategory: {category}\nContent: {chunk_text}"
            emb = model.encode(text_to_embed, show_progress_bar=False).tolist()
            
            # Save metadata
            cursor.execute(
                "INSERT INTO memory_vault (topic, category, content) VALUES (?, ?, ?)",
                (topic, category.strip(), chunk_text)
            )
            rowid = cursor.lastrowid
            
            # Save vector embedding
            cursor.execute(
                "INSERT INTO vec_memory_vault (rowid, embedding) VALUES (?, ?)",
                (rowid, sqlite_vec.serialize_float32(emb))
            )
            chunks_inserted += 1
            
        conn.commit()
        conn.close()
        
        return f"Successfully ingested document '{base_name}'. Split and indexed {chunks_inserted} chunks into the memory vault under category '{category}'."
        
    except Exception as e:
        logger.error(f"Error ingesting document '{filename}': {e}")
        return f"Error ingesting document '{filename}': {str(e)}"
