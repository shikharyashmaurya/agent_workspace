import os
import zipfile
import io
from typing import List
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from key_manager import key_manager
from config import GRAPH_OUTPUT_PATH, logger
import tools

router = APIRouter(prefix="/api", tags=["health"])

@router.get("/keys")
def get_keys_status():
    """Retrieve the API key rotation status and report."""
    try:
        report = key_manager.get_status_report()
        keys_list = []
        for k in key_manager.keys:
            rem_sec = k.get_time_until_reset(key_manager.cooldown_seconds)
            keys_list.append({
                "name": k.name,
                "provider": k.provider,
                "status": k.status,
                "cooldown_remaining_sec": rem_sec
            })
        return {"report": report, "keys": keys_list}
    except Exception as e:
        logger.exception("Error listing keys status")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/files")
def list_workspace_files():
    """List all files available in the workspace files directory."""
    try:
        if not os.path.exists(tools.WORKSPACE_DIR):
            os.makedirs(tools.WORKSPACE_DIR, exist_ok=True)
        file_list = []
        for root, dirs, files in os.walk(tools.WORKSPACE_DIR):
            for f in files:
                rel_path = os.path.relpath(os.path.join(root, f), tools.WORKSPACE_DIR)
                file_list.append(rel_path)
        return {"files": sorted(file_list)}
    except Exception as e:
        logger.exception("Error listing workspace files")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/files/upload")
async def upload_workspace_files(
    files: List[UploadFile] = File(...),
    extract_zip: bool = Form(True)
):
    """Upload one or more files/folders (.zip) directly into workspace_files."""
    try:
        if not os.path.exists(tools.WORKSPACE_DIR):
            os.makedirs(tools.WORKSPACE_DIR, exist_ok=True)
            
        saved_files = []
        for file in files:
            filename = os.path.basename(file.filename)
            if not filename:
                continue
                
            contents = await file.read()
            
            # Check if file is a zip archive and extract_zip is enabled
            if extract_zip and filename.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(io.BytesIO(contents)) as zip_ref:
                        for member in zip_ref.infolist():
                            # Prevent zip slip path traversal
                            extracted_path = os.path.abspath(os.path.join(tools.WORKSPACE_DIR, member.filename))
                            if not extracted_path.startswith(os.path.abspath(tools.WORKSPACE_DIR)):
                                continue
                            if member.is_dir():
                                os.makedirs(extracted_path, exist_ok=True)
                            else:
                                os.makedirs(os.path.dirname(extracted_path), exist_ok=True)
                                with zip_ref.open(member) as source, open(extracted_path, "wb") as target:
                                    target.write(source.read())
                                saved_files.append(member.filename)
                except Exception as zip_err:
                    logger.warning(f"Failed to unzip {filename}, saving as raw file: {zip_err}")
                    target_path = os.path.join(tools.WORKSPACE_DIR, filename)
                    with open(target_path, "wb") as f:
                        f.write(contents)
                    saved_files.append(filename)
            else:
                target_path = os.path.join(tools.WORKSPACE_DIR, filename)
                with open(target_path, "wb") as f:
                    f.write(contents)
                saved_files.append(filename)
                
        return {"status": "success", "message": f"Successfully uploaded {len(saved_files)} file(s).", "files": saved_files}
    except Exception as e:
        logger.exception("Error uploading workspace files")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/files/{filename:path}")
def download_workspace_file(filename: str):
    """Retrieve / download a file from the workspace directory."""
    try:
        # Prevent directory traversal
        safe_path = os.path.abspath(os.path.join(tools.WORKSPACE_DIR, filename))
        if not safe_path.startswith(os.path.abspath(tools.WORKSPACE_DIR)):
            raise HTTPException(status_code=400, detail="Invalid workspace filename path traversal attempt.")
            
        if not os.path.exists(safe_path):
            raise HTTPException(status_code=404, detail="Workspace file does not exist.")
            
        ext = os.path.splitext(filename)[1].lower()
        mime_map = {
            ".csv": "text/csv; charset=utf-8",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".md": "text/markdown; charset=utf-8",
            ".txt": "text/plain; charset=utf-8",
            ".html": "text/html; charset=utf-8",
            ".json": "application/json; charset=utf-8"
        }
        media_type = mime_map.get(ext, "text/plain; charset=utf-8")
        return FileResponse(safe_path, media_type=media_type, content_disposition_type="inline")
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        logger.exception(f"Error serving file {filename}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/graph")
def get_graph_image():
    """Serve the compiled agent workflow graph visualization image."""
    try:
        if not os.path.exists(GRAPH_OUTPUT_PATH):
            raise HTTPException(status_code=404, detail="Graph visualization image not generated.")
        return FileResponse(GRAPH_OUTPUT_PATH)
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        logger.exception("Error serving graph image")
        raise HTTPException(status_code=500, detail=str(e))
