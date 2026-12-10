import os
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from .base import secure_path, WORKSPACE_DIR, logger
from csv_analyst.pipeline import CSVAnalysisPipeline

@tool
def analyze_csv_dataset(csv_path: str, action: str = "next", custom_parameters: str = "", thread_id: str = "default-thread", config: RunnableConfig = None) -> str:
    """Analyze a CSV, Excel, or Text dataset through a multi-step pipeline.

    Call once with action='all' — the pipeline runs end-to-end automatically. 
    It only pauses if a required parameter has no default. When output says 
    PIPELINE_HALTED, relay the message to the user and STOP calling this tool.

    Args:
        csv_path: Filename in workspace or absolute path to the dataset.
        action: 'all' (run full pipeline), 'reset' (clear state). Default: 'next'.
        custom_parameters: Usually not needed. JSON string to override specific defaults.
        thread_id: Optional thread ID to partition pipeline states.
    """
    logger.info(f"analyze_csv_dataset tool invoked for path={csv_path}, action={action}, thread_id={thread_id}")

    # Extract thread_id from RunnableConfig if it was not explicitly passed
    if (not thread_id or thread_id == "default-thread") and config:
        thread_id = config.get("configurable", {}).get("thread_id", "default-thread")

    # Determine the actual path of the CSV
    resolved_path = ""
    if os.path.isabs(csv_path):
        resolved_path = csv_path
    else:
        # Fallback to secure workspace files resolution
        resolved_path = secure_path(csv_path)

    if not os.path.exists(resolved_path):
        # Let's try to check if it's relative to WORKSPACE_DIR directly
        alt_path = os.path.join(WORKSPACE_DIR, csv_path)
        if os.path.exists(alt_path):
            resolved_path = alt_path
        else:
            return f"Error: CSV dataset file not found at: {resolved_path}"

    try:
        pipeline = CSVAnalysisPipeline(csv_path=resolved_path, workspace_dir=WORKSPACE_DIR, thread_id=thread_id)
        result = pipeline.run_step(action=action, custom_parameters=custom_parameters)
        return result
    except Exception as e:
        logger.error(f"Error in analyze_csv_dataset tool: {e}")
        return f"Error running dataset analysis: {str(e)}"
