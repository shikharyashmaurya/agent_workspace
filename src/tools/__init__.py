# Package initialization for tools
# Exposes the public API for backward compatibility

import sys
from types import ModuleType

from .base import (
    BASE_DIR,
    WORKSPACE_DIR,
    DB_PATH,
    secure_path,
    logger,
    request_all_available_tools,
)

from .file_tools import (
    write_file,
    read_file,
    list_workspace_files,
)

from .math_tools import (
    calculator,
    safe_eval,
)

from .web_tools import (
    web_search,
    fetch_webpage_content,
)

from .weather_tools import (
    get_weather,
)

from .vault_tools import (
    get_embedding_model,
    get_vault_connection,
    init_vault_db,
    ensure_vault_db_initialized,
    save_to_memory_vault,
    query_memory_vault,
    QueryMemoryVaultArgs,
)

from .youtube_tools import (
    summarize_youtube_video,
    parse_youtube_video_id,
    clean_vtt_text,
)

from .plot_tools import (
    generate_data_plot,
)

from .rag_tools import (
    ingest_document_to_vault,
)

from .code_tools import (
    execute_python_code,
)

from .validation_tools import (
    validate_web_page,
    VALIDATOR_AVAILABLE,
)

from .data_tools import (
    analyze_csv_dataset,
)

from .instagram_tools import (
    post_to_instagram,
)

# Export all tools list in canonical order
ALL_TOOLS = [
    web_search,
    calculator,
    write_file,
    read_file,
    list_workspace_files,
    validate_web_page,
    get_weather,
    save_to_memory_vault,
    query_memory_vault,
    summarize_youtube_video,
    generate_data_plot,
    fetch_webpage_content,
    ingest_document_to_vault,
    execute_python_code,
    analyze_csv_dataset,
    post_to_instagram,
    request_all_available_tools,
]

# Expose DDGS and get_rotatable_llm for test suite patching
from ddgs import DDGS
from key_manager import get_rotatable_llm

from . import base

class ToolsModule(ModuleType):
    @property
    def WORKSPACE_DIR(self):
        return base.WORKSPACE_DIR
        
    @WORKSPACE_DIR.setter
    def WORKSPACE_DIR(self, value):
        base.WORKSPACE_DIR = value

    @property
    def DB_PATH(self):
        return base.DB_PATH

    @DB_PATH.setter
    def DB_PATH(self, value):
        base.DB_PATH = value

# Now we replace the module class in sys.modules to dynamically intercept setting values
sys.modules[__name__].__class__ = ToolsModule
