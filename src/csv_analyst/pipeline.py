import os
import re
import json
import logging
import threading
import contextlib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from .profiler import DataProfiler
from .analytics import DataAnalytics
from .planner import AnalysisPlanner

logger = logging.getLogger("csv_analyst.pipeline")

# Ordered list of pipeline steps
PIPELINE_STEPS = ["profile", "clean", "outliers", "pca", "anomaly", "baseline", "complete"]

# Steps that require user decisions before they can run
DECISION_STEPS = {"clean", "pca", "anomaly", "baseline"}

# Dangerous patterns blocked in LLM-generated remediation code
_UNSAFE_PATTERNS = re.compile(
    r'\b(import\s+os|import\s+sys|import\s+subprocess|import\s+shutil|'
    r'import\s+socket|import\s+http|import\s+urllib|'
    r'__import__|__builtins__|__class__|__subclasses__|'
    r'\bopen\s*\(|\beval\s*\(|\bexec\s*\(|\bcompile\s*\(|'
    r'\bgetattr\s*\(|\bsetattr\s*\(|\bdelattr\s*\(|'
    r'os\.\w+|sys\.\w+|subprocess\.\w+|shutil\.\w+)\b',
    re.IGNORECASE
)


class CSVAnalysisPipeline:
    """Manages state transitions, runs profiling and analytics steps, and generates markdown reports.
    
    Pipeline flow: profile -> clean -> outliers -> pca -> anomaly -> complete.
    
    The pipeline auto-advances as far as possible. It pauses only at steps
    that require user decisions (clean, pca, anomaly). Users can:
      - Decide themselves (zero LLM tokens)
      - Delegate individual questions to the LLM
      - Give all control to the LLM (autonomous mode)
    """

    def __init__(self, csv_path: str, workspace_dir: str, thread_id: str = "default-thread"):
        self.original_path = os.path.abspath(csv_path)
        self.workspace_dir = os.path.abspath(workspace_dir)
        os.makedirs(self.workspace_dir, exist_ok=True)
        
        self.thread_id = thread_id
        base_name = os.path.splitext(os.path.basename(self.original_path))[0]
        # Sanitize base_name to remove spaces, parentheses, or other characters that break markdown/web URLs
        base_name = re.sub(r'[^a-zA-Z0-9_\-]', '_', base_name)
        self.base_name = base_name
        self.state_file = os.path.join(self.workspace_dir, f"{base_name}_state_{thread_id}.json")
        self.report_file = os.path.join(self.workspace_dir, f"{base_name}_analysis_report_{thread_id}.md")
        self.planner = AnalysisPlanner()
        
        self.init_error = None
        self.csv_path = self.original_path
        
        try:
            self.csv_path = self._resolve_and_convert(self.original_path)
        except Exception as e:
            self.init_error = e

    def _resolve_and_convert(self, file_path: str) -> str:
        """Checks format and converts Excel or Txt files to CSV in the workspace directory."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found at: {file_path}")
            
        ext = os.path.splitext(file_path)[1].lower()
        
        # If it's already a CSV, return as-is
        if ext == ".csv":
            return file_path
            
        # Excel formats
        elif ext in [".xlsx", ".xls", ".xlsm"]:
            try:
                df = pd.read_excel(file_path)
            except Exception as e:
                raise ValueError(f"Could not read Excel file: {str(e)}")
                
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            converted_path = os.path.join(self.workspace_dir, f"converted_{base_name}.csv")
            df.to_csv(converted_path, index=False)
            return converted_path
            
        # Txt formats
        elif ext == ".txt":
            try:
                df = pd.read_csv(file_path, sep=None, engine='python')
            except Exception:
                try:
                    df = pd.read_csv(file_path, sep=',')
                except Exception as e:
                    raise ValueError(f"Could not read Text file as tabular data: {str(e)}")
                    
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            converted_path = os.path.join(self.workspace_dir, f"converted_{base_name}.csv")
            df.to_csv(converted_path, index=False)
            return converted_path
            
        else:
            raise ValueError(f"Unsupported file format: '{ext}'. Supported formats are: .csv, .xlsx, .xls, .xlsm, .txt")

    # -- State Management --------------------------------------------------

    def _create_fresh_state(self) -> Dict[str, Any]:
        """Single source of truth for initial pipeline state."""
        return {
            "csv_path": self.csv_path,
            "base_name": self.base_name,
            "current_step": "profile",
            "columns": {},
            "completed_steps": [],
            "history": [],
            "num_rows": 0,
            "num_columns": 0,
            "memory_bytes": 0,
            "decisions": {},
            "decision_log": [],
            "control_mode": "manual",
            "awaiting_step": None,
            "pending_decisions": [],
            "clean_run_count": 0
        }

    def load_state(self) -> Dict[str, Any]:
        """Loads state from json. Reinitializes if file doesn't exist or csv_path changes."""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                
                if state.get("csv_path") == self.csv_path:
                    # Provide defaults for keys if missing (backward compat)
                    defaults = {
                        "base_name": self.base_name,
                        "decisions": {},
                        "decision_log": [],
                        "control_mode": "manual",
                        "awaiting_step": None,
                        "pending_decisions": [],
                        "clean_run_count": 0
                    }
                    for key, default in defaults.items():
                        if key not in state:
                            state[key] = default
                    # Migrate old awaiting_deep_start to new awaiting_step
                    if state.get("awaiting_deep_start") and not state.get("awaiting_step"):
                        state["awaiting_step"] = state.get("current_step", "clean")
                    if "awaiting_deep_start" in state:
                        del state["awaiting_deep_start"]
                    return state
                else:
                    logger.info(f"CSV path changed from {state.get('csv_path')} to {self.csv_path}. Resetting state.")
            except Exception as e:
                logger.warning(f"Failed to load state: {e}. Resetting state.")

        return self._create_fresh_state()

    def save_state(self, state: Dict[str, Any]) -> None:
        """Saves current pipeline state to JSON."""
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    def load_dataframe(self) -> pd.DataFrame:
        """Loads the CSV dataset into a pandas DataFrame."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV dataset file not found at: {self.csv_path}")
        return pd.read_csv(self.csv_path)

    def save_dataframe(self, df: pd.DataFrame) -> None:
        """Saves the DataFrame back to self.csv_path."""
        df.to_csv(self.csv_path, index=False)

    # -- Utility Methods ----------------------------------------------------

    def _get_token_safe_preview(self, df: pd.DataFrame) -> str:
        """Generates a token-safe preview of the dataframe capped to 3 rows, 10 columns, and cell length of 30."""
        try:
            cols = list(df.columns)
            if len(cols) > 10:
                target_cols = cols[:5] + cols[-5:]
                preview_df = df[target_cols].head(3).copy()
            else:
                preview_df = df.head(3).copy()
                
            for col in preview_df.columns:
                preview_df[col] = preview_df[col].apply(
                    lambda x: str(x)[:27] + "..." if isinstance(x, str) and len(x) > 30 else x
                )
            return preview_df.to_markdown(index=False)
        except Exception as e:
            return f"Error extracting preview: {e}"

    def _generate_ydata_report(self, df: pd.DataFrame) -> str:
        """Generates ydata-profiling HTML report and returns access URL."""
        report_filename = f"{self.base_name}_report.html"
        report_path = os.path.join(self.workspace_dir, report_filename)
        
        try:
            with open(os.devnull, 'w') as fnull:
                with contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
                    from ydata_profiling import ProfileReport
                    profile = ProfileReport(df, title=f"EDA Report for {self.base_name}", explorative=True, progress_bar=False)
                    profile.to_file(report_path)
                    
            report_url = f"http://localhost:8000/api/files/{report_filename}"
            return report_url
        except Exception as e:
            logger.error(f"Failed to generate ydata-profiling report: {e}")
            return ""

    # -- Safety / Sandbox ---------------------------------------------------

    def _safe_exec(self, code: str, df: pd.DataFrame) -> pd.DataFrame:
        """Executes LLM-generated remediation code in a restricted sandbox.
        
        Only allows pd, np operations. Blocks dangerous operations like file I/O,
        imports of os/sys/subprocess, eval, exec, etc.
        
        This sandbox ONLY applies to LLM-generated remediation code, not to the
        pipeline's own analytics (PCA, KMeans, etc.) which run unrestricted.
        
        Args:
            code: Python code string to execute.
            df: The DataFrame to operate on.
            
        Returns:
            The (possibly modified) DataFrame.
            
        Raises:
            ValueError: If the code contains unsafe patterns.
            RuntimeError: If the code execution times out.
        """
        # Pre-scan for dangerous patterns
        if _UNSAFE_PATTERNS.search(code):
            raise ValueError(
                f"Remediation code blocked: contains unsafe operations. "
                f"Allowed: pandas (pd) and numpy (np) operations only."
            )
        
        # Restricted globals -- only safe builtins + data science libs
        safe_builtins = {
            'abs': abs, 'all': all, 'any': any, 'bool': bool, 
            'dict': dict, 'enumerate': enumerate, 'filter': filter,
            'float': float, 'int': int, 'isinstance': isinstance,
            'len': len, 'list': list, 'map': map, 'max': max, 'min': min, 
            'print': lambda *a, **kw: None,  # no-op print
            'range': range, 'round': round, 'set': set, 'sorted': sorted, 
            'str': str, 'sum': sum, 'tuple': tuple, 'type': type, 'zip': zip,
            'True': True, 'False': False, 'None': None,
        }
        
        restricted_globals = {"__builtins__": safe_builtins, "pd": pd, "np": np}
        local_vars = {"df": df.copy()}
        
        # Execute with timeout (thread-based for Windows compatibility)
        result_holder = {"df": None, "error": None}
        
        def _exec_target():
            try:
                exec(code, restricted_globals, local_vars)
                result_holder["df"] = local_vars.get("df", df)
            except Exception as e:
                result_holder["error"] = e
        
        thread = threading.Thread(target=_exec_target, daemon=True)
        thread.start()
        thread.join(timeout=30)  # 30 second timeout
        
        if thread.is_alive():
            raise RuntimeError("Remediation code execution timed out (30s limit).")
        
        if result_holder["error"]:
            raise result_holder["error"]
            
        return result_holder["df"]

    # -- Error Recovery -----------------------------------------------------

    def _bypass_step(self, step_name: str, diagnosis: str, bypass_reason: str) -> Tuple[str, str]:
        """Constructs a bypass markdown notification for the step."""
        logger.info(f"Bypassing step '{step_name}'. Reason: {bypass_reason}")
        compact_msg = f"⚠ Step '{step_name}' bypassed: {bypass_reason}"
        full_msg = (
            f"### Warning Step '{step_name}' Bypassed\n"
            f"- **Diagnosis**: {diagnosis}\n"
            f"- **Bypass Reason**: {bypass_reason}\n"
            f"- **Action**: Bypassed block to maintain pipeline flow."
        )
        return compact_msg, full_msg

    def _execute_step_with_recovery(self, step_name: str, step_func, *args, **kwargs) -> Tuple[str, str]:
        """Wraps a step execution in try-except, dynamic LLM recovery code execution, and retry/bypass logic.
        
        Returns:
            Tuple[str, str]: (compact_summary, full_report)
        """
        try:
            df = self.load_dataframe()
            step_summary, step_report, updated_df = step_func(df, *args, **kwargs)
            if updated_df is not None:
                self.save_dataframe(updated_df)
            return step_summary, step_report
        except Exception as e:
            logger.warning(f"Step '{step_name}' failed with error: {e}. Executing LLM diagnosis...")
            
            try:
                df = self.load_dataframe()
            except Exception:
                err_msg = f"Error: Could not load dataset to run diagnosis for '{step_name}' failure."
                return err_msg, err_msg
                
            preview = self._get_token_safe_preview(df)
            cols_info = {col: str(dtype) for col, dtype in df.dtypes.items()}
            
            diagnosis = self.planner.diagnose_and_resolve(
                step_name=step_name,
                error_message=str(e),
                columns_info=cols_info,
                preview_data=preview
            )
            
            action = diagnosis.get("action", "bypass")
            code = diagnosis.get("code", "")
            diagnosis_text = diagnosis.get("diagnosis", "Unknown error context")
            bypass_reason = diagnosis.get("bypass_reason", "No reason provided")
            
            if action == "remediate" and code:
                logger.info(f"Applying LLM auto-remediation on DataFrame:\n{code}")
                try:
                    remediated_df = self._safe_exec(code, df)
                    self.save_dataframe(remediated_df)
                    
                    logger.info(f"Retrying step '{step_name}'...")
                    step_summary, step_report, updated_df = step_func(remediated_df, *args, **kwargs)
                    if updated_df is not None:
                        self.save_dataframe(updated_df)
                        
                    remediation_note = (
                        f"\n\n### LLM Auto-Recovery Applied:\n"
                        f"- **Diagnosis**: {diagnosis_text}\n"
                        f"- **Remediation Code executed**:\n```python\n{code}\n```\n"
                        f"- **Status**: Successfully recovered and step executed on retry."
                    )
                    return step_summary + remediation_note, step_report + remediation_note
                except Exception as retry_err:
                    logger.error(f"Retry of step '{step_name}' failed after remediation: {retry_err}")
                    return self._bypass_step(step_name, diagnosis_text, f"Remediation failed to execute or step still failed: {str(retry_err)}")
            else:
                return self._bypass_step(step_name, diagnosis_text, bypass_reason)

    # -- Decision Management ------------------------------------------------

    def _get_step_decisions(self, state: Dict[str, Any], step_name: str) -> List[Dict[str, Any]]:
        """Returns the list of decision questions for a specific step, based on profiled schema."""
        cols = state.get("columns", {})
        
        if step_name == "clean":
            drop_options = []
            default_drop = []
            for col, meta in cols.items():
                null_pct = meta.get("null_percent", 0.0)
                uniq = meta.get("unique_count", 0)
                if null_pct > 0.0 or uniq <= 1:
                    drop_options.append(col)
                if null_pct > 80.0 or uniq <= 1:
                    default_drop.append(col)

            # Detect collinear options dynamically
            collinear_options = []
            try:
                df_temp = self.load_dataframe()
                collinear_pairs = DataAnalytics.detect_multicollinearity(df_temp, threshold=0.90)
                for c1, c2, _ in collinear_pairs:
                    if c1 not in collinear_options:
                        collinear_options.append(c1)
                    if c2 not in collinear_options:
                        collinear_options.append(c2)
            except Exception:
                pass

            return [
                {
                    "key": "impute_strategy",
                    "step": "clean",
                    "question": "How should missing numerical values be imputed?",
                    "options": ["median", "mean", "zero"],
                    "default": "median"
                },
                {
                    "key": "cols_to_drop",
                    "step": "clean",
                    "question": "Which columns would you like to drop?",
                    "options": drop_options,
                    "default": default_drop
                },
                {
                    "key": "collinear_cols_to_drop",
                    "step": "clean",
                    "question": "Select highly correlated (collinear) columns to drop:",
                    "options": collinear_options,
                    "default": []
                },
                {
                    "key": "outlier_remediation_strategy",
                    "step": "clean",
                    "question": "How would you like to handle outliers?",
                    "options": ["keep", "cap", "nullify"],
                    "default": "keep"
                }
            ]
        elif step_name == "pca":
            return [
                {
                    "key": "n_components",
                    "step": "pca",
                    "question": "Number of components to extract for PCA:",
                    "options": list(range(1, min(11, max(2, len(cols)) + 1))),
                    "default": min(3, len(cols))
                }
            ]
        elif step_name == "anomaly":
            return [
                {
                    "key": "n_clusters",
                    "step": "anomaly",
                    "question": "Number of KMeans clusters to target for anomaly analysis:",
                    "options": list(range(2, 11)),
                    "default": 3
                }
            ]
        elif step_name == "baseline":
            target_options = ["None"] + list(cols.keys())
            return [
                {
                    "key": "target_variable",
                    "step": "baseline",
                    "question": "Select target variable for predictive baseline modeling (optional):",
                    "options": target_options,
                    "default": "None"
                }
            ]
        else:
            return []

    def _resolve_step_decisions(self, state: Dict[str, Any], step_name: str, payload: Dict[str, Any]) -> None:
        """Resolves decisions for a single step.
        
        Modes:
        - Manual: Uses submitted values from payload (zero LLM tokens)
        - Delegate: Uses LLM for individual questions (compact context)
        - Autonomous: Uses LLM for all questions (sticky mode)
        
        Decision guard: if all keys for this step are already resolved, skip.
        """
        step_questions = self._get_step_decisions(state, step_name)
        if not step_questions:
            return
            
        # Decision guard -- don't re-resolve if already done for this step
        step_keys = [q["key"] for q in step_questions]
        if all(k in state["decisions"] for k in step_keys):
            logger.info(f"Decisions for step '{step_name}' already resolved. Skipping.")
            return
        
        submitted = payload.get("decisions", {})
        modes = payload.get("decision_modes", {})
        control_mode = payload.get("control_mode", state.get("control_mode", "manual"))
        
        # If user chose autonomous, persist it for all future steps
        if control_mode == "autonomous":
            state["control_mode"] = "autonomous"
        
        for q in step_questions:
            key = q["key"]
            question = q["question"]
            options = q["options"]
            default_val = q["default"]
            
            # Skip if already resolved
            if key in state["decisions"]:
                continue
            
            mode = modes.get(key, "manual")
            if state.get("control_mode") == "autonomous":
                mode = "autonomous"
                
            if mode in ["delegate", "autonomous"]:
                logger.info(f"LLM resolving decision for parameter '{key}' in step '{step_name}'...")
                columns_info = {col: str(meta.get("dtype")) for col, meta in state["columns"].items()}
                llm_choice = self.planner.make_parameter_decision(
                    step_name=step_name,
                    question=question,
                    options=options,
                    columns_info=columns_info,
                    decision_log=state["decision_log"]
                )
                
                resolved_val = self._parse_llm_choice(llm_choice, default_val)
                state["decisions"][key] = resolved_val
                state["decision_log"].append({
                    "step": step_name,
                    "param": key,
                    "question": question,
                    "answer": resolved_val,
                    "decided_by": "llm"
                })
            else:
                val = submitted.get(key, default_val)
                state["decisions"][key] = val
                state["decision_log"].append({
                    "step": step_name,
                    "param": key,
                    "question": question,
                    "answer": val,
                    "decided_by": "user"
                })

    def _parse_llm_choice(self, llm_choice: str, default_val: Any) -> Any:
        """Parses the LLM's text response into the correct type based on the default value type."""
        if isinstance(default_val, int):
            try:
                return int(float(llm_choice))
            except ValueError:
                return default_val
        elif isinstance(default_val, list):
            try:
                parsed = json.loads(llm_choice)
                if isinstance(parsed, list):
                    return parsed
                return [llm_choice]
            except Exception:
                return [x.strip() for x in llm_choice.replace("[", "").replace("]", "").replace("'", "").replace('"', "").split(",") if x.strip()]
        else:
            return llm_choice

    def _auto_resolve_with_defaults(self, state: Dict[str, Any], step_name: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Resolves missing configuration parameters for a step using defaults.
        
        If a parameter has no default value (i.e. default is None), it is added to the unresolved list.
        """
        step_questions = self._get_step_decisions(state, step_name)
        if not step_questions:
            return []
            
        unresolved = []
        submitted = payload.get("decisions", {})
        modes = payload.get("decision_modes", {})
        
        # If user chose autonomous, persist it
        if payload.get("control_mode") == "autonomous" or state.get("control_mode") == "autonomous":
            state["control_mode"] = "autonomous"

        for q in step_questions:
            key = q["key"]
            question = q["question"]
            options = q["options"]
            default_val = q["default"]
            
            # If already resolved in state['decisions'], do not re-resolve
            if key in state["decisions"]:
                continue
                
            # If there's an explicit payload override for this key, resolve it
            if key in submitted or key in modes or state.get("control_mode") == "autonomous":
                mode = modes.get(key, "manual")
                if state.get("control_mode") == "autonomous":
                    mode = "autonomous"
                    
                if mode in ["delegate", "autonomous"]:
                    logger.info(f"LLM resolving decision for parameter '{key}' in step '{step_name}'...")
                    columns_info = {col: str(meta.get("dtype")) for col, meta in state["columns"].items()}
                    llm_choice = self.planner.make_parameter_decision(
                        step_name=step_name,
                        question=question,
                        options=options,
                        columns_info=columns_info,
                        decision_log=state["decision_log"]
                    )
                    resolved_val = self._parse_llm_choice(llm_choice, default_val)
                    state["decisions"][key] = resolved_val
                    state["decision_log"].append({
                        "step": step_name,
                        "param": key,
                        "question": question,
                        "answer": resolved_val,
                        "decided_by": "llm"
                    })
                else:
                    val = submitted.get(key, default_val)
                    state["decisions"][key] = val
                    state["decision_log"].append({
                        "step": step_name,
                        "param": key,
                        "question": question,
                        "answer": val,
                        "decided_by": "user"
                    })
            else:
                # No payload override, use default_val if it exists
                if default_val is not None:
                    state["decisions"][key] = default_val
                    state["decision_log"].append({
                        "step": step_name,
                        "param": key,
                        "question": question,
                        "answer": default_val,
                        "decided_by": "default"
                    })
                else:
                    unresolved.append(q)
                    
        return unresolved

    def _needs_decisions(self, state: Dict[str, Any], step_name: str) -> bool:
        """Checks if a step needs decisions that cannot be auto-resolved with defaults."""
        step_questions = self._get_step_decisions(state, step_name)
        return any(q["key"] not in state["decisions"] and q["default"] is None for q in step_questions)

    def _next_step_after(self, step_name: str) -> str:
        """Returns the next step in the pipeline after the given step."""
        try:
            idx = PIPELINE_STEPS.index(step_name)
            return PIPELINE_STEPS[idx + 1] if idx + 1 < len(PIPELINE_STEPS) else "complete"
        except ValueError:
            return "complete"

    # -- Main Pipeline Execution --------------------------------------------

    def run_step(self, action: str = "next", custom_parameters: str = "") -> str:
        """Executes the pipeline, auto-advancing as far as possible.
        
        The pipeline runs each step automatically and only pauses when a step
        needs user decisions. After decisions are submitted, it continues
        auto-advancing from where it left off.
        
        Args:
            action: Pipeline action to run:
                - 'next' / 'all': Auto-advance from current position
                - 'continue': Resume after submitting decisions for a paused step
                - 'profile', 'clean', 'outliers', 'pca', 'anomaly': Run specific step
                - 'plan': Get LLM planner recommendations
                - 'reset': Reset pipeline state
                - 'start_deep': Legacy alias for 'continue'
            custom_parameters: JSON string with decisions, e.g.:
                '{"control_mode": "autonomous"}' or
                '{"decisions": {"impute_strategy": "median"}, "decision_modes": {"n_components": "delegate"}}'
        """
        state = self.load_state()

        decisions_payload = {}
        if custom_parameters:
            try:
                decisions_payload = json.loads(custom_parameters)
            except json.JSONDecodeError:
                pass

        # Handle reset
        if action == "reset":
            state = self._create_fresh_state()
            self.save_state(state)
            if os.path.exists(self.report_file):
                try:
                    os.remove(self.report_file)
                except Exception:
                    pass
            if self.csv_path != self.original_path:
                try:
                    self.csv_path = self._resolve_and_convert(self.original_path)
                except Exception:
                    pass
            return f"Pipeline state reset for {os.path.basename(self.csv_path)}."

        # Handle init errors
        if self.init_error:
            error_msg = str(self.init_error)
            logger.error(f"File loading/conversion failed: {error_msg}")
            try:
                recommendation = self.planner.plan_next_steps(
                    user_query=f"Analyze file: {self.original_path}",
                    state_summary=state,
                    error_message=f"The file could not be parsed as a valid CSV, Excel, or Text dataset. Error: {error_msg}"
                )
                return f"### Invalid or Corrupted File\n{recommendation}"
            except Exception:
                return f"Error: The file could not be parsed. Please check if it contains valid tabular data. (Details: {error_msg})"

        # Handle plan action
        if action == "plan":
            recommendation = self.planner.plan_next_steps(custom_parameters or "Suggest next steps", state)
            return f"### LLM Analysis Plan Recommendations\n\n{recommendation}"

        is_autonomous = decisions_payload.get("control_mode") == "autonomous"
        # Fresh start for 'all' or 'profile'
        if action in ["all", "profile"]:
            state = self._create_fresh_state()
            self.save_state(state)

        # If resuming after a pause (continue / start_deep action)
        if action in ["continue", "start_deep"]:
            paused_step = state.get("awaiting_step")
            if paused_step:
                # Resolve decisions for the paused step
                self._resolve_step_decisions(state, paused_step, decisions_payload)
                state["awaiting_step"] = None
                state["pending_decisions"] = []
                self.save_state(state)
                # Now auto-advance from the paused step
                return self._auto_advance(state, paused_step, decisions_payload)
            else:
                # No step waiting, just auto-advance from current
                return self._auto_advance(state, state["current_step"], decisions_payload)

        # If autonomous mode is set in payload, apply it
        if is_autonomous:
            state["control_mode"] = "autonomous"
            # Clear any pending pause
            if state.get("awaiting_step"):
                self._resolve_step_decisions(state, state["awaiting_step"], decisions_payload)
                state["awaiting_step"] = None
                state["pending_decisions"] = []
            self.save_state(state)

        # Handle specific step requests
        if action in PIPELINE_STEPS and action != "complete":
            return self._run_single_step(state, action, decisions_payload)

        # For 'next' / 'all' actions: auto-advance from current position
        if action in ["next", "all"]:
            # If we were paused and decisions have been submitted, resume
            if state.get("awaiting_step"):
                paused = state["awaiting_step"]
                if self._payload_has_decisions_for_step(state, paused, decisions_payload) or decisions_payload.get("control_mode") == "autonomous" or state.get("control_mode") == "autonomous":
                    self._resolve_step_decisions(state, paused, decisions_payload)
                    state["awaiting_step"] = None
                    state["pending_decisions"] = []
                    self.save_state(state)
                    return self._auto_advance(state, paused, decisions_payload)
                else:
                    # Still paused, no new decisions -- return compact status
                    return self._get_compact_pause_status(state)
            
            return self._auto_advance(state, state["current_step"], decisions_payload)


        return f"Error: Unknown pipeline action '{action}' requested."

    def _payload_has_decisions_for_step(self, state: Dict[str, Any], step_name: str, payload: Dict[str, Any]) -> bool:
        """Helper to check if user payload has configured decisions or modes for the step."""
        step_questions = self._get_step_decisions(state, step_name)
        if not step_questions:
            return True
        step_keys = [q["key"] for q in step_questions]
        submitted = payload.get("decisions", {})
        modes = payload.get("decision_modes", {})
        return any(k in submitted or k in modes for k in step_keys)

    def _get_compact_pause_status(self, state: Dict[str, Any]) -> str:
        """Returns a brief status message when pipeline is queried while paused."""
        paused_step = state.get("awaiting_step", "clean")
        step_display = {"clean": "Data Cleaning", "pca": "PCA", "anomaly": "Anomaly Detection"}.get(paused_step, paused_step.title())
        return (
            f"PIPELINE_HALTED: The pipeline is paused at the **{step_display}** step waiting for user configuration.\n"
            f"Please configure parameters in the Streamlit UI configuration form. Do NOT call this tool again until configuration is submitted."
        )

    def _auto_advance(self, state: Dict[str, Any], from_step: str, payload: Dict[str, Any]) -> str:
        """Auto-advances pipeline from `from_step` as far as possible, pausing when decisions are needed.
        
        Returns accumulated output from all steps that ran.
        """
        outputs = []
        current = from_step
        error_occurred = ""
        
        while current != "complete":
            # Auto-resolve parameters using defaults where possible
            unresolved = self._auto_resolve_with_defaults(state, current, payload)
            
            if unresolved:
                # Genuinely stuck — pause and ask user
                state["awaiting_step"] = current
                state["pending_decisions"] = unresolved
                state["current_step"] = current
                self.save_state(state)
                
                pause_msg = self._format_pause_message(state, current, unresolved)
                if outputs:
                    outputs.append(pause_msg)
                else:
                    outputs = [pause_msg]
                
                transition_prompt = self._get_transition_prompt(state)
                final_response = "\n\n---\n\n".join(outputs) + f"\n\n---\n\n{transition_prompt}"
                return final_response
            
            # Execute the step
            try:
                step_summary, step_report = self._execute_single_step(state, current)
                outputs.append(step_summary)
                
                if current not in state["completed_steps"]:
                    state["completed_steps"].append(current)
                
                state["history"].append(current)
                self._write_cumulative_report(state, step_report)
                
                # Advance to next step
                next_step = self._next_step_after(current)
                state["current_step"] = next_step
                self.save_state(state)
                
                # If we just completed profiling, we explicitly halt the pipeline here
                # to return the interactive profiling report to the user first.
                if current == "profile":
                    state["awaiting_step"] = next_step
                    state["pending_decisions"] = self._get_step_decisions(state, next_step)
                    self.save_state(state)
                    
                    transition_prompt = self._get_transition_prompt(state)
                    final_response = "\n\n---\n\n".join(outputs) + f"\n\n---\n\n{transition_prompt}"
                    return final_response
                
                current = next_step
                
            except Exception as e:
                error_occurred = str(e)
                logger.error(f"Uncaught pipeline error executing step {current}: {error_occurred}")
                recommendation = self.planner.plan_next_steps(
                    user_query=f"Run step: {current}",
                    state_summary=state,
                    error_message=error_occurred
                )
                outputs.append(
                    f"### Execution Error during '{current}'\n"
                    f"**Error Details**: {error_occurred}\n\n"
                    f"**Planner Recommendation**:\n{recommendation}"
                )
                break
        
        transition_prompt = self._get_transition_prompt(state)
        final_response = "\n\n---\n\n".join(outputs) + f"\n\n---\n\n{transition_prompt}"
        return final_response

    def _run_single_step(self, state: Dict[str, Any], step_name: str, payload: Dict[str, Any]) -> str:
        """Runs a single specific step (when user explicitly requests one)."""
        # Resolve decisions if needed
        unresolved = self._auto_resolve_with_defaults(state, step_name, payload)
        if unresolved:
            state["awaiting_step"] = step_name
            state["pending_decisions"] = unresolved
            state["current_step"] = step_name
            self.save_state(state)
            return self._format_pause_message(state, step_name, unresolved)
            
        step_summary = ""
        try:
            step_summary, step_report = self._execute_single_step(state, step_name)
            
            if step_name not in state["completed_steps"]:
                state["completed_steps"].append(step_name)
            
            state["current_step"] = self._next_step_after(step_name)
            state["history"].append(step_name)
            self.save_state(state)
            self._write_cumulative_report(state, step_report)
            
        except Exception as e:
            error_occurred = str(e)
            logger.error(f"Uncaught pipeline error executing step {step_name}: {error_occurred}")
            recommendation = self.planner.plan_next_steps(
                user_query=f"Run step: {step_name}",
                state_summary=state,
                error_message=error_occurred
            )
            step_summary = (
                f"### Execution Error during '{step_name}'\n"
                f"**Error Details**: {error_occurred}\n\n"
                f"**Planner Recommendation**:\n{recommendation}"
            )

        transition_prompt = self._get_transition_prompt(state)
        return f"{step_summary}\n\n---\n\n{transition_prompt}"

    def _execute_single_step(self, state: Dict[str, Any], step_name: str) -> Tuple[str, str]:
        """Dispatches and runs one analysis step, returning its (compact_summary, full_report) tuple."""
        if step_name == "profile":
            return self._execute_step_with_recovery("profile", self._run_profile, state)
        elif step_name == "clean":
            return self._execute_step_with_recovery("clean", self._run_clean, state)
        elif step_name == "outliers":
            return self._execute_step_with_recovery("outliers", self._run_outliers, state)
        elif step_name == "pca":
            n_comps = state["decisions"].get("n_components", 3)
            return self._execute_step_with_recovery("pca", self._run_pca, state, n_comps)
        elif step_name == "anomaly":
            n_clusters = state["decisions"].get("n_clusters", 3)
            return self._execute_step_with_recovery("anomaly", self._run_anomaly, state, n_clusters)
        elif step_name == "baseline":
            target_col = state["decisions"].get("target_variable", "None")
            return self._execute_step_with_recovery("baseline", self._run_baseline, state, target_col)
        elif step_name == "complete":
            return "### Analysis Pipeline Complete\nAll standard steps have been executed.", "### Analysis Pipeline Complete\nAll standard steps (Profiling, Data Cleaning, Outliers, PCA, Clustering/Anomaly, Predictive Baseline) have been executed."
        else:
            raise ValueError(f"Unknown pipeline step '{step_name}'.")

    def _format_pause_message(self, state: Dict[str, Any], step_name: str, pending: List[Dict]) -> str:
        """Formats the pause message shown when the pipeline needs user decisions."""
        step_display = {"clean": "Data Cleaning", "pca": "PCA", "anomaly": "Anomaly Detection", "baseline": "Baseline Modeling"}
        display = step_display.get(step_name, step_name.title())
        
        lines = [
            f"PIPELINE_HALTED: The pipeline has paused at the **{display}** step because configuration is required.\n",
            f"Please configure the following parameters via the Streamlit UI configuration form. **Do NOT call this tool again** until configuration is submitted:\n"
        ]
        
        for q in pending:
            lines.append(f"- **{q['question']}** (Parameter: `{q['key']}`)")
        
        return "\n".join(lines)

    # -- Step Implementations -----------------------------------------------

    def _run_profile(self, df: pd.DataFrame, state: Dict[str, Any]) -> Tuple[str, str, Optional[pd.DataFrame]]:
        profile_data = DataProfiler.profile_dataframe(df)
        
        state["num_rows"] = profile_data["num_rows"]
        state["num_columns"] = profile_data["num_columns"]
        state["memory_bytes"] = profile_data["memory_bytes"]
        state["columns"] = profile_data["columns"]

        preview_df = df.head(5)
        report = DataProfiler.generate_markdown_report(profile_data, preview_df)
        
        report_url = self._generate_ydata_report(df)
        if report_url:
            report_filename = f"{self.base_name}_report.html"
            eda_section = (
                f"\n\n### Interactive EDA Report\n"
                f"An interactive HTML profiling report has been generated successfully:\n"
                f"- **[Click to Open Interactive EDA Report in New Tab]({report_url})**\n\n"
                f"*(Note: You can also select `{report_filename}` from the **Workspace Files** dropdown in the sidebar to view it directly in the app!)*\n"
            )
            report += eda_section
        else:
            report_url = "Not generated"

        # Time-Series Auto-Detection
        ts_report = ""
        datetime_col = None
        for col, meta in profile_data["columns"].items():
            if "datetime" in meta["dtype"].lower():
                datetime_col = col
                break
        
        if not datetime_col:
            for col in df.columns:
                if any(kw in col.lower() for kw in ["date", "time", "timestamp"]):
                    try:
                        pd.to_datetime(df[col].dropna().head(10))
                        datetime_col = col
                        break
                    except Exception:
                        pass
        
        if datetime_col:
            try:
                numeric_cols = DataAnalytics.get_numeric_columns(df)
                numeric_cols = [c for c in numeric_cols if c != datetime_col]
                
                if numeric_cols:
                    plot_col = numeric_cols[0]
                    plot_filename = f"{self.base_name}_timeseries_{self.thread_id}.png"
                    plot_path = os.path.join(self.workspace_dir, plot_filename)
                    
                    DataAnalytics.plot_time_series_trend(df, datetime_col, plot_col, plot_path)
                    
                    df_sorted = df.dropna(subset=[datetime_col]).copy()
                    df_sorted[datetime_col] = pd.to_datetime(df_sorted[datetime_col])
                    df_sorted = df_sorted.sort_values(by=datetime_col)
                    start_date = df_sorted[datetime_col].min().strftime("%Y-%m-%d %H:%M:%S")
                    end_date = df_sorted[datetime_col].max().strftime("%Y-%m-%d %H:%M:%S")
                    
                    ts_report = (
                        f"\n\n### Time Series Detection & Trend Analysis\n"
                        f"- **Detected DateTime Index**: `{datetime_col}`\n"
                        f"- **Time Range**: {start_date} to {end_date}\n"
                        f"- **Analyzed Feature**: `{plot_col}`\n"
                        f"- **Trend Visualization**: See embedded chart below\n\n"
                        f"![Time Series Trend]({plot_filename})\n"
                    )
            except Exception as ts_err:
                logger.warning(f"Time-Series check failed: {ts_err}")

        report += ts_report

        # Compact summary for LLM
        num_rows = profile_data["num_rows"]
        num_cols = profile_data["num_columns"]
        mem_str = DataProfiler.format_memory(profile_data["memory_bytes"])
        cols_list = list(profile_data["columns"].keys())
        cols_str = ", ".join(cols_list[:12]) + ("..." if len(cols_list) > 12 else "")
        compact_summary = (
            f"## Dataset Profiled Successfully\n"
            f"- **Shape**: {num_rows:,} rows × {num_cols} columns ({mem_str})\n"
            f"- **Columns**: {cols_str}\n"
            f"- **Interactive EDA Report**: {report_url}\n"
            f"Full column metadata and preview are available in the EDA report."
        )
        if datetime_col:
            compact_summary += f"\n- **Time Series**: Auto-detected datetime index `{datetime_col}`."

        return compact_summary, report, None

    def _run_clean(self, df: pd.DataFrame, state: Dict[str, Any]) -> Tuple[str, str, pd.DataFrame]:
        # Track clean runs for idempotency
        run_count = state.get("clean_run_count", 0) + 1
        state["clean_run_count"] = run_count
        
        impute_strat = state["decisions"].get("impute_strategy", "median")
        cols_drop = state["decisions"].get("cols_to_drop", [])
        
        # 1. Base clean
        report, df_clean = DataAnalytics.clean_data(df, impute_strategy=impute_strat, cols_to_drop=cols_drop)
        
        # 2. Outlier Remediation
        outlier_strat = state["decisions"].get("outlier_remediation_strategy", "keep")
        df_clean, outlier_log = DataAnalytics.remediate_outliers(df_clean, strategy=outlier_strat)
        if outlier_log:
            report += "\n\n### Outlier Remediation\n" + "\n".join(outlier_log)
            
        # 3. Collinear drops
        collinear_drops = state["decisions"].get("collinear_cols_to_drop", [])
        present_drops = []
        if collinear_drops:
            present_drops = [c for c in collinear_drops if c in df_clean.columns]
            if present_drops:
                df_clean.drop(columns=present_drops, inplace=True)
                report += f"\n\n### Collinear Columns Dropped\n" + "\n".join(f"- Dropped collinear feature: `{c}`" for c in present_drops)
                
        # 4. Categorical encoding
        target_var = state["decisions"].get("target_variable", None)
        if target_var == "None":
            target_var = None
        df_clean, encoding_log = DataAnalytics.encode_categorical_features(df_clean, target_col=target_var)
        if encoding_log:
            report += "\n\n### Categorical Feature Encoding\n" + "\n".join(encoding_log)
            
        # 5. Export cleaned CSV
        cleaned_filename = f"{self.base_name}_cleaned_{self.thread_id}.csv"
        cleaned_path = os.path.join(self.workspace_dir, cleaned_filename)
        df_clean.to_csv(cleaned_path, index=False)
        report += (
            f"\n\n### Export Cleaned Dataset\n"
            f"- A cleaned version of the dataset has been exported successfully.\n"
            f"- **[Download Cleaned CSV](http://localhost:8000/api/files/{cleaned_filename})**\n"
        )
        
        if run_count > 1:
            report = f"*Re-running clean step (run #{run_count}). Previous cleaning was already applied.*\n\n{report}"
        
        state["num_rows"] = len(df_clean)
        state["num_columns"] = len(df_clean.columns)
        
        profile_data = DataProfiler.profile_dataframe(df_clean)
        state["columns"] = profile_data["columns"]
        
        # Merge dropped columns list
        total_dropped = list(cols_drop) + present_drops
        
        compact_summary = (
            f"## Data Cleaning Complete\n"
            f"- **Imputation strategy**: `{impute_strat}`\n"
            f"- **Outlier strategy**: `{outlier_strat}`\n"
            f"- **Columns dropped**: `{total_dropped if total_dropped else 'None'}`\n"
            f"- **Final shape**: {len(df_clean):,} rows × {len(df_clean.columns)} columns\n"
            f"- **Cleaned Dataset**: [Download Cleaned CSV](http://localhost:8000/api/files/{cleaned_filename})"
        )
        return compact_summary, report, df_clean

    def _run_outliers(self, df: pd.DataFrame, state: Dict[str, Any]) -> Tuple[str, str, Optional[pd.DataFrame]]:
        report, outliers_meta = DataAnalytics.outlier_analysis(df)
        cols_with_outliers = [col for col, meta in outliers_meta.items() if meta["outlier_count"] > 0]
        
        # Plot outliers Boxplot
        plot_filename = f"{self.base_name}_outliers_{self.thread_id}.png"
        plot_path = os.path.join(self.workspace_dir, plot_filename)
        try:
            DataAnalytics.plot_outliers(df, cols_with_outliers, plot_path)
            report += f"\n\n### Outlier Visualization\n![Outliers Boxplot]({plot_filename})\n"
        except Exception as plot_err:
            logger.warning(f"Failed to plot outliers: {plot_err}")
            
        compact_summary = (
            f"## Outlier Analysis Complete\n"
            f"- **Columns analyzed**: {len(outliers_meta)}\n"
            f"- **Columns with outliers**: {len(cols_with_outliers)} ({', '.join(f'`{c}`' for c in cols_with_outliers[:5])}{'...' if len(cols_with_outliers) > 5 else ''})\n"
            f"- **Visualization**: {plot_filename if cols_with_outliers else 'None'}"
        )
        return compact_summary, report, None

    def _run_pca(self, df: pd.DataFrame, state: Dict[str, Any], n_components: int) -> Tuple[str, str, Optional[pd.DataFrame]]:
        pca_data = DataAnalytics.principal_component_analysis(df, n_components)
        
        report = ["## Principal Component Analysis (PCA)"]
        report.append(f"Fitting PCA on numeric columns: {', '.join(f'`{c}`' for c in pca_data['numeric_columns'][:10])}" + (", ..." if len(pca_data['numeric_columns']) > 10 else ""))
        report.append("")
        report.append("| Component | Explained Variance Ratio | Cumulative Variance |")
        report.append("| :--- | :--- | :--- |")
        for idx in range(pca_data["num_components"]):
            ratio = pca_data["explained_variance_ratio"][idx]
            cum = pca_data["cumulative_explained_variance"][idx]
            report.append(f"| PC{idx + 1} | {ratio:.4f} ({ratio*100:.2f}%) | {cum:.4f} ({cum*100:.2f}%) |")
        
        # Plot Scree plot
        plot_filename = f"{self.base_name}_pca_{self.thread_id}.png"
        plot_path = os.path.join(self.workspace_dir, plot_filename)
        try:
            DataAnalytics.plot_pca_scree(pca_data, plot_path)
            report.append(f"\n### PCA Scree Plot\n![PCA Scree Plot]({plot_filename})\n")
        except Exception as plot_err:
            logger.warning(f"Failed to plot PCA Scree: {plot_err}")

        report.append("\n### PCA Loadings (Feature Weights)")
        cols = pca_data["numeric_columns"]
        cols_to_show = cols[:10]
        report.append("| Feature | " + " | ".join(f"PC{i+1}" for i in range(pca_data["num_components"])) + " |")
        report.append("| :--- | " + " | ".join("---" for _ in range(pca_data["num_components"])) + " |")
        
        for feature in cols_to_show:
            row_loadings = []
            for idx in range(pca_data["num_components"]):
                comp_name = f"PC{idx + 1}"
                val = pca_data["loadings"][comp_name].get(feature, 0.0)
                row_loadings.append(f"{val:+.4f}")
            report.append(f"| `{feature}` | " + " | ".join(row_loadings) + " |")
            
        if len(cols) > 10:
            report.append("| ... | " + " | ".join("..." for _ in range(pca_data["num_components"])) + " |")
            report.append(f"\n*(PCA loadings truncated to first 10 features out of {len(cols)} total features)*")
 
        # Feature Importance Ranking (by sum of absolute loadings)
        feature_importance = {}
        for feature in cols:
            total_loading = 0.0
            for idx in range(pca_data["num_components"]):
                comp_name = f"PC{idx + 1}"
                total_loading += abs(pca_data["loadings"][comp_name].get(feature, 0.0))
            feature_importance[feature] = total_loading
        
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_n = min(5, len(sorted_features))
        
        if top_n > 0:
            report.append("\n### Top Features by PCA Importance")
            report.append("Ranked by sum of absolute loadings across all components:")
            report.append("")
            report.append("| Rank | Feature | Importance Score |")
            report.append("| :--- | :--- | :--- |")
            for rank, (feature, score) in enumerate(sorted_features[:top_n], 1):
                report.append(f"| {rank} | `{feature}` | {score:.4f} |")
 
        cum_var = pca_data["cumulative_explained_variance"][-1] if pca_data["cumulative_explained_variance"] else 0.0
        compact_summary = (
            f"## PCA Feature Extraction Complete\n"
            f"- **Components extracted**: {n_components}\n"
            f"- **Cumulative explained variance**: {cum_var*100:.2f}%\n"
            f"- **Top PCA features**: {', '.join(f'`{f}`' for f, s in sorted_features[:3])}"
        )
        return compact_summary, "\n".join(report), None

    def _run_anomaly(self, df: pd.DataFrame, state: Dict[str, Any], n_clusters: int) -> Tuple[str, str, Optional[pd.DataFrame]]:
        anomaly_data = DataAnalytics.anomaly_detection_and_clustering(df, n_clusters)
        
        report = ["## Clustering and Anomaly Detection Summary"]
        report.append("Calculated using standard KMeans clustering and Isolation Forest anomaly prediction (5% contamination rate).")
        report.append("")
        report.append(f"- **KMeans Clusters**:")
        for c, count in anomaly_data["cluster_counts"].items():
            report.append(f"  - Cluster {c}: {count:,} rows")
        report.append("")
        report.append(f"- **Isolation Forest Anomalies**:")
        report.append(f"  - **Detected Anomalies**: {anomaly_data['anomaly_count']:,} rows ({anomaly_data['anomaly_percentage']:.2f}%)")
        report.append(f"  - **Normal Rows**: {len(df) - anomaly_data['anomaly_count']:,} rows")

        outliers = anomaly_data.get("outlier_row_indices", [])
        if outliers:
            report.append(f"\n### Sample Anomalous Row Indices (First 10)")
            report.append(", ".join(f"`{idx}`" for idx in outliers[:10]))
            
            report.append("\n#### Anomalous Rows Preview")
            anom_df = df.iloc[outliers[:5]]
            preview_cols = anom_df.columns[:10]
            truncated_anom_df = anom_df[preview_cols]
            report.append(truncated_anom_df.to_markdown(index=True))
            if len(df.columns) > 10:
                report.append(f"\n*(Anomalous preview table truncated to first 10 columns out of {len(df.columns)} total columns)*")

        # Plot Anomaly clusters projection
        plot_filename = f"{self.base_name}_anomaly_{self.thread_id}.png"
        plot_path = os.path.join(self.workspace_dir, plot_filename)
        try:
            DataAnalytics.plot_anomaly_clusters(df, anomaly_data, plot_path)
            report.append(f"\n### Cluster Projection & Anomalies\n![Anomaly Clusters]({plot_filename})\n")
        except Exception as plot_err:
            logger.warning(f"Failed to plot Anomaly clusters: {plot_err}")

        compact_summary = (
            f"## Clustering & Anomaly Detection Complete\n"
            f"- **KMeans clusters fitted**: {n_clusters}\n"
            f"- **Anomalies detected**: {anomaly_data['anomaly_count']:,} rows ({anomaly_data['anomaly_percentage']:.2f}%)"
        )
        return compact_summary, "\n".join(report), None

    def _run_baseline(self, df: pd.DataFrame, state: Dict[str, Any], target_col: str) -> Tuple[str, str, Optional[pd.DataFrame]]:
        if not target_col or target_col == "None":
            compact_summary = "## Predictive Baseline Bypassed\n- No target variable was selected for training."
            report = "## Predictive Baseline Bypassed\nPredictive baseline modeling was bypassed because no target variable was selected."
            return compact_summary, report, None
            
        try:
            res = DataAnalytics.fit_predictive_baseline(df, target_col)
            score = res["cv_score"]
            metric = res["metric_name"]
            importances = res["importances"]
            
            report_lines = [
                "## Predictive Baseline Modeling",
                f"Fitted a baseline predictive model to target variable `{target_col}`.",
                f"- **Model Type**: {'RandomForestClassifier' if res['is_classification'] else 'RandomForestRegressor'}",
                f"- **Cross-Validated {metric}**: {score:.4f}",
                "",
                "### Feature Importance Rankings"
            ]
            
            report_lines.append("| Feature | Importance Score |")
            report_lines.append("| :--- | :--- |")
            for feat, imp in importances[:10]:
                report_lines.append(f"| `{feat}` | {imp:.4f} |")
                
            if len(importances) > 10:
                report_lines.append("| ... | ... |")
                
            # Plot feature importances
            plot_filename = f"{self.base_name}_baseline_{self.thread_id}.png"
            plot_path = os.path.join(self.workspace_dir, plot_filename)
            try:
                DataAnalytics.plot_feature_importances(importances, plot_path)
                report_lines.append(f"\n### Feature Importances Visualization\n![Feature Importances]({plot_filename})\n")
            except Exception as plot_err:
                logger.warning(f"Failed to plot feature importances: {plot_err}")
                
            top_feat_name = importances[0][0] if importances else 'None'
            top_feat_score = importances[0][1] if importances else 0.0
            compact_summary = (
                f"## Predictive Baseline Complete\n"
                f"- **Target Column**: `{target_col}`\n"
                f"- **Model Performance ({metric})**: {score:.4f}\n"
                f"- **Top Predictor**: `{top_feat_name}` ({top_feat_score:.4f})"
            )
            return compact_summary, "\n".join(report_lines), None
            
        except Exception as e:
            logger.error(f"Error in baseline predictive modeling: {e}")
            compact_summary = f"## Predictive Baseline Failed\n- **Error**: {e}"
            report = f"## Predictive Baseline Failed\n- **Error Details**: {e}"
            return compact_summary, report, None

    # -- Report & Transition ------------------------------------------------

    def _write_cumulative_report(self, state: Dict[str, Any], current_output: str) -> None:
        """Appends or updates the cumulative run report in workspace_files/analysis_report.md."""
        header = f"# CSV Analyst Report: {os.path.basename(self.csv_path)}\n\n"
        
        content = ""
        if os.path.exists(self.report_file):
            try:
                with open(self.report_file, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception:
                pass

        if not content.startswith("# CSV Analyst Report"):
            content = header

        clean_output = current_output.strip()
        if clean_output not in content:
            content += "\n\n---\n\n" + clean_output

        try:
            with open(self.report_file, "w", encoding="utf-8") as f:
                f.write(content)
        except Exception as e:
            logger.error(f"Failed to write cumulative report: {e}")

    def _format_decision_log(self, state: Dict[str, Any]) -> str:
        """Formats the decision log as a compact readable section."""
        log = state.get("decision_log", [])
        if not log:
            return ""
        
        lines = ["\n\n### Decision Log:"]
        for entry in log:
            if isinstance(entry, dict):
                step = entry.get("step", "?")
                param = entry.get("param", "?")
                answer = entry.get("answer", "?")
                by = entry.get("decided_by", "?")
                icon = "User" if by == "user" else "LLM"
                lines.append(f"- [{step}] `{param}` = `{answer}` (by {icon})")
            else:
                # Backward compat with old string format
                lines.append(f"- {entry}")
        return "\n".join(lines)

    def _get_transition_prompt(self, state: Dict[str, Any]) -> str:
        """Formulates a compact next-step suggestion prompt based on pipeline state."""
        current = state["current_step"]
        completed = state["completed_steps"]
        
        if state.get("awaiting_step"):
            step_name = state["awaiting_step"]
            step_display = {"clean": "Data Cleaning", "pca": "PCA", "anomaly": "Anomaly Detection", "baseline": "Baseline Modeling"}.get(step_name, step_name.title())
            return f"PIPELINE_HALTED: Paused at **{step_display}**. Awaiting configuration in Streamlit UI. Do NOT call this tool again."
        elif current == "complete" or "baseline" in completed:
            return (
                f"Pipeline complete! Report: **[Download Full Analysis Report](http://localhost:8000/api/files/{self.base_name}_analysis_report_{self.thread_id}.md)**. "
                f"You can reset the pipeline or ask questions about the data."
            )
        else:
            step_display = {"clean": "Data Cleaning", "outliers": "Outlier Analysis", "pca": "PCA", "anomaly": "Anomaly Detection", "baseline": "Baseline Modeling"}.get(current, current.title())
            return f"Next step: **{step_display}** (`{current}`). Use 'next' to continue."
