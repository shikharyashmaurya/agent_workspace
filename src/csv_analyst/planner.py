import logging
import json
from typing import Dict, Any, List
from langchain_core.messages import SystemMessage, HumanMessage
from key_manager import get_rotatable_llm

logger = logging.getLogger("csv_analyst.planner")

class AnalysisPlanner:
    """Uses LLM to recommend next analysis steps, plan route transitions, or resolve errors/ambiguities."""

    def __init__(self):
        try:
            self.llm = get_rotatable_llm(temperature=0.2, streaming=False)
        except Exception as e:
            logger.warning(f"Could not initialize LLM wrapper in AnalysisPlanner: {e}. Falling back to basic planning.")
            self.llm = None

    def plan_next_steps(
        self, 
        user_query: str, 
        state_summary: Dict[str, Any], 
        error_message: str = ""
    ) -> str:
        """Invokes the LLM to get a structured recommendation or explanation."""
        if not self.llm:
            return (
                "LLM planner unavailable. Recommendation: Verify column types, handle missing values, "
                "and proceed sequentially (clean -> outliers -> pca -> anomaly)."
            )

        system_prompt = (
            "You are an expert data analysis assistant specializing in step-by-step CSV data exploration.\n"
            "Your goal is to guide the user/agent through a rigorous analytical pipeline:\n"
            "Steps: profile -> clean -> outliers -> pca -> anomaly -> complete.\n\n"
            "Given the current pipeline state, metadata, and user query, provide a concise plan (under 200 words):\n"
            "1. Recommend the next step or custom parameters.\n"
            "2. Explain what action to take (e.g. columns to include, handling missing values, scaling).\n"
            "3. If an error is provided, diagnose the cause and suggest how to resolve it."
        )

        # Build context from state
        completed = state_summary.get("completed_steps", [])
        current_step = state_summary.get("current_step", "profile")
        columns_info = state_summary.get("columns", {})
        shape_info = f"{state_summary.get('num_rows', 0)} rows x {state_summary.get('num_columns', 0)} cols"
        
        columns_summary = []
        for col, meta in columns_info.items():
            columns_summary.append(f"- {col}: dtype={meta.get('dtype')}, null_pct={meta.get('null_percent', 0.0):.1f}%")
        cols_text = "\n".join(columns_summary[:15])  # Cap at 15 columns for context size
        if len(columns_summary) > 15:
            cols_text += f"\n... and {len(columns_summary) - 15} more columns."

        human_prompt = (
            f"--- DATASET SUMMARY ---\n"
            f"Shape: {shape_info}\n"
            f"Completed Steps: {completed}\n"
            f"Current Step: {current_step}\n"
            f"Columns:\n{cols_text}\n\n"
            f"--- USER REQUEST ---\n"
            f"'{user_query}'\n\n"
        )

        if error_message:
            human_prompt += f"--- ERROR OCCURRED ---\n{error_message}\n\nPlease help resolve this issue."

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ]
            response = self.llm.invoke(messages)
            return str(response.content)
        except Exception as e:
            logger.error(f"Error calling LLM in AnalysisPlanner: {e}")
            return f"Error occurred during LLM planning: {str(e)}. Please check your dataset format and verify columns."

    def diagnose_and_resolve(
        self,
        step_name: str,
        error_message: str,
        columns_info: Dict[str, Any],
        preview_data: str
    ) -> Dict[str, Any]:
        """Invokes the LLM to get a structured JSON plan to resolve the error or bypass the step."""
        if not self.llm:
            return {
                "diagnosis": "LLM planner unavailable.",
                "action": "bypass",
                "code": "",
                "bypass_reason": f"LLM planner unavailable to diagnose: {error_message}"
            }

        system_prompt = (
            "You are an expert data analysis engine. A step in your pandas data processing pipeline has failed.\n"
            "Your goal is to inspect the error, look at the dataset metadata and preview, and output a valid JSON object explaining how to proceed.\n"
            "The JSON object MUST contain exactly these keys:\n"
            '  - "diagnosis": A brief explanation of why the step failed based on the columns/data.\n'
            '  - "action": Must be either "remediate" or "bypass". Choose "remediate" if the error can be resolved by a standard pandas cleaning step (e.g., handling nulls, formatting data types, scaling, filling NaNs). Choose "bypass" if the step is fundamentally not applicable (e.g., running PCA on a dataset with no numerical columns) or if remediation is not possible.\n'
            '  - "code": If action is "remediate", provide a short, valid Python/pandas code snippet to modify the DataFrame `df`. Assume `df` and `pd` (pandas) are available in the local namespace. The code must modify `df` (e.g., `df["col"] = pd.to_numeric(df["col"], errors="coerce")` or `df.dropna(inplace=True)`). Do NOT output markdown code fences, only output the raw python code. If action is "bypass", this MUST be an empty string.\n'
            '  - "bypass_reason": If action is "bypass", provide a brief explanation of why the step is bypassed. If action is "remediate", this MUST be an empty string.\n\n'
            "CRITICAL: You must return ONLY a raw JSON object. Do not include markdown code fences (like ```json ... ```), surrounding text, or explanation outside the JSON."
        )

        columns_summary = []
        for col, dtype in columns_info.items():
            columns_summary.append(f"- {col}: {dtype}")
        cols_text = "\n".join(columns_summary[:15])
        if len(columns_summary) > 15:
            cols_text += f"\n... and {len(columns_summary) - 15} more columns."

        human_prompt = (
            f"Failed Step: {step_name}\n"
            f"Error Message:\n{error_message[:400]}\n\n"
            f"Dataset Columns & Types:\n{cols_text}\n\n"
            f"Dataset Preview (Max 3 rows):\n{preview_data}\n"
        )

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ]
            response = self.llm.invoke(messages)
            content = str(response.content).strip()
            
            # Clean JSON string in case the LLM ignored formatting rules and wrapped it in markdown code block
            if content.startswith("```"):
                lines = content.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].startswith("```"):
                    lines = lines[:-1]
                content = "\n".join(lines).strip()
                if content.startswith("json"):
                    content = content[4:].strip()
                
            return json.loads(content)
        except Exception as e:
            logger.error(f"Error in diagnose_and_resolve LLM call or JSON parsing: {e}")
            # Fallback to bypass on parse error
            return {
                "diagnosis": f"Failed to parse LLM response or make call: {str(e)}",
                "action": "bypass",
                "code": "",
                "bypass_reason": f"Exception during diagnosis: {str(e)}"
            }

    def make_parameter_decision(
        self,
        step_name: str,
        question: str,
        options: List[Any],
        columns_info: Dict[str, Any],
        decision_log: List[Any]
    ) -> str:
        """Invokes the LLM to choose the best option from a list of options.
        
        Uses compact context: only past Q&A pairs + current question + column schema.
        No bulky profiling data, preview data, or memory stats.
        """
        if not self.llm:
            return str(options[0]) if options else ""

        system_prompt = (
            "You are an expert data analysis engine. A decision needs to be made for a step in your pandas data processing pipeline.\n"
            "Your goal is to inspect the question, the available options, the column schema, and past decisions, and choose the single best option.\n"
            "CRITICAL: You must return ONLY the raw option value itself from the list of available options. Do not include quotes, markdown formatting, explanation, or extra characters."
        )

        # Compact column schema: just name and type
        columns_summary = []
        for col, dtype in columns_info.items():
            columns_summary.append(f"- {col}: {dtype}")
        cols_text = "\n".join(columns_summary[:15])
        if len(columns_summary) > 15:
            cols_text += f"\n... and {len(columns_summary) - 15} more columns."

        # Compact past decision log: just Q -> A pairs
        log_lines = []
        if decision_log:
            for entry in decision_log:
                if isinstance(entry, dict):
                    q = entry.get("question", "?")
                    a = entry.get("answer", "?")
                    by = entry.get("decided_by", "?")
                    log_lines.append(f"- [{entry.get('step', '?')}] \"{q}\" -> {a} (by {by})")
                else:
                    log_lines.append(f"- {entry}")
        log_text = "\n".join(log_lines) if log_lines else "No prior decisions made."

        human_prompt = (
            f"Step: {step_name}\n"
            f"Question: {question}\n"
            f"Available Options: {options}\n\n"
            f"Column Schema:\n{cols_text}\n\n"
            f"Past Decisions:\n{log_text}\n"
        )

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ]
            response = self.llm.invoke(messages)
            content = str(response.content).strip()
            
            # Clean formatting if any
            content = content.replace("'", "").replace('"', "").replace("`", "")
            for opt in options:
                if content.lower() == str(opt).lower() or content.lower() in str(opt).lower() or str(opt).lower() in content.lower():
                    return str(opt)
            return str(options[0]) if options else content
        except Exception as e:
            logger.error(f"Error in make_parameter_decision LLM call: {e}")
            return str(options[0]) if options else ""
