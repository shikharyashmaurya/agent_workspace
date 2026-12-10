import pandas as pd
import numpy as np
from typing import Dict, Any

class DataProfiler:
    """Profiles a pandas DataFrame to extract structure, metadata, and quality summaries."""

    @staticmethod
    def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
        """Runs profiling on a dataframe and returns a descriptive summary dictionary."""
        if df is None or df.empty:
            return {
                "num_rows": 0,
                "num_columns": 0,
                "memory_bytes": 0,
                "columns": {}
            }

        num_rows = len(df)
        num_columns = len(df.columns)
        
        # Calculate total memory usage in bytes
        try:
            memory_bytes = int(df.memory_usage(deep=True).sum())
        except Exception:
            memory_bytes = int(df.memory_usage().sum())

        columns_profile = {}
        for col in df.columns:
            series = df[col]
            dtype = str(series.dtype)
            non_null_count = int(series.count())
            null_count = num_rows - non_null_count
            null_percent = float((null_count / num_rows) * 100) if num_rows > 0 else 0.0
            
            try:
                unique_count = int(series.nunique())
            except Exception:
                unique_count = 0

            columns_profile[col] = {
                "dtype": dtype,
                "non_null_count": non_null_count,
                "null_count": null_count,
                "null_percent": null_percent,
                "unique_count": unique_count
            }

        return {
            "num_rows": num_rows,
            "num_columns": num_columns,
            "memory_bytes": memory_bytes,
            "columns": columns_profile
        }

    @staticmethod
    def format_memory(bytes_val: int) -> str:
        """Formats bytes into human readable KB, MB, GB formats."""
        for unit in ['Bytes', 'KB', 'MB', 'GB']:
            if bytes_val < 1024.0:
                return f"{bytes_val:.2f} {unit}"
            bytes_val /= 1024.0
        return f"{bytes_val:.2f} TB"

    @classmethod
    def generate_markdown_report(cls, profile_data: Dict[str, Any], preview_df: pd.DataFrame) -> str:
        """Generates a formatted markdown string of the profiling report."""
        num_rows = profile_data["num_rows"]
        num_cols = profile_data["num_columns"]
        mem_str = cls.format_memory(profile_data["memory_bytes"])

        report = []
        report.append("## Dataset Profiling Report")
        report.append(f"- **Total Rows**: {num_rows:,}")
        report.append(f"- **Total Columns**: {num_cols}")
        report.append(f"- **Estimated Memory**: {mem_str}")
        report.append("")
        report.append("### Column Metadata Summary")
        report.append("| Column Name | Data Type | Non-Null Count | Null Count | Null % | Unique Values |")
        report.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

        cols_list = list(profile_data["columns"].items())
        for col, meta in cols_list[:15]:
            report.append(
                f"| `{col}` | {meta['dtype']} | {meta['non_null_count']:,} | "
                f"{meta['null_count']:,} | {meta['null_percent']:.2f}% | {meta['unique_count']:,} |"
            )
            
        if len(cols_list) > 15:
            report.append("| ... | ... | ... | ... | ... | ... |")
            report.append(f"\n*(Showing metadata for the first 15 columns out of {len(cols_list)} total columns. Full details in Interactive EDA HTML Report)*")

        report.append("")
        report.append("### Data Preview (First 5 Rows)")
        if preview_df is not None and not preview_df.empty:
            # Limit to first 10 columns for preview
            preview_cols = preview_df.columns[:10]
            truncated_df = preview_df[preview_cols]
            report.append(truncated_df.to_markdown(index=False))
            if len(preview_df.columns) > 10:
                report.append(f"\n*(Preview table truncated to first 10 columns out of {len(preview_df.columns)} total columns)*")
        else:
            report.append("*No preview data available.*")

        return "\n".join(report)
