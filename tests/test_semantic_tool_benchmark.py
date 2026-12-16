import os
import sys
import json
import pytest
from typing import List, Dict, Any

# Ensure agent/src is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from agents import get_relevant_tools, warmup_tool_embedding_cache, _TOOL_EMBEDDING_CACHE
from tools import ALL_TOOLS


def load_golden_dataset() -> List[Dict[str, Any]]:
    dataset_path = os.path.join(os.path.dirname(__file__), "evals", "golden_tool_dataset.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_run_semantic_tool_benchmark():
    """Runs a comprehensive evaluation of semantic tool routing accuracy against the 68-case golden dataset."""
    golden_data = load_golden_dataset()
    assert len(golden_data) > 0, "Golden dataset is empty!"

    # Ensure embedding cache is warmed up
    warmup_tool_embedding_cache(ALL_TOOLS)

    top1_hits = 0
    top2_hits = 0
    total_queries = len(golden_data)

    tool_metrics: Dict[str, Dict[str, int]] = {}
    failures = []

    print(f"\n======================================================================")
    print(f"       SEMANTIC TOOL ROUTING GOLDEN BENCHMARK (Total: {total_queries})")
    print(f"======================================================================\n")

    for test_case in golden_data:
        tc_id = test_case["id"]
        target_tool = test_case["tool_name"]
        prompt = test_case["prompt"]
        expected_tools = test_case["expected_tools"]

        if target_tool not in tool_metrics:
            tool_metrics[target_tool] = {"total": 0, "top1": 0, "top2": 0}

        tool_metrics[target_tool]["total"] += 1

        selected = get_relevant_tools(prompt)
        selected_names = [getattr(t, "name", str(t)) for t in selected]

        top1_matched = False
        top2_matched = False

        if selected_names and any(exp == selected_names[0] for exp in expected_tools):
            top1_matched = True
            top1_hits += 1
            tool_metrics[target_tool]["top1"] += 1

        if any(exp in selected_names for exp in expected_tools):
            top2_matched = True
            top2_hits += 1
            tool_metrics[target_tool]["top2"] += 1
        else:
            failures.append({
                "id": tc_id,
                "target_tool": target_tool,
                "prompt": prompt,
                "expected": expected_tools,
                "got": selected_names
            })

    top1_acc = (top1_hits / total_queries) * 100.0
    top2_rec = (top2_hits / total_queries) * 100.0

    print(f"{'TOOL NAME':<30} | {'TOTAL':<6} | {'TOP-1 HITS':<10} | {'TOP-2 HITS':<10} | {'RECALL %':<8}")
    print("-" * 75)
    for tool_name, counts in sorted(tool_metrics.items()):
        rec_pct = (counts['top2'] / counts['total']) * 100.0 if counts['total'] > 0 else 0.0
        print(f"{tool_name:<30} | {counts['total']:<6} | {counts['top1']:<10} | {counts['top2']:<10} | {rec_pct:>7.1f}%")

    print("-" * 75)
    print(f"OVERALL SUMMARY:")
    print(f"  - Total Benchmark Queries: {total_queries}")
    print(f"  - Top-1 Accuracy : {top1_hits}/{total_queries} ({top1_acc:.2f}%)")
    print(f"  - Top-2 Recall   : {top2_hits}/{total_queries} ({top2_rec:.2f}%)")

    if failures:
        print(f"\n--- MISCLASSIFICATIONS & FAILURES ({len(failures)}) ---")
        for f in failures:
            print(f"  [{f['id']}] Target: '{f['target_tool']}' | Expected: {f['expected']} | Got: {f['got']}")
            print(f"         Prompt: \"{f['prompt']}\"")

    assert top2_rec >= 90.0, f"Top-2 recall ({top2_rec:.2f}%) fell below 90% threshold!"
