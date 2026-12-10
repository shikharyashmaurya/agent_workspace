import pytest
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric
)

def test_rag_vault_contextual_precision(eval_llm):
    """Evaluates whether retrieved vector chunks are relevant to the user query."""
    metric = ContextualPrecisionMetric(threshold=0.7, model=eval_llm)
    
    test_case = LLMTestCase(
        input="How are conversation threads persisted in the FastAPI backend?",
        actual_output="Conversation threads are persisted using an asynchronous SQLite checkpointer (aiosqlite) managed by FastAPI.",
        expected_output="FastAPI uses aiosqlite AsyncSqliteSaver to persist conversation state and graph checkpoints.",
        retrieval_context=[
            "FastAPI backend initializes AsyncSqliteSaver checkpointer to persist thread history in chat_history.db.",
            "Streamlit UI communicates with FastAPI using REST endpoints and Server-Sent Events (SSE)."
        ]
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.7, f"Contextual Precision score failed: {metric.score}"

def test_rag_vault_contextual_recall(eval_llm):
    """Evaluates whether retrieved context includes all necessary information to reproduce expected output."""
    metric = ContextualRecallMetric(threshold=0.7, model=eval_llm)
    
    test_case = LLMTestCase(
        input="What tools are available in the local memory vault?",
        actual_output="The memory vault provides tools to save concepts, query vector memories, and ingest document files.",
        expected_output="Memory vault tools include save_to_memory_vault, query_memory_vault, and ingest_document_to_vault.",
        retrieval_context=[
            "Vault tools consist of save_concept/save_to_memory_vault, query_vault/query_memory_vault, and ingest_document to query semantic memories using sqlite-vec."
        ]
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.7, f"Contextual Recall score failed: {metric.score}"

def test_rag_vault_answer_faithfulness(eval_llm):
    """Evaluates whether RAG generated answer is grounded in retrieved memory vault context."""
    metric = FaithfulnessMetric(threshold=0.8, model=eval_llm)
    
    test_case = LLMTestCase(
        input="What anomaly detection algorithms are implemented in CSV analyst?",
        actual_output="CSV analyst implements PCA (Principal Component Analysis), KMeans clustering, and Isolation Forest for tabular anomaly detection.",
        retrieval_context=[
            "The analytics engine package implements outlier processing via IQR and anomaly modeling using PCA, KMeans, and Isolation Forest."
        ]
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.8, f"RAG Faithfulness score failed: {metric.score}"
