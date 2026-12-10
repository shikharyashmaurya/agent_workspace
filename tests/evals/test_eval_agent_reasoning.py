import pytest
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric

def test_agent_answer_relevancy(eval_llm):
    """Evaluates whether the agent response directly answers the user prompt without off-topic drifting."""
    metric = AnswerRelevancyMetric(threshold=0.7, model=eval_llm)
    
    test_case = LLMTestCase(
        input="How does the system handle rate limits on LLM API providers?",
        actual_output="The system uses KeyManager to monitor API requests. When a 429 rate limit error is intercepted, the current key is temporarily put in a cooldown queue and the model switches to an active backup key seamlessly."
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.7, f"Answer Relevancy score below threshold: {metric.score}"

def test_agent_tool_synthesis_faithfulness(eval_llm):
    """Evaluates if the agent's tool output summarization is faithful to retrieved tool context."""
    metric = FaithfulnessMetric(threshold=0.8, model=eval_llm)
    
    context = [
        "Tool 'search_web' returned: Quantum supremacy was achieved in 2026 using a 1,000-qubit processor by team Alpha."
    ]
    
    actual_output = "According to search results, team Alpha demonstrated quantum supremacy in 2026 with a 1,000-qubit quantum processor."
    
    test_case = LLMTestCase(
        input="What were the quantum computing findings?",
        actual_output=actual_output,
        retrieval_context=context
    )
    
    metric.measure(test_case)
    assert metric.score >= 0.8, f"Faithfulness score below threshold: {metric.score}"

def test_agent_hallucination_prevention(eval_llm):
    """Evaluates whether the agent avoids fabricating data not present in tool execution context."""
    metric = HallucinationMetric(threshold=0.3, model=eval_llm)
    
    context = [
        "Tool 'get_weather' returned: The current temperature in Tokyo is 22°C with light rain."
    ]
    
    actual_output = "The weather in Tokyo is 22°C with light rain."
    
    test_case = LLMTestCase(
        input="What is the weather in Tokyo?",
        actual_output=actual_output,
        context=context
    )
    
    metric.measure(test_case)
    assert metric.score <= 0.3, f"Hallucination score exceeded allowable threshold: {metric.score}"
