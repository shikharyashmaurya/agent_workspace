import math
from langchain_core.tools import tool
from simpleeval import simple_eval
from .base import logger

# Build a reusable safe evaluator for the calculator tool
_MATH_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "pow": math.pow,
    "abs": abs,
    "round": round,
}
_MATH_NAMES = {
    "pi": math.pi,
    "e": math.e,
}

def safe_eval(expr: str):
    """Safely evaluates a mathematical expression using simpleeval (no Python eval)."""
    try:
        # Replace ^ with ** for exponentiation
        expr_parsed = expr.replace("^", "**")
        result = simple_eval(
            expr_parsed,
            functions=_MATH_FUNCTIONS,
            names=_MATH_NAMES,
        )
        return str(result)
    except Exception as e:
        return f"Error evaluating expression '{expr}': {e}"

@tool
def calculator(expression: str) -> str:
    """Safely calculate mathematical expressions.
    
    Supports basic arithmetic (+, -, *, /, ^/pow) and math functions (sqrt, sin, cos, tan, log, abs, round) 
    and constants (pi, e).
    
    Args:
        expression: The mathematical expression string to calculate (e.g., 'sqrt(16) * 10' or '2^8').
        
    Returns:
        The calculated result as a string or an error message.
    """
    logger.info(f"Executing calculator for expression: '{expression}'")
    return safe_eval(expression)
