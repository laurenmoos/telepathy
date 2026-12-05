"""Historical Lean prompts used to identify saved runs."""
from .task import TASK_PROMPT

REPLY_PREFIX = "```lean\n"


# Preserve the original prompt identity for existing runs and caches.
DEFAULT_PROMPTS = {
    "construct": (
        "Write a short activation-steering program in one or two statements. It changes model activations while the solver answers the puzzle.\n"
        "Use only assignments to token vectors and top-level write calls. Include at least one write.\n"
        "read(\"feature\") returns a token vector. write(\"feature\", amount) accepts a scalar or a token vector.\n"
        "Copy exact quoted feature names from the list, including @layer. Read from the write layer or an earlier layer.\n"
        "For token-dependent amounts use a length-preserving list comprehension with arithmetic (+, -, *, /) or comparisons.\n"
        "Choose the features and amounts yourself. Return only code, with no comments, functions, loops, or bitwise operators."
    ),
    "prover": TASK_PROMPT,
    "feedback": "Program {name}:\n{source}\nProof it produced:\n{output}\nLean {verdict}:\n{diagnostic}",
    "writer": (
        "Lean theorem:\n{statement}\n\n{programs}\n\nFeatures: {features}\n"
        "Use read, write, arithmetic, assignments and length-preserving list comprehensions. "
        "A write can read its own or an earlier layer.\n{task}"
    ),
    "mutation": (
        "Revise program A to improve its Lean result. Return only SEARCH/REPLACE blocks. "
        "Copy each SEARCH span exactly from program A. It must match once, and spans cannot overlap. "
        "An empty REPLACE deletes the span.\nFormat:\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE"
    ),
    "crossover": (
        "Merge these two programs into one. If they write different features, keep a write target from "
        "each program in the result. Return the complete merged Python program in one code block.\n"
        "To route between parents, use complementary per-token amounts, not an if statement. Example:\n"
        "gate = [x > 0 for x in read('context')]\n"
        "write('A', [1.0 if flag else 0 for flag in gate])\n"
        "write('B', [0 if flag else 1.0 for flag in gate])\n"
        "Replace the example names with listed features. Read the gate at or before both write layers."
    ),
}
