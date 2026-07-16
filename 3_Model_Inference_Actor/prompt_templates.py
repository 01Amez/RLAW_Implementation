# -*- coding: utf-8 -*-
"""
Module containing prompt builders and system instructions for the LLM Actor.
"""

from typing import Dict, List

def build_system_prompt() -> str:
    """Returns the base system instruction directing JSON schema output."""
    return (
        "You are an autonomous agent operating in a partially observable environment. "
        "You are given a Goal. At each step, analyze your observation history and Graph Memory, "
        "formulate a reasoning trace (Thought), and select a single action (Action) in JSON format "
        "exactly as follows:\n"
        "{\n"
        '  "thought": "your logical reasoning about the current state and what to do next",\n'
        '  "action": "your chosen action or tool invocation"\n'
        "}\n"
        "Keep thoughts concise. Do not repeat previous failed actions. Execute only valid actions."
    )
    
def compile_input_prompt(goal: str, history: List[Dict[str, str]], graph_memory: str) -> str:
    """Combines system guidelines, goal specification, GAT memory outputs, and action history."""
    prompt_parts = []
    prompt_parts.append(f"System: {build_system_prompt()}")
    prompt_parts.append(f"Goal: {goal}")
    prompt_parts.append(f"{graph_memory}")
    
    prompt_parts.append("Interaction History:")
    if not history:
        prompt_parts.append("No actions taken yet.")
    for step, entry in enumerate(history):
        prompt_parts.append(f"Step {step+1}:")
        prompt_parts.append(f"  Action Executed: {entry.get('action')}")
        prompt_parts.append(f"  Observation Returned: {entry.get('observation')}")
        if "feedback" in entry:
            prompt_parts.append(f"  Critique Feedback: {entry.get('feedback')}")
            
    prompt_parts.append("\nGenerate your next Thought and Action in JSON format:")
    return "\n".join(prompt_parts)
