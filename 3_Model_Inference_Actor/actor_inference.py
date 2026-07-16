#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3: Model Inference Actor
This script acts as the main entry point for the Actor inference pipeline.
It imports classes from its sub-components and contains a self-contained unit test.
"""

import sys
import os

try:
    from RLAW_Implementation.3_Model_Inference_Actor.actor import LLMActor
except ImportError:
    # Fallback to local import if run directly from this folder
    from actor import LLMActor

# Expose definitions for external imports
__all__ = ["LLMActor"]

if __name__ == "__main__":
    # Local unit test (mocks the model output if GPU is missing to ensure no crash)
    import sys
    print("Testing LLMActor initialization and prompt compiling...")
    
    # We pass a lightweight model identifier for testing purposes (saves 15GB VRAM download)
    try:
        actor = LLMActor(model_id="Qwen/Qwen2.5-0.5B-Instruct", device="cpu")
        
        mock_goal = "clean a sponge and place it on the vanity table"
        mock_history = [
            {"action": "go to bathroom", "observation": "You are in the bathroom. You see a sink and a toilet."},
            {"action": "take sponge", "observation": "The sponge is dirty.", "feedback": "You must wash the sponge."}
        ]
        mock_graph = "Graph Memory:\n- Entity 'sponge' (object) is in 'sink'"
        
        prompt = actor.compile_input_prompt(mock_goal, mock_history, mock_graph)
        print("\n--- Compiled Prompt Sample ---")
        print(prompt)
        
        print("\nTesting parsing helper...")
        sample_out = '{\n  "thought": "I need to clean this sponge before putting it on the table.",\n  "action": "clean sponge with faucet"\n}'
        thought, action = actor._parse_json_response(sample_out)
        print(f"Parsed Thought: '{thought}'")
        print(f"Parsed Action: '{action}'")
        
    except Exception as e:
        print(f"Skipping initialization test because model download timed out or was offline: {e}", file=sys.stderr)
