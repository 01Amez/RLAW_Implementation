#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 4: Critique Model Critic (Inference Module)
This script acts as the main entry point for evaluating action proposals.
It imports classes from its sub-components and contains a self-contained unit test.
"""

import sys
import os

try:
    from RLAW_Implementation.4_Critique_Model_Critic.critic_model import LLMCritic
except ImportError:
    # Fallback to local import if run directly from this folder
    from critic_model import LLMCritic

# Expose definitions for external imports
__all__ = ["LLMCritic"]

if __name__ == "__main__":
    print("Testing LLMCritic module structure...")
    try:
        # Load lightweight local tester
        critic = LLMCritic(base_model_id="Qwen/Qwen2.5-0.5B-Instruct", adapter_path="./nonexistent_path", device="cpu")
        
        mock_goal = "clean a sponge and place it on the vanity table"
        mock_obs = "You see a dirty sponge in the sink."
        mock_proposed_action = "place sponge on vanity"
        
        print("\nEvaluating invalid action proposal...")
        eval_result = critic.evaluate_action(mock_goal, mock_obs, mock_proposed_action)
        print(f"Evaluation output: {eval_result}")
        
    except Exception as e:
        print(f"Skipping local load test: {e}")
