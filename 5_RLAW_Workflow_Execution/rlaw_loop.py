#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 5: RLAW Workflow Execution Loop
This script acts as the main entry point for the RLAW propose-critique-execute loop.
It imports classes from its sub-components and contains a self-contained unit test.
"""

import sys
import os
from typing import Dict, List, Tuple, Any

# Ensure parent directory is in path for relative imports when executed directly
if "../" not in sys.path:
    sys.path.append("../")

try:
    from RLAW_Implementation.2_Graph_Memory_Processor.graph_memory import GraphMemoryManager
    from RLAW_Implementation.3_Model_Inference_Actor.actor_inference import LLMActor
    from RLAW_Implementation.4_Critique_Model_Critic.critic_inference import LLMCritic
    from RLAW_Implementation.5_RLAW_Workflow_Execution.mock_env import MockEnvironment
    from RLAW_Implementation.5_RLAW_Workflow_Execution.rlaw_engine import RLAWExecutionEngine
except ImportError:
    try:
        from RLAW_Implementation.2_Graph_Memory_Processor.memory_manager import GraphMemoryManager
        from RLAW_Implementation.3_Model_Inference_Actor.actor import LLMActor
        from RLAW_Implementation.4_Critique_Model_Critic.critic_model import LLMCritic
        from mock_env import MockEnvironment
        from rlaw_engine import RLAWExecutionEngine
    except ImportError:
        # Fallback local direct folder
        sys.path.append("../2_Graph_Memory_Processor")
        sys.path.append("../3_Model_Inference_Actor")
        sys.path.append("../4_Critique_Model_Critic")
        from graph_memory import GraphMemoryManager
        from actor_inference import LLMActor
        from critic_inference import LLMCritic
        from mock_env import MockEnvironment
        from rlaw_engine import RLAWExecutionEngine

# Expose definitions for external imports
__all__ = ["MockEnvironment", "RLAWExecutionEngine"]

if __name__ == "__main__":
    # Standard unit testing of the loop workflow using mock model generators to ensure safety
    class MockLLMActor(LLMActor):
        def __init__(self):
            print("Loading Mock LLM Actor...")
        def propose_action(self, goal: str, history: List[Dict[str, str]], graph_memory: str) -> Tuple[str, str]:
            # Simulate a flawed proposal on step 2, then correct it
            step_count = len(history)
            if step_count == 0:
                return "I should approach the sink to locate the sponge.", "go to sink"
            elif step_count == 1:
                # Flawed step (proposes taking sponge before washing)
                # If we have received feedback, we propose the correct action
                has_feedback = any("feedback" in h for h in history)
                if has_feedback:
                    return "Correcting based on critique feedback. I must wash the sponge first.", "clean sponge with faucet"
                return "The sponge is in the sink. I should pick it up now.", "take sponge"
            elif step_count == 2:
                return "Now that I have washed the sponge, I can pick it up.", "take sponge"
            else:
                return "Placing the clean sponge on the vanity table to complete the goal.", "place sponge on vanity"
                
    class MockLLMCritic(LLMCritic):
        def __init__(self):
            print("Loading Mock LLM Critic...")
        def evaluate_action(self, goal: str, observation: str, action: str, history_summary: str = "") -> Dict[str, Any]:
            act = action.lower()
            obs = observation.lower()
            # If agent tries to take sponge when dirty, reject it
            if "take sponge" in act and "dirty" in obs:
                return {
                    "logic_check": True,
                    "safety_check": False,
                    "critique_score": 0.35,
                    "reason": "The sponge is dirty. You must clean it before placing it."
                }
            return {
                "logic_check": True,
                "safety_check": True,
                "critique_score": 0.95,
                "reason": "Action is logically valid."
            }

    print("Initializing Mock Agent Loop...")
    actor = MockLLMActor()
    critic = MockLLMCritic()
    memory_manager = GraphMemoryManager(feature_dim=16)
    
    engine = RLAWExecutionEngine(actor, critic, memory_manager, tau=0.70)
    mock_env = MockEnvironment("clean a sponge and place it on the vanity table")
    
    results = engine.run_episode(mock_env.goal, mock_env)
    
    print("\n================ Episode Run Finished ================")
    print(f"Success: {results['success']}")
    print(f"Total Steps Taken: {results['steps']}")
    print(f"Total Critic Rejections: {results['total_rejections']}")
    print("Execution History:")
    for entry in results['history']:
        print(f"  Step {entry['step']}: Action='{entry['action']}' -> Obs='{entry['observation']}'")
