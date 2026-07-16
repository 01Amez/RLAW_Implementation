#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 5: ReAct Workflow Execution Loop (Baseline Configuration)
This script acts as the main entry point for the standard ReAct baseline comparison.
It imports classes from its sub-components and contains a self-contained unit test.
"""

import sys
import os
from typing import Dict, List, Tuple, Any

# Ensure parent directory is in path for relative imports when executed directly
if "../" not in sys.path:
    sys.path.append("../")

try:
    from RLAW_Implementation.3_Model_Inference_Actor.actor_inference import LLMActor
    from RLAW_Implementation.5_RLAW_Workflow_Execution.mock_env import MockEnvironment
    from RLAW_Implementation.5_RLAW_Workflow_Execution.react_engine import ReActExecutionEngine
except ImportError:
    try:
        from RLAW_Implementation.3_Model_Inference_Actor.actor import LLMActor
        from mock_env import MockEnvironment
        from react_engine import ReActExecutionEngine
    except ImportError:
        # Fallback local direct folder
        sys.path.append("../3_Model_Inference_Actor")
        from actor_inference import LLMActor
        from mock_env import MockEnvironment
        from react_engine import ReActExecutionEngine

# Expose definitions for external imports
__all__ = ["ReActExecutionEngine"]

if __name__ == "__main__":
    # Test block using mock Actor to show loop execution path
    class MockReActActor(LLMActor):
        def __init__(self):
            print("Loading Mock ReAct Actor...")
        def propose_action(self, goal: str, history: List[Dict[str, str]], graph_memory: str) -> Tuple[str, str]:
            step_count = len(history)
            if step_count == 0:
                return "I should approach the sink to find the sponge.", "go to sink"
            elif step_count == 1:
                # ReAct proposes taking sponge, but since it has no critique, it executes immediately.
                # The environment returns 'The sponge is dirty' which is saved in history.
                return "The sponge is in the sink. I should take it.", "take sponge"
            elif step_count == 2:
                # ReAct frequently falls into infinite loop or invalid transitions
                return "I have the sponge. I will place it on the vanity.", "place sponge on vanity"
            else:
                return "Repeating failed action because of compounding error.", "place sponge on vanity"
                
    actor = MockReActActor()
    engine = ReActExecutionEngine(actor)
    mock_env = MockEnvironment("clean a sponge and place it on the vanity table")
    
    results = engine.run_episode(mock_env.goal, mock_env)
    
    print("\n================ Episode Run Finished ================")
    print(f"Success: {results['success']} (Expected: False because it placed a dirty sponge)")
    print(f"Total Steps Taken: {results['steps']}")
    print("Execution History:")
    for entry in results['history']:
        print(f"  Step {entry['step']}: Action='{entry['action']}' -> Obs='{entry['observation']}'")
