# -*- coding: utf-8 -*-
"""
Execution engine for standard ReAct baseline comparison.
"""

import sys
from typing import Dict, List, Tuple, Any

# Ensure parent directory is in path for relative imports when executed directly
if "../" not in sys.path:
    sys.path.append("../")

try:
    from RLAW_Implementation.3_Model_Inference_Actor.actor_inference import LLMActor
    from RLAW_Implementation.5_RLAW_Workflow_Execution.mock_env import MockEnvironment
except ImportError:
    try:
        from RLAW_Implementation.3_Model_Inference_Actor.actor import LLMActor
        from RLAW_Implementation.5_RLAW_Workflow_Execution.mock_env import MockEnvironment
    except ImportError:
        # Local direct folder fallbacks
        sys.path.append("../3_Model_Inference_Actor")
        try:
            from actor_inference import LLMActor
            from mock_env import MockEnvironment
        except ImportError:
            from 3_Model_Inference_Actor.actor_inference import LLMActor
            from mock_env import MockEnvironment

class ReActExecutionEngine:
    """Runs the standard ReAct baseline loop (Thoughts & Actions directly executed)."""
    
    def __init__(self, actor: LLMActor):
        self.actor = actor

    def run_episode(self, goal: str, env: MockEnvironment) -> Dict[str, Any]:
        """Runs a single episode loop without Critic or GAT Memory."""
        print(f"\n--- Starting ReAct Baseline Episode: '{goal}' ---")
        
        history: List[Dict[str, Any]] = []
        obs = env.get_initial_observation()
        done = False
        step = 0
        
        while not done and step < env.max_steps:
            step += 1
            print(f"\n[ReAct Step {step}]")
            print(f"Current Observation: {obs}")
            
            # ReAct compiles a simple linear prompt format without GAT memory
            # The Actor prompt template is formatted directly with history
            thought, action = self.actor.propose_action(goal, history, graph_memory="No Graph Memory.")
            print(f"  > Actor Proposal: Thought: '{thought}' | Action: '{action}'")
            
            # Directly execute without Critic intervention
            obs_next, reward, done = env.step(action)
            
            # Save step results
            history.append({
                "step": step,
                "thought": thought,
                "action": action,
                "observation": obs_next
            })
            
            # Update observation
            obs = obs_next
            
        success = (reward > 0.0)
        return {
            "success": success,
            "steps": step,
            "total_rejections": 0,
            "final_reward": reward,
            "history": history
        }
