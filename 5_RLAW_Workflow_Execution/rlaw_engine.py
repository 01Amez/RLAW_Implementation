# -*- coding: utf-8 -*-
"""
Execution engine orchestrating the propose-critique-regenerate-execute loop (RLAW).
"""

import sys
from typing import Dict, List, Tuple, Any

# Ensure parent directory is in path for relative imports when executed directly
if "../" not in sys.path:
    sys.path.append("../")

try:
    from RLAW_Implementation.2_Graph_Memory_Processor.graph_memory import GraphMemoryManager
    from RLAW_Implementation.3_Model_Inference_Actor.actor_inference import LLMActor
    from RLAW_Implementation.4_Critique_Model_Critic.critic_inference import LLMCritic
    from RLAW_Implementation.5_RLAW_Workflow_Execution.mock_env import MockEnvironment
except ImportError:
    try:
        from RLAW_Implementation.2_Graph_Memory_Processor.memory_manager import GraphMemoryManager
        from RLAW_Implementation.3_Model_Inference_Actor.actor import LLMActor
        from RLAW_Implementation.4_Critique_Model_Critic.critic_model import LLMCritic
        from RLAW_Implementation.5_RLAW_Workflow_Execution.mock_env import MockEnvironment
    except ImportError:
        # Local direct folder fallbacks
        sys.path.append("../2_Graph_Memory_Processor")
        sys.path.append("../3_Model_Inference_Actor")
        sys.path.append("../4_Critique_Model_Critic")
        try:
            from graph_memory import GraphMemoryManager
            from actor_inference import LLMActor
            from critic_inference import LLMCritic
            from mock_env import MockEnvironment
        except ImportError:
            # Fallback if imported from parent directory directly
            from 2_Graph_Memory_Processor.graph_memory import GraphMemoryManager
            from 3_Model_Inference_Actor.actor_inference import LLMActor
            from 4_Critique_Model_Critic.critic_inference import LLMCritic
            from mock_env import MockEnvironment

class RLAWExecutionEngine:
    """Runs the main propose-critique-execute evaluation loop."""
    
    def __init__(self, actor: LLMActor, critic: LLMCritic, memory_manager: GraphMemoryManager, tau: float = 0.70):
        self.actor = actor
        self.critic = critic
        self.memory = memory_manager
        self.tau = tau
        self.max_regenerations = 3

    def run_episode(self, goal: str, env: MockEnvironment) -> Dict[str, Any]:
        """Runs a single episode loop up to maximum environment steps."""
        print(f"\n--- Starting Episode: '{goal}' ---")
        
        history: List[Dict[str, Any]] = []  # Logs actions and successful observations
        obs = env.get_initial_observation()
        done = False
        step = 0
        total_rejections = 0
        
        while not done and step < env.max_steps:
            step += 1
            print(f"\n[Environment Step {step}]")
            print(f"Current Observation: {obs}")
            
            # 1. Update Graph Memory with observation
            prev_action = history[-1]["action"] if history else ""
            self.memory.update_memory_from_observation(obs, prev_action)
            serialized_memory = self.memory.serialize_graph_to_text()
            
            # 2. Propose-Critique-Regenerate Loop (System 2 Thinking)
            action_accepted = False
            chosen_thought = ""
            chosen_action = ""
            
            # Create a temporary local history mapping containing the current step's regeneration feedback
            local_history = list(history)
            
            for regen in range(self.max_regenerations):
                # Request proposal from Actor
                thought, action = self.actor.propose_action(goal, local_history, serialized_memory)
                print(f"  > Actor Proposal (Try {regen+1}): Thought: '{thought}' | Action: '{action}'")
                
                # Check proposed action using Critic
                evaluation = self.critic.evaluate_action(goal, obs, action)
                score = evaluation["critique_score"]
                reason = evaluation["reason"]
                passed = (score >= self.tau) and evaluation["logic_check"] and evaluation["safety_check"]
                
                if passed:
                    print(f"  > Critic: PASS (Score={score:.2f})")
                    chosen_thought = thought
                    chosen_action = action
                    action_accepted = True
                    break
                else:
                    print(f"  > Critic: REJECT (Score={score:.2f}) Reason: '{reason}'")
                    total_rejections += 1
                    
                    # Store feedback log and feed it back to local history for next try
                    feedback_entry = {
                        "action": action,
                        "observation": obs,
                        "feedback": f"Rejected by Critic. Reason: {reason}"
                    }
                    local_history.append(feedback_entry)
            
            # Fallback if all regenerations are rejected: execute the last proposed action
            if not action_accepted:
                print("  > Warning: Reached max regenerations without Critic approval. Proceeding with last action.")
                chosen_thought = thought
                chosen_action = action
                
            # 3. Execute approved action in environment
            obs_next, reward, done = env.step(chosen_action)
            
            # Save step results
            history.append({
                "step": step,
                "thought": chosen_thought,
                "action": chosen_action,
                "observation": obs_next
            })
            
            # Update observation
            obs = obs_next
            
        success = (reward > 0.0)
        return {
            "success": success,
            "steps": step,
            "total_rejections": total_rejections,
            "final_reward": reward,
            "history": history
        }
