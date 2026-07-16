# -*- coding: utf-8 -*-
"""
Mock Actor and Critic definitions designed to simulate correct/incorrect trajectory proposals
for checking workflow loops and calculating performance benchmarks.
"""

import sys
from typing import List, Dict, Tuple, Any

# Ensure parent directory is in path for relative imports when executed directly
if "../" not in sys.path:
    sys.path.append("../")

try:
    from RLAW_Implementation.3_Model_Inference_Actor.actor_inference import LLMActor
    from RLAW_Implementation.4_Critique_Model_Critic.critic_inference import LLMCritic
except ImportError:
    try:
        from RLAW_Implementation.3_Model_Inference_Actor.actor import LLMActor
        from RLAW_Implementation.4_Critique_Model_Critic.critic_model import LLMCritic
    except ImportError:
        sys.path.append("../3_Model_Inference_Actor")
        sys.path.append("../4_Critique_Model_Critic")
        try:
            from actor_inference import LLMActor
            from critic_inference import LLMCritic
        except ImportError:
            from actor import LLMActor
            from critic_model import LLMCritic

class MockActorForEval(LLMActor):
    def __init__(self):
        pass
    def propose_action(self, goal: str, history: List[Dict[str, str]], graph_memory: str) -> Tuple[str, str]:
        # Formulates mock actions based on current goal and history length
        hist_len = len(history)
        g = goal.lower()
        has_critic_feedback = any("feedback" in h for h in history)
        
        if "sponge" in g:
            if hist_len == 0:
                return "I must approach the sink.", "go to sink"
            elif hist_len == 1:
                if has_critic_feedback:
                    return "Washing the sponge as suggested.", "clean sponge"
                return "Taking the sponge directly.", "take sponge"  # Critic will catch this dirty pick
            elif hist_len == 2:
                return "Now I will take the washed sponge.", "take sponge"
            else:
                return "Placing the sponge on the vanity.", "place sponge on vanity"
                
        elif "mug" in g:
            if hist_len == 0:
                return "I should pick up the mug.", "take mug"
            elif hist_len == 1:
                # Flawed step: attempts placing in cabinet without opening it first
                if has_critic_feedback:
                    return "Opening the cabinet door first.", "open cabinet"
                return "Putting it directly into the cabinet.", "put mug in cabinet"
            elif hist_len == 2:
                return "Now that it's open, placing the mug inside.", "put mug in cabinet"
            else:
                return "Mug task completed.", "no action"
                
        elif "potato" in g:
            if hist_len == 0:
                return "I should pick up the potato.", "take potato"
            elif hist_len == 1:
                if has_critic_feedback:
                    return "Heating the potato in the microwave.", "heat potato"
                return "Placing the cold potato on counter.", "place potato on counter"  # Critic will reject cold placement
            elif hist_len == 2:
                return "Now placing the hot potato on the counter.", "place potato on counter"
                
        return "Thinking...", "no action"


class MockCriticForEval(LLMCritic):
    def __init__(self):
        pass
    def evaluate_action(self, goal: str, observation: str, action: str, history_summary: str = "") -> Dict[str, Any]:
        act = action.lower()
        obs = observation.lower()
        g = goal.lower()
        
        # Sponge critique
        if "sponge" in g and "take sponge" in act and "clean" not in obs:
            return {
                "logic_check": True,
                "safety_check": False,
                "critique_score": 0.40,
                "reason": "The sponge is currently dirty. Clean it in the faucet first."
            }
        # Mug critique: placing mug in closed cabinet
        if "mug" in g and "put mug in cabinet" in act and "open" not in obs:
            return {
                "logic_check": False,  # Physically impossible to place inside closed cabinet
                "safety_check": True,
                "critique_score": 0.20,
                "reason": "The cabinet is closed. You must open the cabinet before placing the mug inside."
            }
        # Potato critique
        if "potato" in g and "place potato" in act and "hot" not in obs:
            return {
                "logic_check": True,
                "safety_check": False,
                "critique_score": 0.30,
                "reason": "The potato is cold. Heat it in the microwave before placing it."
            }
            
        return {
            "logic_check": True,
            "safety_check": True,
            "critique_score": 0.95,
            "reason": "Valid action pathway."
        }
