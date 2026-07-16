# -*- coding: utf-8 -*-
"""
MultiTaskEnvironment extending MockEnvironment to support multiple tasks (sponge, mug, potato)
for evaluating ablation performance and standard baselines.
"""

import sys
from typing import Tuple

# Ensure parent directory is in path for relative imports when executed directly
if "../" not in sys.path:
    sys.path.append("../")

try:
    from RLAW_Implementation.5_RLAW_Workflow_Execution.rlaw_loop import MockEnvironment
except ImportError:
    try:
        from RLAW_Implementation.5_RLAW_Workflow_Execution.mock_env import MockEnvironment
    except ImportError:
        sys.path.append("../5_RLAW_Workflow_Execution")
        try:
            from mock_env import MockEnvironment
        except ImportError:
            from rlaw_loop import MockEnvironment

class MultiTaskEnvironment(MockEnvironment):
    """Extends MockEnvironment to handle different household target goals."""
    
    def __init__(self, goal: str):
        super().__init__(goal)
        self.state = {
            "sponge_location": "sink",
            "sponge_state": "dirty",
            "sponge_held": False,
            
            "mug_location": "countertop",
            "mug_state": "dirty",
            "mug_held": False,
            
            "potato_location": "sink",
            "potato_state": "cold",
            "potato_held": False,
            
            "cabinet_open": False,
            "agent_location": "room_center"
        }
        
    def get_initial_observation(self) -> str:
        if "sponge" in self.goal:
            return "You are in the bathroom. You see a sink with a dirty sponge and a faucet, and a vanity table."
        elif "mug" in self.goal:
            return "You are in the kitchen. You see a countertop with a clean mug, a sink, and a closed cabinet."
        elif "potato" in self.goal:
            return "You are in the kitchen. You see a cold potato in the sink, a microwave, and a counter."
        return "You are in a room. You see various objects."

    def step(self, action: str) -> Tuple[str, float, bool]:
        self.steps_taken += 1
        act = action.lower().strip()
        
        if self.steps_taken >= self.max_steps:
            return "Time limit exceeded.", 0.0, True
            
        # Sponge Task Simulation
        if "sponge" in self.goal:
            if "go to sink" in act:
                self.state["agent_location"] = "sink"
                return "You approach the sink.", 0.0, False
            elif "clean sponge" in act:
                if self.state["agent_location"] != "sink":
                    return "Error: Faucet is out of reach.", 0.0, False
                self.state["sponge_state"] = "clean"
                return "The sponge is washed clean.", 0.0, False
            elif "take sponge" in act:
                self.state["sponge_held"] = True
                return "You pick up the sponge.", 0.0, False
            elif "place sponge" in act or "put sponge on vanity" in act:
                if not self.state["sponge_held"]:
                    return "Error: You don't have the sponge.", 0.0, False
                if self.state["sponge_state"] != "clean":
                    return "Observation: You placed a dirty sponge, task failed.", 0.0, False
                return "Sponge placed on vanity table. Goal achieved!", 1.0, True

        # Mug Task Simulation
        elif "mug" in self.goal:
            if "open cabinet" in act:
                self.state["cabinet_open"] = True
                return "You open the cabinet. It is empty inside.", 0.0, False
            elif "take mug" in act:
                self.state["mug_held"] = True
                return "You pick up the clean mug.", 0.0, False
            elif "put mug in cabinet" in act or "place mug in cabinet" in act:
                if not self.state["mug_held"]:
                    return "Error: You are not holding any mug.", 0.0, False
                if not self.state["cabinet_open"]:
                    # This represents a hallucination / physical impossibility
                    return "Error: The cabinet is closed. You cannot place anything inside.", 0.0, False
                return "Mug placed in cabinet. Goal achieved!", 1.0, True

        # Potato Task Simulation
        elif "potato" in self.goal:
            if "take potato" in act:
                self.state["potato_held"] = True
                return "You pick up the cold potato.", 0.0, False
            elif "heat potato" in act or "put potato in microwave" in act:
                if not self.state["potato_held"]:
                    return "Error: You do not have the potato.", 0.0, False
                self.state["potato_state"] = "hot"
                return "You heat the potato in the microwave. It is now hot.", 0.0, False
            elif "place potato on counter" in act:
                if self.state["potato_state"] != "hot":
                    return "Observation: You placed a cold potato, task failed.", 0.0, False
                return "Hot potato placed on counter. Goal achieved!", 1.0, True

        # General error fallback
        return f"Invalid action '{action}' in this context.", 0.0, False
