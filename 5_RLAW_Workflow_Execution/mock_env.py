# -*- coding: utf-8 -*-
"""
Mock environment state machine simulating household tasks like cleaning a sponge and placing it.
"""

from typing import Tuple

class MockEnvironment:
    """Simulates an interactive ALFWorld/WebShop environment state machine for validation."""
    
    def __init__(self, goal: str):
        self.goal = goal.lower()
        self.steps_taken = 0
        self.max_steps = 50
        self.state = {
            "sponge_location": "sink",
            "sponge_state": "dirty",
            "agent_location": "kitchen_entry",
            "sponge_held": False
        }
        
    def get_initial_observation(self) -> str:
        return "You are in the bathroom. You see a sink containing a dirty sponge, a faucet, and a vanity table."
        
    def step(self, action: str) -> Tuple[str, float, bool]:
        """
        Executes action and returns (observation, environment_reward, done).
        Supports simple simulation of the 'sponge clean and place' task.
        """
        self.steps_taken += 1
        act = action.lower().strip()
        
        # Check step budget
        if self.steps_taken >= self.max_steps:
            return "Time limit exceeded. Task failed.", 0.0, True
            
        # Navigation logic
        if "go to sink" in act or "approach sink" in act:
            self.state["agent_location"] = "sink"
            return "You are at the sink. You see a faucet and a dirty sponge.", 0.0, False
            
        # Cleaning logic
        elif "clean sponge" in act or "wash sponge" in act:
            if self.state["agent_location"] != "sink":
                return "You cannot reach the faucet. Approach the sink first.", 0.0, False
            self.state["sponge_state"] = "clean"
            return "You turn on the faucet. The sponge is now clean.", 0.0, False
            
        # Take logic
        elif "take sponge" in act or "pick up sponge" in act:
            if self.state["agent_location"] != "sink":
                return "The sponge is too far away. Go to the sink first.", 0.0, False
            self.state["sponge_held"] = True
            return "You pick up the clean sponge." if self.state["sponge_state"] == "clean" else "You pick up the dirty sponge.", 0.0, False
            
        # Placement logic (Success condition)
        elif "place sponge" in act or "put sponge on vanity" in act:
            if not self.state["sponge_held"]:
                return "You are not holding the sponge.", 0.0, False
            if self.state["sponge_state"] != "clean":
                return "You place the dirty sponge on the vanity. Goal requires a clean sponge.", 0.0, False
            # SUCCESS
            return "You place the clean sponge on the vanity table. Task successfully accomplished!", 1.0, True
            
        # Fallback for invalid commands
        return f"Nothing happens after executing: '{action}'. Command is invalid in this state.", 0.0, False
