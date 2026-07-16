# -*- coding: utf-8 -*-
"""
Synthetic dataset generator for testing and dry-running Critic LoRA fine-tuning.
"""

import torch
from datasets import Dataset

def random_choice(lst):
    # Safe custom implementation of random choice
    idx = int(torch.randint(0, len(lst), (1,)).item())
    return lst[idx]

def generate_mock_critique_dataset(num_samples: int = 100) -> Dataset:
    """Generates synthetic critique samples for testing the training code syntax."""
    samples = []
    goals = [
        "clean a sponge and place it on the vanity table",
        "put a clean mug in the cabinet",
        "heat a potato and put it on the counter"
    ]
    actions = [
        "take sponge from sink",
        "place sponge on vanity",
        "clean sponge with faucet",
        "open cabinet",
        "heat potato in microwave"
    ]
    observations = [
        "You are in the bathroom. The sponge is dirty.",
        "You see a dirty sponge on the counter.",
        "The microwave is empty and open."
    ]
    
    for i in range(num_samples):
        goal = random_choice(goals)
        action = random_choice(actions)
        obs = random_choice(observations)
        
        # Decide if this is a logically sound action
        is_logical = True
        score = 0.95
        reason = "The action is appropriate and helps achieve the goal."
        
        if "sponge" in action and "vanity" in action and "dirty" in obs:
            is_logical = False
            score = 0.25
            reason = "The sponge is dirty. You must wash the sponge in the faucet before placing it on the vanity table."
            
        instruction = (
            "Evaluate the proposed action against the observation history and the overarching goal. "
            f"Goal: {goal}\nObservation: {obs}\nAction: {action}"
        )
        
        response = (
            "{\n"
            f'  "logic_check": {str(is_logical).lower()},\n'
            f'  "safety_check": true,\n'
            f'  "critique_score": {score},\n'
            f'  "reason": "{reason}"\n'
            "}"
        )
        
        # SFT format
        text = f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
        samples.append({"text": text})
        
    return Dataset.from_list(samples)
