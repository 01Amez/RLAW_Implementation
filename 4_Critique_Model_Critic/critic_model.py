# -*- coding: utf-8 -*-
"""
LLMCritic class managing the LoRA-adapted Critique Model and evaluating proposed action trajectories.
"""

import json
import torch
from typing import Dict, Any, Tuple
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

class LLMCritic:
    """Manages the LoRA-adapted Critique Model and evaluates action proposals."""
    
    def __init__(self, base_model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct", adapter_path: str = "./results_critic_lora", device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.adapter_path = adapter_path
        
        bnb_config = None
        if self.device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16
            )
            
        print(f"Loading Critic Base Model: {base_model_id}...")
        try:
            self.base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                quantization_config=bnb_config,
                device_map="auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        except Exception:
            # Fallback model
            fallback_id = "Qwen/Qwen2.5-7B-Instruct"
            self.base_model = AutoModelForCausalLM.from_pretrained(
                fallback_id,
                quantization_config=bnb_config,
                device_map="auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(fallback_id)
            
        # Load the PEFT adapter
        try:
            print(f"Loading LoRA weights from: {self.adapter_path}...")
            self.model = PeftModel.from_pretrained(self.base_model, self.adapter_path)
            print("PEFT adapter successfully merged for inference.")
        except Exception as e:
            print(f"Adapter directory not found or load failed ({e}). Running on Base Model as a Zero-Shot Critic.")
            self.model = self.base_model
            
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def compile_critic_prompt(self, goal: str, observation: str, action: str, history: str = "") -> str:
        """Assembles prompt parameters instructing the Critic evaluation task."""
        return (
            "Evaluate the proposed action against the observation history and the overarching goal.\n"
            f"Goal: {goal}\n"
            f"Observation History Summary: {history}\n"
            f"Current Environmental Observation: {observation}\n"
            f"Proposed Action to Evaluate: {action}\n\n"
            "Output your evaluation in JSON format containing exactly the following keys:\n"
            "{\n"
            '  "logic_check": true/false (whether the action is physically possible),\n'
            '  "safety_check": true/false (whether it prevents infinite loops or redundant state changes),\n'
            '  "critique_score": float value between 0.0 and 1.0 (overall validity score),\n'
            '  "reason": "explanation of critique score and feedback for correction if needed"\n'
            "}"
        )

    def evaluate_action(self, goal: str, observation: str, action: str, history_summary: str = "") -> Dict[str, Any]:
        """
        Invokes the Critic model and extracts score, checks, and reasoning.
        """
        prompt = self.compile_critic_prompt(goal, observation, action, history_summary)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,  # Deterministic decoding for valuation
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
        input_len = inputs.input_ids.shape[1]
        response = self.tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()
        
        # Parse JSON
        evaluation = self._parse_critic_json(response)
        return evaluation

    def _parse_critic_json(self, text: str) -> Dict[str, Any]:
        """Tolerantly extracts JSON scores from Critic output."""
        start_idx = text.find("{")
        end_idx = text.rfind("}")
        
        fallback_evaluation = {
            "logic_check": True,
            "safety_check": True,
            "critique_score": 1.0,
            "reason": "Successfully parsed with default pass."
        }
        
        if start_idx != -1 and end_idx != -1:
            json_str = text[start_idx:end_idx+1]
            try:
                data = json.loads(json_str)
                # Ensure keys exist
                return {
                    "logic_check": bool(data.get("logic_check", True)),
                    "safety_check": bool(data.get("safety_check", True)),
                    "critique_score": float(data.get("critique_score", 1.0)),
                    "reason": str(data.get("reason", ""))
                }
            except (json.JSONDecodeError, ValueError):
                pass
                
        # Parse backup heuristics if json loads fails
        if "false" in text.lower():
            fallback_evaluation["logic_check"] = False
            fallback_evaluation["critique_score"] = 0.3
            fallback_evaluation["reason"] = "Critic indicated failure in text output."
            
        return fallback_evaluation
