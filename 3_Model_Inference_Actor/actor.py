# -*- coding: utf-8 -*-
"""
LLMActor class implementing 4-bit quantized model initialization, prompt formatting,
and inference logic for action planning.
"""

import torch
from typing import Dict, List, Tuple, Any
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

try:
    from RLAW_Implementation.3_Model_Inference_Actor.prompt_templates import build_system_prompt, compile_input_prompt
    from RLAW_Implementation.3_Model_Inference_Actor.json_parser import parse_json_response
except ImportError:
    from prompt_templates import build_system_prompt, compile_input_prompt
    from json_parser import parse_json_response

class LLMActor:
    """Manages 4-bit quantized LLaMA-3 Actor inference and prompt formatting."""
    
    def __init__(self, model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct", device: str = "cuda"):
        self.model_id = model_id
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # Configure 4-bit quantization as described in Section 3.4 of the research paper
        self.bnb_config = None
        if self.device == "cuda":
            self.bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16
            )
            
        print(f"Initializing Tokenizer for: {self.model_id}...")
        # Fallback to a publicly accessible replica model if Llama 3 access is restricted during local execution
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        except Exception:
            # Safe open fallback model
            self.model_id = "Qwen/Qwen2.5-7B-Instruct"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        print(f"Loading Actor Model ({self.model_id}) on {self.device}...")
        if self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                quantization_config=self.bnb_config,
                device_map="auto"
            )
        else:
            # CPU execution (for local syntax verification / low-resource testing)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                device_map="cpu",
                torch_dtype=torch.float32
            )
            
        # Ensure padding token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def build_system_prompt(self) -> str:
        """Returns the base system instruction directing JSON schema output."""
        return build_system_prompt()

    def compile_input_prompt(self, goal: str, history: List[Dict[str, str]], graph_memory: str) -> str:
        """Combines system guidelines, goal specification, GAT memory outputs, and action history."""
        return compile_input_prompt(goal, history, graph_memory)

    def propose_action(self, goal: str, history: List[Dict[str, str]], graph_memory: str) -> Tuple[str, str]:
        """
        Runs model inference to generate candidate thought and action.
        Uses T=0.2, top-p=0.90 for controlled exploration.
        """
        prompt = self.compile_input_prompt(goal, history, graph_memory)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generation configuration
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.2,
                top_p=0.90,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
        # Decode only the generated tokens
        input_len = inputs.input_ids.shape[1]
        generated_tokens = outputs[0][input_len:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        # Parse output JSON
        thought, action = self._parse_json_response(response)
        return thought, action

    def _parse_json_response(self, text: str) -> Tuple[str, str]:
        """Tolerantly parses JSON blocks from model outputs."""
        return parse_json_response(text)
