# -*- coding: utf-8 -*-
"""
Robust JSON parsing utility for extracting structured thoughts and actions from LLM responses.
"""

import json
from typing import Tuple

def parse_json_response(text: str) -> Tuple[str, str]:
    """Tolerantly parses JSON blocks from model outputs."""
    # Simple heuristic to extract JSON substring if model embeds it in conversational wrapper
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    
    if start_idx != -1 and end_idx != -1:
        json_str = text[start_idx:end_idx+1]
        try:
            data = json.loads(json_str)
            return data.get("thought", ""), data.get("action", "")
        except json.JSONDecodeError:
            pass
            
    # Fallback regex-like parse if model returns malformed JSON
    thought = "Failed to parse structured thought."
    action = text.strip().split("\n")[0]
    if "action" in text.lower():
        for line in text.split("\n"):
            if '"action"' in line or '"Action"' in line:
                parts = line.split(":")
                if len(parts) >= 2:
                    action = parts[1].replace('"', '').replace(',', '').strip()
            if '"thought"' in line or '"Thought"' in line:
                parts = line.split(":")
                if len(parts) >= 2:
                    thought = parts[1].replace('"', '').replace(',', '').strip()
                    
    return thought, action
