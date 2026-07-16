# -*- coding: utf-8 -*-
"""
Mock datasets representing the format of actual ALFWorld and WebShop benchmarks.
"""

from typing import Dict, List, Any

MOCK_ALFWORLD_DATA: List[Dict[str, Any]] = [
    {
        "task_id": "alfworld_task_1",
        "task_type": "Clean and Place",
        "goal": "clean a sponge and place it on the vanity table",
        "scene_id": "bathroom_02",
        "objects": ["sponge", "sink", "faucet", "vanity table", "toilet", "cabinet"],
        "difficulty": "Medium",
        "unseen": True
    },
    {
        "task_id": "alfworld_task_2",
        "task_type": "Pick and Place",
        "goal": "put a clean mug in the cabinet",
        "scene_id": "kitchen_15",
        "objects": ["mug", "cabinet", "faucet", "countertop", "fridge"],
        "difficulty": "Easy",
        "unseen": False
    },
    {
        "task_id": "alfworld_task_3",
        "task_type": "Examine in Light",
        "goal": "look at a book under the desk lamp",
        "scene_id": "bedroom_08",
        "objects": ["book", "desk", "desk lamp", "bed", "drawer"],
        "difficulty": "Medium",
        "unseen": True
    },
    {
        "task_id": "alfworld_task_4",
        "task_type": "Heat and Place",
        "goal": "heat a potato and put it on the counter",
        "scene_id": "kitchen_04",
        "objects": ["potato", "microwave", "countertop", "sink"],
        "difficulty": "Hard",
        "unseen": True
    },
    {
        "task_id": "alfworld_task_5",
        "task_type": "Cool and Place",
        "goal": "cool an apple and place it on the dining table",
        "scene_id": "kitchen_11",
        "objects": ["apple", "fridge", "dining table", "cabinet"],
        "difficulty": "Hard",
        "unseen": False
    },
    {
        "task_id": "alfworld_task_6",
        "task_type": "Stack and Place",
        "goal": "stack two bowls on the shelf",
        "scene_id": "kitchen_29",
        "objects": ["bowl_1", "bowl_2", "shelf", "countertop"],
        "difficulty": "Hard",
        "unseen": True
    }
]

MOCK_WEBSHOP_DATA: List[Dict[str, Any]] = [
    {
        "query_id": "webshop_q_1",
        "query": "Find me a red, noise-canceling wireless headphone under $50",
        "attributes": {"color": "red", "feature": "noise-canceling", "connection": "wireless"},
        "max_price": 50.0,
        "optimal_product_id": "prod_headphone_09"
    },
    {
        "query_id": "webshop_q_2",
        "query": "Looking for a 100% cotton blue medium size t-shirt",
        "attributes": {"material": "cotton", "color": "blue", "size": "medium"},
        "max_price": 30.0,
        "optimal_product_id": "prod_shirt_102"
    },
    {
        "query_id": "webshop_q_3",
        "query": "Waterproof running shoes size 10 black",
        "attributes": {"feature": "waterproof", "activity": "running", "size": "10", "color": "black"},
        "max_price": 120.0,
        "optimal_product_id": "prod_shoes_55"
    }
]
