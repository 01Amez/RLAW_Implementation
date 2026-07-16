# -*- coding: utf-8 -*-
"""
Module containing the DatasetAnalyzer class for compiling statistics on ALFWorld and WebShop benchmarks.
"""

from typing import Dict, List, Any

class DatasetAnalyzer:
    """Manages the parsing, filtering, and statistical analysis of experimental datasets."""
    
    def __init__(self, alfworld_data: List[Dict[str, Any]], webshop_data: List[Dict[str, Any]]):
        self.alfworld_data = alfworld_data
        self.webshop_data = webshop_data
        
    def analyze_alfworld(self) -> Dict[str, Any]:
        """Computes statistical metrics for the ALFWorld simulated environment."""
        total_tasks = len(self.alfworld_data)
        unseen_count = sum(1 for t in self.alfworld_data if t["unseen"])
        seen_count = total_tasks - unseen_count
        
        # Categorize by task type
        task_types: Dict[str, int] = {}
        for task in self.alfworld_data:
            ttype = task["task_type"]
            task_types[ttype] = task_types.get(ttype, 0) + 1
            
        # Calculate average words per goal
        total_words = sum(len(t["goal"].split()) for t in self.alfworld_data)
        avg_goal_words = total_words / total_tasks if total_tasks > 0 else 0.0
        
        # Calculate average number of unique interactive objects in scenes
        total_objects = sum(len(t["objects"]) for t in self.alfworld_data)
        avg_scene_objects = total_objects / total_tasks if total_tasks > 0 else 0.0

        return {
            "total_tasks": total_tasks,
            "seen_environments": seen_count,
            "unseen_environments": unseen_count,
            "task_type_distribution": task_types,
            "avg_goal_word_length": round(avg_goal_words, 2),
            "avg_objects_per_scene": round(avg_scene_objects, 2)
        }

    def analyze_webshop(self) -> Dict[str, Any]:
        """Computes statistical metrics for the WebShop online navigation benchmark."""
        total_queries = len(self.webshop_data)
        
        # Average length of search query
        total_words = sum(len(q["query"].split()) for q in self.webshop_data)
        avg_query_words = total_words / total_queries if total_queries > 0 else 0.0
        
        # Average key attributes requested by users
        total_attributes = sum(len(q["attributes"]) for q in self.webshop_data)
        avg_attributes_per_query = total_attributes / total_queries if total_queries > 0 else 0.0
        
        return {
            "total_queries": total_queries,
            "avg_query_word_length": round(avg_query_words, 2),
            "avg_attributes_per_query": round(avg_attributes_per_query, 2)
        }
        
    def summary_report(self):
        """Prints a comprehensive dataset analysis report."""
        alf_stats = self.analyze_alfworld()
        web_stats = self.analyze_webshop()
        
        print("====================================================")
        print("          RLAW DATASET ANALYSIS REPORT              ")
        print("====================================================")
        print("\n--- ALFWorld (Embodied AI Environment) ---")
        print(f"Total Configured Scenarios: {alf_stats['total_tasks']}")
        print(f"Seen Environments (Training): {alf_stats['seen_environments']}")
        print(f"Unseen Environments (Evaluation): {alf_stats['unseen_environments']}")
        print(f"Average Words in Goal Statement: {alf_stats['avg_goal_word_length']}")
        print(f"Average Interactable Objects in Scene: {alf_stats['avg_objects_per_scene']}")
        print("Task Type Distribution:")
        for ttype, count in alf_stats["task_type_distribution"].items():
            print(f"  - {ttype}: {count} task(s)")
            
        print("\n--- WebShop (Web Interaction Benchmark) ---")
        print(f"Total Scraped Queries Analyzed: {web_stats['total_queries']}")
        print(f"Average Words per User Query: {web_stats['avg_query_word_length']}")
        print(f"Average Attributes requested per Query: {web_stats['avg_attributes_per_query']}")
        print("====================================================")
