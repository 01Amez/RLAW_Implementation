#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1: Dataset Analysis and Preparation
This script acts as the main entry point for analyzing the two main benchmarks:
1. ALFWorld: Embodied simulated environment with 6 distinct task categories.
2. WebShop: Web interaction environment with 1.1 million products and user queries.

It imports the dataset structures and analyzer from modular subcomponents.
"""

import sys
import os

# Support relative imports within step 1 folder
try:
    from RLAW_Implementation.1_Analyze_and_Prepare_Datasets.mock_data import MOCK_ALFWORLD_DATA, MOCK_WEBSHOP_DATA
    from RLAW_Implementation.1_Analyze_and_Prepare_Datasets.analyzer import DatasetAnalyzer
except ImportError:
    # Fallback to local import if run directly from the folder
    from mock_data import MOCK_ALFWORLD_DATA, MOCK_WEBSHOP_DATA
    from analyzer import DatasetAnalyzer

# Expose definitions for external imports
__all__ = ["MOCK_ALFWORLD_DATA", "MOCK_WEBSHOP_DATA", "DatasetAnalyzer"]

if __name__ == "__main__":
    # Initialize Dataset Analyzer with Mock Data
    analyzer = DatasetAnalyzer(MOCK_ALFWORLD_DATA, MOCK_WEBSHOP_DATA)
    analyzer.summary_report()
