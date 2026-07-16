# Reward-Driven LLM Agent Workflows: Synthesizing POMDP Routing and Self-Correction for Autonomous Decision-Making

This repository contains the complete implementation codebase for the research paper: **"Reward-Driven LLM Agent Workflows: Synthesizing POMDP Routing and Self-Correction for Autonomous Decision-Making"**.

The repository is structured to reflect the research workflow, divided into clear sequential steps (from dataset analysis to model training, memory construction, execution loops, and evaluation).

---

## 📖 Research Abstract & Overview

Autonomous language agents operating in dynamic, partially observable environments frequently suffer from cascading reasoning errors over long time horizons. Traditional architectures (e.g., standard ReAct) execute actions directly based on maximum likelihood token prediction, lacking a formal self-correction loop or structured belief/memory state representation.

The **Reward-Driven LLM Agent Workflow (RLAW)** addresses these challenges by:
1. **POMDP Routing Mechanism**: Formulating the sequential planning problem as a Partially Observable Markov Decision Process (POMDP).
2. **Graph-Attention Memory Module**: Storing and updating a structured semantic scene graph of the environment using a custom Graph Attention Network (GAT) to approximate the agent's belief state $b_t$.
3. **Internal Critique Model (Critic)**: Fine-tuning a lightweight critique model via Low-Rank Adaptation (LoRA) to act as a "System 2" evaluator that intercepts candidate actions, computes an internal critique reward $R_{critique}$, and triggers diagnostic feedback / action regeneration if the validation threshold $\tau = 0.70$ is not met.

---

## 🏗️ Architecture Workflow

The following chart illustrates the core RLAW Propose-Critique-Execute loop:

```mermaid
graph TD
    A[Environment Observation] --> B(Graph-Attention Memory)
    B --> C{Actor Inference}
    C -->|Generates Candidate Action| D[Critique Model Evaluator]
    D -->|Score < 0.70| E[Action Regeneration + Feedback]
    E --> C
    D -->|Score >= 0.70| F[Execute Action in Environment]
    F --> A
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style C fill:#bbf,stroke:#333,stroke-width:2px
    style D fill:#fbb,stroke:#333,stroke-width:2px
    style F fill:#bfb,stroke:#333,stroke-width:2px
```

---

## 🛠️ Environment Requirements

* **Python Version**: `3.10.x` (Recommended)
* **Deep Learning Framework**: `PyTorch 2.0+` (with CUDA support)
* **GPU Specifications**: Code is optimized for execution on a single NVIDIA RTX 4090 GPU (24GB VRAM) via 4-bit model quantization.

---

## 📂 Project Structure

The project code is organized into sequential steps:

```text
RLAW_Implementation/
│
├── README.md                              # Main documentation (this file)
├── requirements.txt                       # Python dependencies
├── Dockerfile                             # Docker container configuration
├── docker-compose.yml                     # Docker services orchestration
│
├── 1_Analyze_and_Prepare_Datasets/
│   └── dataset_analysis.py                # Dataset parsing & statistics
│
├── 2_Graph_Memory_Processor/
│   └── graph_memory.py                    # GAT-based semantic scene graph memory manager
│
├── 3_Model_Inference_Actor/
│   └── actor_inference.py                 # 4-bit quantized LLaMA-3-8B Actor inference pipeline
│
├── 4_Critique_Model_Critic/
│   ├── critic_lora_train.py               # LoRA fine-tuning code for LLaMA-3-8B Critic
│   └── critic_inference.py                # Critic inference and feedback extraction
│
├── 5_RLAW_Workflow_Execution/
│   ├── rlaw_loop.py                       # Main RLAW (propose-critique-execute) execution loop
│   └── react_baseline.py                  # Standard ReAct loop baseline
│
└── 6_Evaluation_and_Ablations/
    └── evaluate.py                        # Quantitative evaluation & ablation logging
```

---

## 🚀 How to Setup and Run

### Option A: Using Docker (Recommended)
The easiest way to run the workflow is using the provided Docker configuration. This ensures all dependencies and GPU drivers are correctly mapped.

1. **Build and Run via Docker Compose**:
   ```bash
   # Build the image and start the default evaluation pipeline
   docker-compose up --build
   ```

2. **Run Specific Scripts inside Docker**:
   ```bash
   # Run Dataset Analysis
   docker-compose run --rm rlaw python 1_Analyze_and_Prepare_Datasets/dataset_analysis.py
   
   # Train the Critic
   docker-compose run --rm rlaw python 4_Critique_Model_Critic/critic_lora_train.py --dataset_path path/to/dataset.json
   ```

### Option B: Local Setup
If you prefer to run it locally without Docker:

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Execution Loop**:
   ```bash
   python 6_Evaluation_and_Ablations/evaluate.py
   ```

---

## 📈 Key Empirical Metrics

The following table highlights our empirical evaluation comparing RLAW against baselines.

| Configuration | ALFWorld SR (%) | WebShop SR (%) | Hallucination Rate (ALFWorld) | Avg Steps (ALFWorld) |
| :--- | :---: | :---: | :---: | :---: |
| **Base-LLM (Zero-Shot)** | 22.4% | 18.6% | 45.1% | 15.2 |
| **Standard ReAct** | 54.1% | 42.3% | 28.5% | 12.1 |
| **RLAW (w/o Memory)** | 68.4% | - | - | 10.2 |
| **RLAW (w/o Critique)** | 61.2% | - | - | 11.5 |
| **RLAW (Ours Full)** | **78.6%** | **65.8%** | **12.4%** | **9.4** |
