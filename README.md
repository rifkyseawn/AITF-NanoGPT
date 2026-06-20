# Autoregressive Language Model Architecture Implementation

## Abstract
This repository contains a comprehensive, from-scratch implementation of a 124-million parameter autoregressive language model, architecturally equivalent to the GPT-2 baseline (Radford et al., 2019). The primary objective is to demonstrate the end-to-end engineering of a decoder-only transformer network (Vaswani et al., 2017), encompassing dataset acquisition, distributed training, gradient accumulation optimization, and generation protocols. The model is trained on a substantial corpus of internet documents to infer sequential token probabilities and iteratively decode linguistic constructs.

## Architecture Highlights
- **Model Scale**: 124M parameters, configured with 12 transformer blocks, 12 attention heads, and a 768-dimensional embedding space.
- **Attention Mechanism**: Implements causal self-attention utilizing high-performance scaled dot-product routines. The integration of causal masking preserves the autoregressive generation constraints.
- **Activation & Normalization**: Employs the Gaussian Error Linear Unit (GELU) (Hendrycks & Gimpel, 2016) and Pre-Layer Normalization (Ba et al., 2016) to mitigate covariate shift and ensure gradient stability across deep layers.
- **Optimization Strategy**: Utilizes the AdamW optimizer (Loshchilov & Hutter, 2017) coupled with a fused implementation for computational efficiency. Weight decay is exclusively applied to multi-dimensional tensors. A cosine learning rate decay schedule with linear warmup is employed.
- **Distributed Training**: Engineered for Distributed Data Parallel (DDP) execution to effectively scale computational throughput across multiple GPU nodes.

## Execution Workflow
The pipeline within this repository consists of the following phases:
1. **Corpus Preparation**: Execution of `fineweb.py` orchestrates the retrieval, tokenization via Byte-Pair Encoding (BPE) (Sennrich et al., 2015), and localized sharding of the training corpus into NumPy representations.
2. **Model Training**: Execution of `train_gpt2.py` initiates the supervised pre-training phase, continuously evaluating cross-entropy loss against validation holdouts and zero-shot structural benchmarks like HellaSwag (Zellers et al., 2019).
3. **Inference Evaluation**: The `play.ipynb` notebook provides a structured framework for empirical evaluation, parameter inspection, and autoregressive text generation protocols mapping discrete categorical probabilities.

## Acknowledgments & Research Intent

This implementation serves primarily as an academic artifact to demonstrate architectural comprehension and software engineering proficiency in advanced machine learning contexts. Developed as part of the AI Exploration phase for the **AI Talent Factory** program, it illustrates foundational methodologies for building and scaling deep neural architectures. This repository is strictly intended for research, study, and portfolio demonstration.

---
*Author: Rifky Setiawan | Universitas Gadjah Mada (UGM)*

