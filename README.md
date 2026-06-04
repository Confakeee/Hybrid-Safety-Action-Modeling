# Motion-Aware Zero-Shot Multi-Label Action Recognition for Industrial Safety Videos

This repository contains the official implementation code for the paper submitted to IEEE SMC 2026.

## Overview

This project proposes a zero-shot multi-label action recognition framework for industrial safety surveillance videos. The framework integrates three core technologies:
- **Motion-Aware Frame Sampling**: A hybrid sampling strategy guided by Dual TV-L1 optical flow, capturing local intense motion while preserving global spatiotemporal context
- **VideoMAE Spatiotemporal Encoding**: Utilizing the spatiotemporal joint attention Transformer of the VideoMAE-large model to extract video features, aggregated into a video-level representation via motion-weighted pooling
- **Structured Contrastive Prompting**: Designing distinct contrastive prompt mechanisms for positive and negative examples to enhance inter-class discrimination, achieving multi-label inference through adaptive thresholding

Experiments on the iSafetyBench dataset validate the effectiveness of the method.

## Environment Setup

pip install -r requirements.txt

## Data Preparation

1. Download the iSafetyBench dataset from its official source
2. Modify the following variables in the code according to your local storage paths:
   - `HAZARD_DIR`: "E:\Paperwriting\dataset-iSafetyBench\isafety-bench\hazard"
   - `NORMAL_DIR`: "E:\Paperwriting\dataset-iSafetyBench\isafety-bench\normal"
   # Hazard and normal video files are available via the cloud drive link: iSafetyBench Videos
     Link: https://pan.baidu.com/s/1HBkugG0lB9JlSJye86EIPw?pwd=4w1y  Passcode: 4w1y 

   - `ANNO_DIR`: "E:\Paperwriting\dataset-iSafetyBench\mcq"
   # Single-choice and multi-choice question files are in data/mcq

   - `OUTPUT_DIR`: "E:\Paperwriting\experiment\results"

   - `PROMPT_PATH`: "E:\Paperwriting\experiment\data\processed\mcq"
   # Contrastive-structured prompts are in data/contrastive_structured_choices


## Running Steps

### Step 1: Feature Extraction
python src/preprocess_and_extract.py

This step uses optical flow guided sampling to select keyframes from the video and extracts video-level features through the VideoMAE model. The extracted features are saved to the path specified by `OUTPUT_DIR`.

### Step 2: Inference and Evaluation
python src/inference_and_eval.py

This step loads the extracted video features, trains a projection layer to map the features into the CLIP text space, and evaluates model performance on both single-choice and multi-choice inference tasks. Evaluation results include overall accuracy/F1 scores.


## Experiments

## Reproducibility
For reproducibility, we set the random seed to 42 in all experiments.  
Due to hardware differences, CUDA nondeterminism, and library versions, reproduced results may show slight variations from the reported results.

### Comparison Experiments
- **Backbone Comparison**:
backbone: CLIP4clip  sampling: mean  pooling: mean
# Extracted features are available via cloud drive
CLIP4clip_features
Link: https://pan.baidu.com/s/1qUxCF1rPPZQ8qFsnne8LWQ?pwd=mwk7  Passcode: mwk7 
# Corresponding inference code
contrast\inference_and_eval_CLIP4clip_raw_choices.py

backbone: videoMAE  sampling: mean   pooling: mean
# Feature extraction code
contrast\preprocess_and_extract.py
# Corresponding inference code
contrast\inference_and_eval_structured.py    
Note: The prompt in the code needs to be replaced with the original options, see data/raw_choices


- **Supervised (MLP) Comparison**:
# The logging configuration code can be found in utils/logger.py.

backbone: videoMAE
# Extraction code
contrast\extract_and_preprocess_videoMAE.py
The splits and videos files are available via cloud drive:
splits and videos
Link: https://pan.baidu.com/s/12wn3dHKSUpmpVR0KWBfwIA?pwd=8igv  Passcode: 8igv 
# Classification code
contrast\train_mlp_videoMAE.py

backbone: CLIP4clip
# Extraction code
contrast\extract_and_preprocess_CLIP4clip.py
# Classification code
contrast\train_mlp_CLIP4clip.py

backbone: CLIP4clip additional module: sgnm
# Classification code
contrast\train_mlp_CLIP4clip_sgnm.py


### Ablation Experiments
- **Ablation of Optical Flow**:
# Extraction code
ablation\preprocess_and_extract_uniform_mean.py
# Inference code
ablation\inference_and_eval_structured.py

- **Ablation of Motion-Weighted Pooling**:
# Extraction code
ablation\preprocess_and_extract_opticalflow_mean.py
# Inference code: same as above

- **Ablation of Structured Contrastive Prompting**:
# Extraction code
ablation\preprocess_and_extract.py
# Inference code
ablation\inference_and_eval_structured.py
Note: The prompt used here contains only positive prompting, see data/positive_choices


## Parameter Description

All adjustable parameters for the main experiments can be viewed in `configs/default.yaml` (this file is for documentation purposes only and does not participate in code execution). For actual modifications, please adjust them in the corresponding locations within the code.

## Citation

If this work is helpful to your research, please cite our paper.
