"""
Step 2: Projection Layer Training + Inference + Evaluation
Usage: python inference_and_eval.py
"""
import os
import json
import torch
import torch.nn as nn
import numpy as np
import clip
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ==================== Configuration ====================
PROCESSED_DIR = r"E:\Paperwriting\experiment\processed"
RESULTS_DIR = r"E:\Paperwriting\experiment\results"
ANNO_DIR = r"E:\Paperwriting\dataset-iSafetyBench\mcq"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HAZARD_PROMPT_PATH = r"E:\Paperwriting\experiment\data\processed\mcq\hazard_unique_choices_contrast_structured.json"
NORMAL_PROMPT_PATH = r"E:\Paperwriting\experiment\data\processed\mcq\normal_unique_choices_contrast_structured.json"

# Inference parameters
TEMPERATURE = 0.15          # temperature for softmax/sigmoid
MARGIN = 0.3                # margin loss hyperparameter
LAMBDA_K = 0.25             # top-k: k = max(2, int(lambda * num_classes))
K_SIGMA = 0.3               # adaptive threshold: τ = μ + k*σ

os.makedirs(RESULTS_DIR, exist_ok=True)

from category_mapping import ACTION_TO_CATEGORY, CATEGORY_NAMES


# ==================== Projection Layer ====================
class ResidualProjection(nn.Module):
    """Two-layer MLP projection with residual connection"""
    def __init__(self, videomae_dim=1024, clip_dim=512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(videomae_dim, clip_dim),
            nn.GELU(),
            nn.Linear(clip_dim, clip_dim)
        )
        self.skip = nn.Linear(videomae_dim, clip_dim)
    
    def forward(self, x):
        projected = self.proj(x)
        residual = self.skip(x)
        output = projected + residual
        return output / output.norm(dim=-1, keepdim=True)


def compute_margin_loss(projected_video, text_features, gt_indices, margin=0.3):
    """Margin ranking loss: weakest positive > strongest negative + margin"""
    sim = projected_video.float() @ text_features.float().T
    
    positive_scores = sim[0, gt_indices]
    min_positive = positive_scores.min()
    
    all_indices = set(range(text_features.shape[0]))
    neg_indices = list(all_indices - set(gt_indices))
    max_negative = sim[0, neg_indices].max()
    
    loss = torch.relu(margin - (min_positive - max_negative))
    return loss


# ==================== Train Projection Layer ====================
def train_projection_layer(video_features, train_data, clip_model, epochs=30, lr=1e-3):
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    """Train projection layer with margin loss"""
    sample_feat = video_features[list(video_features.keys())[0]]
    videomae_dim = sample_feat.shape[-1]
    
    projector = ResidualProjection(videomae_dim, clip_dim=512).to(DEVICE)
    optimizer = torch.optim.AdamW(projector.parameters(), lr=lr)
    
    for epoch in range(epochs):
        total_loss = 0
        count = 0
        
        for item in tqdm(train_data, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            vname = item["video_name"].replace(".mp4", "")
            if vname not in video_features:
                continue
            
            choices = item["choices"]
            gt_indices = item["answer_indices"]
            
            # Encode text
            text_tokens = clip.tokenize(choices, truncate=True).to(DEVICE)
            with torch.no_grad():
                text_feats = clip_model.encode_text(text_tokens).float()
                text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
            
            # Project video features
            video_feat = video_features[vname].to(DEVICE).float()
            projected = projector(video_feat)
            
            # Margin loss
            loss = compute_margin_loss(projected, text_feats, gt_indices, margin=MARGIN)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            count += 1
        
        print(f"  Epoch {epoch+1}: loss = {total_loss/count:.4f}")
    
    projector.eval()
    return projector

 
# ==================== Single-Choice Inference ====================
def single_choice_inference(projected_video, text_features, temperature=0.07):
    """Softmax ranking with temperature"""
    sim = projected_video.float() @ text_features.float().T
    probs = torch.softmax(sim / temperature, dim=-1).squeeze(0)
    pred_idx = probs.argmax().item()
    return [pred_idx]


# ==================== Multi-Choice Inference ====================
def multi_choice_inference(projected_video, text_features, num_classes, 
                           temperature=0.07, lambda_k=0.5, k_sigma=0.5):
    """
    Sigmoid scores → adaptive threshold → top-k → multi-label output
    
    Args:
        lambda_k: top_k = max(2, int(lambda_k * num_classes))
        k_sigma: threshold τ = μ + k_sigma * σ (per video)
    """
    # 1. Cosine similarity
    sim = projected_video @ text_features.T  # (1, N)
    
    # 2. Sigmoid scores with temperature
    scores = torch.sigmoid(sim / temperature).squeeze(0)  # (N,)
    
    # 3. Motion reweighting already done in feature extraction (FramePooling)
    
    # 4. Adaptive threshold (per video)
    mu = scores.mean().item()
    sigma = scores.std().item()
    tau = mu + k_sigma * sigma
    
    # 5. Top-k selection
    k = max(2, int(lambda_k * num_classes))
    top_k_indices = torch.topk(scores, k).indices
    
    # 6. Multi-label output
    selected = []
    for idx in top_k_indices:
        if scores[idx] > tau:
            selected.append(idx.item())
    
    return selected


# ==================== Evaluation Metrics ====================
def evaluate_single(predictions, ground_truths):
    y_true, y_pred = [], []
    for preds, gts in zip(predictions, ground_truths):
        if len(gts) > 0:
            y_true.append(gts[0])
            y_pred.append(preds[0] if len(preds) > 0 else -1)
    return {"accuracy": accuracy_score(y_true, y_pred), "total": len(y_true)}


def evaluate_multi(predictions, ground_truths, num_classes):
    y_true = np.zeros((len(ground_truths), num_classes))
    y_pred = np.zeros((len(predictions), num_classes))
    
    for i, (gts, preds) in enumerate(zip(ground_truths, predictions)):
        for idx in gts:
            if idx < num_classes:
                y_true[i, idx] = 1
        for idx in preds:
            if idx < num_classes:
                y_pred[i, idx] = 1
    
    metrics = {
        "precision_micro": precision_score(y_true, y_pred, average='micro', zero_division=0),
        "recall_micro": recall_score(y_true, y_pred, average='micro', zero_division=0),
        "f1_micro": f1_score(y_true, y_pred, average='micro', zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average='macro', zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average='macro', zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average='macro', zero_division=0),
        "exact_match": float(np.mean(np.all(y_true == y_pred, axis=1))),
    }
    return metrics


def eval_by_category(all_choices, all_preds, all_gts):
    """Compute metrics by category"""
    cat_stats = defaultdict(lambda: {"gt": [], "pred": []})
    
    for choices, preds, gts in zip(all_choices, all_preds, all_gts):
        gt_cats = set()
        for idx in gts:
            if idx < len(choices):
                gt_cats.add(ACTION_TO_CATEGORY.get(choices[idx], "other"))
        pred_cats = set()
        for idx in preds:
            if idx < len(choices):
                pred_cats.add(ACTION_TO_CATEGORY.get(choices[idx], "other"))
        
        all_cats = gt_cats | pred_cats
        for cat in all_cats:
            cat_stats[cat]["gt"].append(1 if cat in gt_cats else 0)
            cat_stats[cat]["pred"].append(1 if cat in pred_cats else 0)
    
    results = {}
    for cat, stats in sorted(cat_stats.items()):
        gt_arr = np.array(stats["gt"])
        pred_arr = np.array(stats["pred"])
        name = CATEGORY_NAMES.get(cat, cat)
        results[cat] = {
            "name": name,
            "samples": len(gt_arr),
            "precision": precision_score(gt_arr, pred_arr, zero_division=0),
            "recall": recall_score(gt_arr, pred_arr, zero_division=0),
            "f1": f1_score(gt_arr, pred_arr, zero_division=0),
        }
    return results


# ==================== Main ====================
def main():
    print("=" * 60)
    print("iSafetyBench — Projection Layer Training + Inference + Evaluation")
    print("=" * 60)
    
    # 1. Load features
    print("\n[1/5] Loading features...")
    hazard_feats = torch.load(
    os.path.join(PROCESSED_DIR, "hazard_features.pt"),
    map_location="cpu"
)

    normal_feats = torch.load(
        os.path.join(PROCESSED_DIR, "normal_features.pt"),
        map_location="cpu"
    )

    video_features = {}

    for name, data in hazard_feats.items():
        video_features[name] = data["video"].to(DEVICE)

    for name, data in normal_feats.items():
        video_features[name] = data["video"].to(DEVICE)

    print(f"Loaded hazard={len(hazard_feats)}, normal={len(normal_feats)}, total={len(video_features)}")
    
    # 2. Load annotations
    with open(os.path.join(ANNO_DIR, "hazard_mcq_single.json"), "r", encoding="utf-8") as f:
        hazard_single_data = json.load(f)
    with open(os.path.join(ANNO_DIR, "hazard_mcq_multi.json"), "r", encoding="utf-8") as f:
        hazard_multi_data = json.load(f)

    with open(os.path.join(ANNO_DIR, "normal_mcq_single.json"), "r", encoding="utf-8") as f:
        normal_single_data = json.load(f)
    with open(os.path.join(ANNO_DIR, "normal_mcq_multi.json"), "r", encoding="utf-8") as f:
        normal_multi_data = json.load(f)

    with open(HAZARD_PROMPT_PATH, "r", encoding="utf-8") as f:
        hazard_prompt = json.load(f)

    with open(NORMAL_PROMPT_PATH, "r", encoding="utf-8") as f:
        normal_prompt = json.load(f)
        
    # 3. Load CLIP text encoder
    print("\n[2/5] Loading CLIP ViT-B/32 ...")
    clip_model, _ = clip.load("ViT-B/32", device=DEVICE)
    clip_model.eval()

    text_cache = {}  
    @torch.no_grad()
    def encode_text_cached(texts, clip_model):
        key = tuple(texts)
        if key not in text_cache:
            tokens = clip.tokenize(list(texts), truncate=True).to(DEVICE)
            feats = clip_model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            text_cache[key] = feats
        return text_cache[key]

    @torch.no_grad()
    def multi_choice_inference_contrast(
        projected_video,
        choices,
        prompt_data,
        clip_model,
        temperature=0.15,
        lambda_k=0.25,
        k_sigma=0.3,
        lambda_neg=0.3
    ):
        scores = []
        # Multi-choice
        for choice in choices:
            if choice in prompt_data:
                pos_prompt = prompt_data[choice]["positive"]
                neg_prompts = prompt_data[choice].get("negatives", [])
            else:
                pos_prompt = choice
                neg_prompts = []

            pos_feat = encode_text_cached([pos_prompt], clip_model)
            pos_sim = (projected_video.float() @ pos_feat.float().T).squeeze()

            if len(neg_prompts) > 0:
                neg_feats = encode_text_cached(neg_prompts, clip_model)
                neg_sim = (projected_video.float() @ neg_feats.float().T).max()
            else:
                neg_sim = torch.tensor(0.0, device=projected_video.device)

            score = pos_sim - lambda_neg * neg_sim
            scores.append(score)

        scores = torch.stack(scores)
        probs = torch.sigmoid(scores / temperature)

        mu = probs.mean().item()
        sigma = probs.std().item()
        tau = mu + k_sigma * sigma

        k = max(2, int(lambda_k * len(choices)))
        top_k_indices = torch.topk(probs, k).indices

        selected = []
        for idx in top_k_indices:
            if probs[idx] > tau:
                selected.append(idx.item())

        return selected
    
    def run_eval_for_split(
        split_name,
        single_data,
        multi_data,
        prompt_data,
        video_features,
        projector,
        clip_model,
    ):
        single_preds, single_gts = [], []
        multi_preds, multi_gts, all_choices = [], [], []
        num_classes = len(multi_data[0]["choices"])

        with torch.no_grad():
            for item in tqdm(single_data, desc=f"{split_name} Single"):
                vname = item["video_name"].replace(".mp4", "")
                if vname not in video_features:
                    continue

                choices = item["choices"]

                # Single-choice: use positive prompt; fallback to original choice
                single_texts = [
                    prompt_data.get(c, {"positive": c})["positive"]
                    for c in choices
                ]

                text_feats = clip_model.encode_text(
                    clip.tokenize(single_texts, truncate=True).to(DEVICE)
                ).float()
                text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)

                video_feat = video_features[vname].to(DEVICE).float()
                projected = projector(video_feat)

                preds = single_choice_inference(projected, text_feats, TEMPERATURE)
                single_preds.append(preds)
                single_gts.append([item["answer_index"]])

            for item in tqdm(multi_data, desc=f"{split_name} Multi"):
                vname = item["video_name"].replace(".mp4", "")
                if vname not in video_features:
                    continue

                choices = item["choices"]
                video_feat = video_features[vname].to(DEVICE).float()
                projected = projector(video_feat)

                preds = multi_choice_inference_contrast(
                    projected_video=projected,
                    choices=choices,
                    prompt_data=prompt_data,
                    clip_model=clip_model,
                    temperature=TEMPERATURE,
                    lambda_k=LAMBDA_K,
                    k_sigma=K_SIGMA,
                    lambda_neg=0.3
                )

                multi_preds.append(preds)
                multi_gts.append(item["answer_indices"])
                all_choices.append(choices)

        single_metrics = evaluate_single(single_preds, single_gts)
        multi_metrics = evaluate_multi(multi_preds, multi_gts, num_classes)
        cat_metrics = eval_by_category(all_choices, multi_preds, multi_gts)

        return {
            "single": single_metrics,
            "multi": multi_metrics,
            "by_category": cat_metrics
        }
    
    # 4. Train projection layer
    print("\n[3/5] Training projection layer (margin loss)...")
    train_multi_data = hazard_multi_data + normal_multi_data
    projector = train_projection_layer(video_features, train_multi_data, clip_model)
    torch.save(projector.state_dict(), os.path.join(RESULTS_DIR, "projector.pt"))
    
    
    
    

        
    print("\n[4/5] Inference + Evaluation...")

    hazard_report = run_eval_for_split(
        split_name="hazard",
        single_data=hazard_single_data,
        multi_data=hazard_multi_data,
        prompt_data=hazard_prompt,
        video_features=video_features,
        projector=projector,
        clip_model=clip_model,
    )

    normal_report = run_eval_for_split(
        split_name="normal",
        single_data=normal_single_data,
        multi_data=normal_multi_data,
        prompt_data=normal_prompt,
        video_features=video_features,
        projector=projector,
        clip_model=clip_model,
    )

    print("\nHazard:")
    print(f"  Single Acc: {hazard_report['single']['accuracy']:.4f}")
    print(f"  Multi F1-micro: {hazard_report['multi']['f1_micro']:.4f}")
    print(f"  Multi F1-macro: {hazard_report['multi']['f1_macro']:.4f}")

    print("\nNormal:")
    print(f"  Single Acc: {normal_report['single']['accuracy']:.4f}")
    print(f"  Multi F1-micro: {normal_report['multi']['f1_micro']:.4f}")
    print(f"  Multi F1-macro: {normal_report['multi']['f1_macro']:.4f}")
        
    report = {
    "config": {
        "temperature": TEMPERATURE,
        "margin": MARGIN,
        "lambda_k": LAMBDA_K,
        "k_sigma": K_SIGMA,
        "lambda_neg": 0.5,
    },
    "hazard": hazard_report,
    "normal": normal_report,
}

    with open(os.path.join(RESULTS_DIR, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)


if __name__ == "__main__":
    main()