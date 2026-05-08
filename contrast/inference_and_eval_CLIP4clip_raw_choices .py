"""
Step 2: CLIP4Clip Feature Inference + Evaluation
Pure threshold strategy, no Top-K, no projection layer
Run: python clip_raw_choices.py
"""

import os
import json
import torch
import numpy as np
import clip
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ==================== Configuration ====================
HAZARD_FEAT_DIR = r"/root/autodl-tmp/isafety/CLIP4clip_features/features_clip4clip_hazard"
NORMAL_FEAT_DIR = r"/root/autodl-tmp/isafety/CLIP4clip_features/features_clip4clip_normal"
RESULTS_DIR = r"/root/autodl-tmp/isafety/results_clip4clip"
ANNO_DIR = r"/root/autodl-tmp/isafety"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HAZARD_PROMPT_PATH = r"/root/autodl-tmp/isafety/hazard_unique_choices.json"
NORMAL_PROMPT_PATH = r"/root/autodl-tmp/isafety/normal_unique_choices.json"

# Inference parameters
TEMPERATURE = 0.5
K_SIGMA = 1.2

os.makedirs(RESULTS_DIR, exist_ok=True)

from category_mapping import ACTION_TO_CATEGORY, CATEGORY_NAMES


# ==================== Load CLIP4Clip Features ====================
def load_features_from_dir(feat_dir):
    features = {}

    for fname in os.listdir(feat_dir):
        if fname.endswith(".pt"):
            name = fname.replace(".pt", "")
            feat = torch.load(os.path.join(feat_dir, fname), map_location="cpu")

            if isinstance(feat, dict) and "video" in feat:
                feat = feat["video"]

            if torch.is_tensor(feat):
                if feat.dim() == 2:
                    feat = feat.mean(dim=0, keepdim=True)
                elif feat.dim() == 1:
                    feat = feat.unsqueeze(0)

                features[name] = feat.float()

    return features


# ==================== Single Choice Inference ====================
def single_choice_inference(video_feat, text_features, temperature=0.5):
    sim = video_feat.float() @ text_features.float().T
    probs = torch.softmax(sim / temperature, dim=-1).squeeze(0)
    pred_idx = probs.argmax().item()
    return [pred_idx]


# ==================== Multi-Choice Inference: Pure threshold, no Top-K, no negative prompts ====================
@torch.no_grad()
def multi_choice_inference_threshold(
    video_feat,
    text_features,
    temperature=0.5,
    k_sigma=1.2,
):
    sim = (video_feat.float() @ text_features.float().T).squeeze(0)
    probs = torch.sigmoid(sim / temperature)

    mu = probs.mean().item()
    sigma = probs.std().item()
    tau = mu + k_sigma * sigma

    selected = []
    for idx in range(len(probs)):
        if probs[idx].item() > tau:
            selected.append(idx)

    if len(selected) == 0:
        selected = [probs.argmax().item()]

    return selected


# ==================== Text Cache ====================
text_cache = {}

@torch.no_grad()
def encode_text_cached(texts, clip_model):
    key = tuple(texts)

    if key not in text_cache:
        tokens = clip.tokenize(list(texts), truncate=True).to(DEVICE)
        feats = clip_model.encode_text(tokens).float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        text_cache[key] = feats

    return text_cache[key]


# ==================== Evaluation Metrics ====================
def evaluate_single(predictions, ground_truths):
    y_true, y_pred = [], []

    for preds, gts in zip(predictions, ground_truths):
        if len(gts) > 0:
            y_true.append(gts[0])
            y_pred.append(preds[0] if len(preds) > 0 else -1)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "total": len(y_true),
    }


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
        "precision_micro": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "recall_micro": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "f1_micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "exact_match": float(np.mean(np.all(y_true == y_pred, axis=1))),
    }

    return metrics


def eval_by_category(all_choices, all_preds, all_gts):
    cat_stats = defaultdict(lambda: {"gt": [], "pred": []})

    for choices, preds, gts in zip(all_choices, all_preds, all_gts):
        gt_cats = set()
        pred_cats = set()

        for idx in gts:
            if idx < len(choices):
                gt_cats.add(ACTION_TO_CATEGORY.get(choices[idx], "other"))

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


# ==================== Main Pipeline ====================
def main():
    print("=" * 60)
    print("iSafetyBench — CLIP4Clip Pure Threshold Inference (No Negative Prompts, No Top-K)")
    print("=" * 60)
    print(f"Using device: {DEVICE}")

    # 1. Load features
    print("\n[1/4] Loading CLIP4Clip features...")

    hazard_features = load_features_from_dir(HAZARD_FEAT_DIR)
    normal_features = load_features_from_dir(NORMAL_FEAT_DIR)

    video_features = {**hazard_features, **normal_features}

    for name in video_features:
        video_features[name] = video_features[name].to(DEVICE).float()

    print(f"Loaded hazard={len(hazard_features)}, normal={len(normal_features)}, total={len(video_features)}")

    # 2. Load annotations and prompts
    print("\n[2/4] Loading annotations and prompts...")

    with open(os.path.join(ANNO_DIR, "hazard_mcq_single.json"), "r", encoding="utf-8") as f:
        hazard_single_data = json.load(f)

    with open(os.path.join(ANNO_DIR, "hazard_mcq_multi.json"), "r", encoding="utf-8") as f:
        hazard_multi_data = json.load(f)

    with open(os.path.join(ANNO_DIR, "normal_mcq_single.json"), "r", encoding="utf-8") as f:
        normal_single_data = json.load(f)

    with open(os.path.join(ANNO_DIR, "normal_mcq_multi.json"), "r", encoding="utf-8") as f:
        normal_multi_data = json.load(f)

    with open(HAZARD_PROMPT_PATH, "r", encoding="utf-8") as f:
        hazard_prompt_raw = json.load(f)

    with open(NORMAL_PROMPT_PATH, "r", encoding="utf-8") as f:
        normal_prompt_raw = json.load(f)

    hazard_choices = hazard_prompt_raw["choices"]
    normal_choices = normal_prompt_raw["choices"]

    hazard_prompt = {c: {"positive": c, "negatives": []} for c in hazard_choices}
    normal_prompt = {c: {"positive": c, "negatives": []} for c in normal_choices}

    print(f"Hazard prompt choices: {len(hazard_prompt)}")
    print(f"Normal prompt choices: {len(normal_prompt)}")

    # 3. Load CLIP text encoder
    print("\n[3/4] Loading CLIP ViT-B/32 text encoder...")

    clip_model, _ = clip.load("ViT-B/32", device=DEVICE)
    clip_model.eval()

    # 4. Inference + Evaluation
    print("\n[4/4] Inference + Evaluation...")

    all_reports = {}

    for split_name, single_data, multi_data, prompt_data in [
        ("hazard", hazard_single_data, hazard_multi_data, hazard_prompt),
        ("normal", normal_single_data, normal_multi_data, normal_prompt),
    ]:
        print(f"\n{'=' * 40}")
        print(f"  {split_name.upper()}")
        print(f"{'=' * 40}")

        single_preds, single_gts = [], []
        multi_preds, multi_gts, all_choices = [], [], []
        num_classes = len(multi_data[0]["choices"])

        with torch.no_grad():
            # Single choice
            for item in tqdm(single_data, desc=f"{split_name} Single"):
                vname = item["video_name"].replace(".mp4", "")

                if vname not in video_features:
                    continue

                choices = item["choices"]

                single_texts = [
                    prompt_data.get(c, {"positive": c})["positive"]
                    for c in choices
                ]

                text_feats = encode_text_cached(single_texts, clip_model)
                video_feat = video_features[vname].to(DEVICE).float()

                preds = single_choice_inference(video_feat, text_feats, TEMPERATURE)

                single_preds.append(preds)
                single_gts.append([item["answer_index"]])

            # Multi choice
            for item in tqdm(multi_data, desc=f"{split_name} Multi"):
                vname = item["video_name"].replace(".mp4", "")

                if vname not in video_features:
                    continue

                choices = item["choices"]
                text_feats = encode_text_cached(choices, clip_model)
                video_feat = video_features[vname].to(DEVICE).float()

                preds = multi_choice_inference_threshold(
                    video_feat=video_feat,
                    text_features=text_feats,
                    temperature=TEMPERATURE,
                    k_sigma=K_SIGMA,
                )

                multi_preds.append(preds)
                multi_gts.append(item["answer_indices"])
                all_choices.append(choices)

        single_metrics = evaluate_single(single_preds, single_gts)
        multi_metrics = evaluate_multi(multi_preds, multi_gts, num_classes)
        cat_metrics = eval_by_category(all_choices, multi_preds, multi_gts)

        print(f"  Single Acc: {single_metrics['accuracy']:.4f}")
        print(f"  Multi F1-micro: {multi_metrics['f1_micro']:.4f}")
        print(f"  Multi F1-macro: {multi_metrics['f1_macro']:.4f}")
        print(f"  Exact Match: {multi_metrics['exact_match']:.4f}")

        report = {
            "config": {
                "feature_type": "CLIP4Clip",
                "temperature": TEMPERATURE,
                "k_sigma": K_SIGMA,
                "use_topk": False,
                "use_negative_prompt": False,
                "use_projector": False,
            },
            "single": single_metrics,
            "multi": multi_metrics,
            "by_category": cat_metrics,
        }

        all_reports[split_name] = report

        save_path = os.path.join(RESULTS_DIR, f"eval_results_{split_name}.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=float)

        print(f"  Saved: {save_path}")

    merged_path = os.path.join(RESULTS_DIR, "eval_results_all.json")
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False, default=float)

    print(f"\n Complete! All results saved to {RESULTS_DIR}")
    print(f"Merged results: {merged_path}")


if __name__ == "__main__":
    main()