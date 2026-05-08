"""
Stage 2: Refine Precision with Asymmetric Focal Loss
Loads the best model from Stage 1 (Weighted BCE, Recall ~0.6)
and fine-tunes with Asymmetric Focal Loss to boost Precision.
"""

import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import f1_score, recall_score, precision_score
from datetime import datetime
import torch.nn.functional as F

from utils.logger import ExperimentLogger, MetricsTracker

# ============================================================
# Configuration
# ============================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SEED = 42
set_seed(SEED)

DATA_DIR = Path(r"E:\Paperwriting\experiment\data\processed")
FEATURES_DIR = Path(r"E:\Paperwriting\experiment\data\processed\feature\features_videomae")
LOGGER_DIR = Path(r"E:\Paperwriting\experiment\logger")

NUM_NORMAL_CLASSES = 98
NUM_HAZARDOUS_CLASSES = 67
NUM_TOTAL_CLASSES = 165

BATCH_SIZE = 32
NUM_EPOCHS = 20  # Run 20 epochs in stage 2
LEARNING_RATE = 1e-4  # Very low learning rate for fine-tuning
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MLP_HIDDEN_DIM = 1024
MLP_DROPOUT = 0.2

NORMAL_INDICES = list(range(0, NUM_NORMAL_CLASSES))
HAZARDOUS_INDICES = list(range(NUM_NORMAL_CLASSES, NUM_TOTAL_CLASSES))

LOGGER_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Stage 1 checkpoint path (MODIFY THIS to your actual file)
# ============================================================
#STAGE1_CHECKPOINT = r"E:\Paperwriting\experiment\logger\checkpoints\train_mlp_clip4clip_20260424_114915_best.pth"
# Change the line above to your actual best model path! e.g.:
# STAGE1_CHECKPOINT = r"E:\Paperwriting\experiment\logger\checkpoints\train_mlp_clip4clip_20260424_xxxxxx_best.pth"


# ============================================================
# Asymmetric Focal Loss (Stage 2)
# ============================================================

class AsymmetricFocalLoss(nn.Module):
    """
    Uses different gamma for positive and negative samples,
    reduces weight of easy negative samples to boost Precision.
    gamma_neg=4: strongly suppress easy negatives
    gamma_pos=1: maintain weight of positive samples
    """
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
    
    def forward(self, logits, targets):
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        
        gamma = torch.where(targets == 1, self.gamma_pos, self.gamma_neg)
        focal_weight = torch.pow(1 - pt, gamma)
        
        # Prevent negative sample probabilities from being squeezed to 0
        if self.clip is not None and self.clip > 0:
            pt_neg = 1 - probs
            pt_neg = (pt_neg + self.clip).clamp(max=1.0)
            pt = torch.where(targets == 1, pt, pt_neg)
        
        return (focal_weight * bce_loss).mean()


# ============================================================
# Dataset Class
# ============================================================

class iSafetyBenchDataset(Dataset):
    def __init__(self, data_dir: Path, split: str = 'train', features_dir: Path = None):
        self.data_dir = Path(data_dir)
        self.split = split
        
        with open(self.data_dir / "isafetybench_all.json", 'r', encoding='utf-8') as f:
            all_data = json.load(f)
        self.name_to_item = {item['video_name']: item for item in all_data}
        
        split_file = self.data_dir / "splits" / f"{split}.txt"
        with open(split_file, 'r', encoding='utf-8') as f:
            self.video_names = [line.strip() for line in f if line.strip()]
        
        self.features_dir = Path(features_dir) / split if features_dir else self.data_dir / "features" / split
        self.num_actions = len(all_data[0]['multi_label_vector'])
        print(f"[{split.upper()}] Loaded {len(self.video_names)} videos, {self.num_actions} action classes")
    
    def __len__(self):
        return len(self.video_names)
    
    def __getitem__(self, idx):
        video_name = self.video_names[idx]
        feat_path = self.features_dir / f"{video_name.replace('.mp4', '.pt')}"
        
        if feat_path.exists():
            video_feat = torch.load(feat_path)
            if video_feat.dim() == 2:
                video_feat = video_feat.mean(dim=0)
        else:
            video_feat = torch.zeros(768)
        
        video_feat = video_feat.float()
        label = torch.tensor(self.name_to_item[video_name]['multi_label_vector'], dtype=torch.float32)
        return video_feat, label


# ============================================================
# MLP Model
# ============================================================

class MLPBaseline(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=1024, num_classes=NUM_TOTAL_CLASSES, dropout=0.2):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        self._initialize_weights()
    
    def _initialize_weights(self):
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x):
        return self.classifier(x)


# ============================================================
# Evaluation Functions
# ============================================================

def compute_separated_metrics(all_labels, all_preds):
    metrics = {}
    metrics['macro_f1_all'] = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['macro_recall_all'] = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['macro_precision_all'] = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    
    metrics['macro_f1_normal'] = f1_score(all_labels[:, NORMAL_INDICES], all_preds[:, NORMAL_INDICES], average='macro', zero_division=0)
    metrics['macro_recall_normal'] = recall_score(all_labels[:, NORMAL_INDICES], all_preds[:, NORMAL_INDICES], average='macro', zero_division=0)
    metrics['macro_precision_normal'] = precision_score(all_labels[:, NORMAL_INDICES], all_preds[:, NORMAL_INDICES], average='macro', zero_division=0)
    
    metrics['macro_f1_hazardous'] = f1_score(all_labels[:, HAZARDOUS_INDICES], all_preds[:, HAZARDOUS_INDICES], average='macro', zero_division=0)
    metrics['macro_recall_hazardous'] = recall_score(all_labels[:, HAZARDOUS_INDICES], all_preds[:, HAZARDOUS_INDICES], average='macro', zero_division=0)
    metrics['macro_precision_hazardous'] = precision_score(all_labels[:, HAZARDOUS_INDICES], all_preds[:, HAZARDOUS_INDICES], average='macro', zero_division=0)
    
    return metrics


def evaluate(model, dataloader, criterion, threshold_normal=0.25, threshold_hazardous=0.08):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for video_feat, labels in tqdm(dataloader, desc="Evaluating"):
            video_feat = video_feat.to(DEVICE).float()
            labels = labels.to(DEVICE)
            
            logits = model(video_feat)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits)
            preds = torch.zeros_like(probs)
            preds[:, :98] = (probs[:, :98] > threshold_normal).float()
            preds[:, 98:] = (probs[:, 98:] > threshold_hazardous).float()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    metrics = compute_separated_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(dataloader)
    return metrics


def train_one_epoch(model, dataloader, optimizer, criterion, epoch):
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} Training")
    for video_feat, labels in pbar:
        video_feat = video_feat.to(DEVICE).float()
        labels = labels.to(DEVICE)
        
        logits = model(video_feat)
        loss = criterion(logits, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)


# ============================================================
# Main Function
# ============================================================

def main():
    print("\n" + "="*60)
    print("STAGE 2: Precision Refinement with Asymmetric Focal Loss")
    print("="*60)
    
    logger = ExperimentLogger(
        log_dir=LOGGER_DIR,
        experiment_name=f"stage2_asymmetric_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    
    # Load datasets
    train_dataset = iSafetyBenchDataset(DATA_DIR, split='train', features_dir=FEATURES_DIR)
    val_dataset = iSafetyBenchDataset(DATA_DIR, split='val', features_dir=FEATURES_DIR)
    test_dataset = iSafetyBenchDataset(DATA_DIR, split='test', features_dir=FEATURES_DIR)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # Initialize model
    model = MLPBaseline(input_dim=768, hidden_dim=MLP_HIDDEN_DIM, num_classes=NUM_TOTAL_CLASSES, dropout=MLP_DROPOUT).to(DEVICE)
    
    '''
    # ============================================================
    # Load Stage 1 best model
    # ============================================================
    print(f"\nLoading Stage 1 checkpoint from: {STAGE1_CHECKPOINT}")
    if Path(STAGE1_CHECKPOINT).exists():
        state = torch.load(STAGE1_CHECKPOINT, map_location=DEVICE)
        if 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
            print(f"Loaded Stage 1 model (Epoch {state.get('epoch', 'unknown')})")
        else:
            model.load_state_dict(state)
            print("Loaded Stage 1 model weights directly")
    else:
        print("WARNING: Stage 1 checkpoint not found! Training from scratch.")
    '''
    # ============================================================
    # Stage 2: Asymmetric Focal Loss + very low learning rate
    # ============================================================
    criterion = AsymmetricFocalLoss(gamma_neg=2, gamma_pos=1, clip=0.05)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    
    tracker = MetricsTracker(metric_name='macro_f1_all', mode='max')
    
    print("\n" + "="*60)
    print("STARTING STAGE 2 TRAINING")
    print("="*60)
    print(f"Loss: AsymmetricFocalLoss (gamma_neg=4, gamma_pos=1)")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print("="*60)
    
    best_val_f1_all = 0.0
    
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, epoch)
        train_metrics = {'loss': train_loss}
        
        val_metrics = evaluate(model, val_loader, criterion, threshold_hazardous=0.08)
        
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        
        # Log with Precision and Recall
        logger.log_epoch_summary(
            epoch=epoch,
            total_epochs=NUM_EPOCHS,
            train_metrics=train_metrics,
            val_metrics={
                'f1_all': val_metrics['macro_f1_all'],
                'f1_hazardous': val_metrics['macro_f1_hazardous'],
                'precision_hazardous': val_metrics['macro_precision_hazardous'],
                'recall_hazardous': val_metrics['macro_recall_hazardous'],
                'loss': val_metrics['loss']
            },
            learning_rate=current_lr
        )
        
        is_best = tracker.update(val_metrics['macro_f1_all'], epoch, val_metrics)
        
        if is_best:
            logger.log_best_model(epoch, {
                'macro_f1_all': val_metrics['macro_f1_all'],
                'macro_f1_hazardous': val_metrics['macro_f1_hazardous'],
                'macro_precision_hazardous': val_metrics['macro_precision_hazardous'],
                'macro_recall_hazardous': val_metrics['macro_recall_hazardous']
            })
            print(f"  ⭐ New Best! F1_all={val_metrics['macro_f1_all']:.4f}, "
                  f"P_haz={val_metrics['macro_precision_hazardous']:.4f}, "
                  f"R_haz={val_metrics['macro_recall_hazardous']:.4f}")
        
        logger.save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=val_metrics,
            is_best=is_best,
            scheduler_state=scheduler.state_dict()
        )
    
    # Final test
    print("\n" + "="*60)
    print("FINAL TEST RESULTS (Stage 2)")
    print("="*60)
    
    try:
        checkpoint = logger.load_checkpoint(model=model, checkpoint_path=None, load_best=True)
        test_metrics = evaluate(model, test_loader, criterion, threshold_hazardous=0.08)
    except:
        test_metrics = evaluate(model, test_loader, criterion, threshold_hazardous=0.08)
    
    print(f"Hazardous F1:        {test_metrics['macro_f1_hazardous']*100:.2f}%")
    print(f"Hazardous Precision: {test_metrics['macro_precision_hazardous']*100:.2f}%")
    print(f"Hazardous Recall:    {test_metrics['macro_recall_hazardous']*100:.2f}%")
    print(f"All F1:              {test_metrics['macro_f1_all']*100:.2f}%")
    
    logger.save_metrics(additional_info={'test_metrics': test_metrics})
    print(f"\nAll logs saved to: {LOGGER_DIR}")


if __name__ == "__main__":
    main()