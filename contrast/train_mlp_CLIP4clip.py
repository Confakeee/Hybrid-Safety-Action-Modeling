"""
Non-linear Classification Head Baseline for iSafetyBench Multi-label Anomaly Detection
Author: Research Team
Date: 2026
Description: MLP-based classifier on CLIP4Clip video features for 165-class multi-label industrial anomaly detection
Note: Replaces linear classifier with 2-layer MLP + BatchNorm + Dropout for better non-linear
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
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import f1_score, recall_score, precision_score
from datetime import datetime

from utils.logger import ExperimentLogger, MetricsTracker

# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path(r"E:\Paperwriting\experiment\data\processed")
# Features directory for CLIP4Clip extracted features
FEATURES_DIR = Path(r"E:\Paperwriting\experiment\data\processed\feature\features")
LOGGER_DIR = Path(r"E:\Paperwriting\experiment\logger")

# Dataset statistics (from iSafetyBench paper)
NUM_NORMAL_CLASSES = 98    # Routine operations
NUM_HAZARDOUS_CLASSES = 67  # Dangerous actions
NUM_TOTAL_CLASSES = NUM_NORMAL_CLASSES + NUM_HAZARDOUS_CLASSES  # 165

# Training hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MLP hyperparameters
MLP_HIDDEN_DIM = 1024  # Hidden layer dimension
MLP_DROPOUT = 0.3      # Dropout rate for regularization

# Indices for normal and hazardous classes
NORMAL_INDICES = list(range(0, NUM_NORMAL_CLASSES))
HAZARDOUS_INDICES = list(range(NUM_NORMAL_CLASSES, NUM_TOTAL_CLASSES))

LOGGER_DIR.mkdir(parents=True, exist_ok=True)

print(f"Using device: {DEVICE}")
print(f"Total classes: {NUM_TOTAL_CLASSES} (Normal: {NUM_NORMAL_CLASSES}, Hazardous: {NUM_HAZARDOUS_CLASSES})")
print(f"Features directory: {FEATURES_DIR}")
print(f"MLP hidden dimension: {MLP_HIDDEN_DIM}")
print(f"MLP dropout rate: {MLP_DROPOUT}")


# ============================================================
# Dataset Class - For CLIP4Clip features
# ============================================================

class iSafetyBenchDataset(Dataset):
    """
    Load pre-extracted CLIP4Clip video features for multi-label classification (165 classes)
    Features are already video-level (512-dim), no temporal pooling needed
    """
    
    def __init__(self, data_dir: Path, split: str = 'train', features_dir: Path = None):
        self.data_dir = Path(data_dir)
        self.split = split
        
        # Load annotations
        with open(self.data_dir / "isafetybench_all.json", 'r', encoding='utf-8') as f:
            all_data = json.load(f)
        
        self.name_to_item = {item['video_name']: item for item in all_data}
        
        # Load split file
        split_file = self.data_dir / "splits" / f"{split}.txt"
        with open(split_file, 'r', encoding='utf-8') as f:
            self.video_names = [line.strip() for line in f if line.strip()]
        
        # Set features directory
        if features_dir is None:
            self.features_dir = self.data_dir / "features" / split
        else:
            self.features_dir = Path(features_dir) / split
        
        # Get number of action classes
        self.num_actions = len(all_data[0]['multi_label_vector'])
        
        print(f"[{split.upper()}] Loaded {len(self.video_names)} videos, {self.num_actions} action classes")
        print(f"[{split.upper()}] Features directory: {self.features_dir}")
    
    def __len__(self) -> int:
        return len(self.video_names)
    
    def __getitem__(self, idx: int) -> tuple:
        video_name = self.video_names[idx]
        
        # Load CLIP4Clip feature (already video-level, shape: 512)
        feat_path = self.features_dir / f"{video_name.replace('.mp4', '.pt')}"
        
        if feat_path.exists():
            video_feat = torch.load(feat_path)  # Shape: (512,) - already video-level
            # Ensure feature is 1D
            if video_feat.dim() == 2:
                # If somehow still has temporal dimension, take mean
                video_feat = video_feat.mean(dim=0)
        else:
            print(f"Warning: Feature file not found {feat_path}")
            video_feat = torch.zeros(512)
        
        # Ensure feature is float32
        video_feat = video_feat.float()
        
        # Load multi-label annotation
        label = torch.tensor(
            self.name_to_item[video_name]['multi_label_vector'], 
            dtype=torch.float32
        )
        
        return video_feat, label


# ============================================================
# Non-linear Classification Head Model (MLP)
# ============================================================

class MLPBaseline(nn.Module):
    """
    Multi-layer Perceptron classification head.
    Replaces linear classifier with a 2-layer MLP + BatchNorm + Dropout.
    
    Architecture:
        Input (512) -> Linear(512, hidden_dim) -> BatchNorm -> ReLU -> Dropout
                   -> Linear(hidden_dim, hidden_dim//2) -> BatchNorm -> ReLU -> Dropout
                   -> Linear(hidden_dim//2, num_classes)
    """
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 1024, 
                 num_classes: int = NUM_TOTAL_CLASSES, dropout: float = 0.3):
        super().__init__()
        
        self.classifier = nn.Sequential(
            # Layer 1: input_dim -> hidden_dim
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            # Layer 2: hidden_dim -> hidden_dim // 2
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            # Output layer: hidden_dim // 2 -> num_classes
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier initialization for better convergence"""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features of shape (batch_size, input_dim)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        return self.classifier(x)


# ============================================================
# Evaluation Functions with Separated Metrics
# ============================================================

def compute_separated_metrics(all_labels: np.ndarray, all_preds: np.ndarray) -> dict:
    """Compute metrics separately for normal and hazardous classes."""
    metrics = {}
    
    # All classes (165)
    metrics['macro_f1_all'] = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['macro_recall_all'] = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['macro_precision_all'] = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # Normal classes only (indices 0-97)
    normal_labels = all_labels[:, NORMAL_INDICES]
    normal_preds = all_preds[:, NORMAL_INDICES]
    metrics['macro_f1_normal'] = f1_score(normal_labels, normal_preds, average='macro', zero_division=0)
    metrics['macro_recall_normal'] = recall_score(normal_labels, normal_preds, average='macro', zero_division=0)
    metrics['macro_precision_normal'] = precision_score(normal_labels, normal_preds, average='macro', zero_division=0)
    
    # Hazardous classes only (indices 98-164)
    hazardous_labels = all_labels[:, HAZARDOUS_INDICES]
    hazardous_preds = all_preds[:, HAZARDOUS_INDICES]
    metrics['macro_f1_hazardous'] = f1_score(hazardous_labels, hazardous_preds, average='macro', zero_division=0)
    metrics['macro_recall_hazardous'] = recall_score(hazardous_labels, hazardous_preds, average='macro', zero_division=0)
    metrics['macro_precision_hazardous'] = precision_score(hazardous_labels, hazardous_preds, average='macro', zero_division=0)
    
    return metrics


def evaluate(model: nn.Module, dataloader: DataLoader, 
            criterion: nn.Module, threshold: float = 0.5) -> dict:
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for video_feat, labels in tqdm(dataloader, desc="Evaluating"):
            video_feat = video_feat.to(DEVICE).float()
            labels = labels.to(DEVICE)
            
            logits = model(video_feat)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).float()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    metrics = compute_separated_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics


def train_one_epoch(model: nn.Module, dataloader: DataLoader, 
                   optimizer: optim.Optimizer, criterion: nn.Module,
                   epoch: int) -> float:
    """Train for one epoch"""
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
# Feature Verification Function
# ============================================================

def verify_features(features_dir: Path, split: str = 'train'):
    """Verify that features are loaded correctly"""
    split_dir = features_dir / split
    if not split_dir.exists():
        print(f"Warning: {split_dir} does not exist")
        return
    
    pt_files = list(split_dir.glob("*.pt"))
    if not pt_files:
        print(f"Warning: No .pt files found in {split_dir}")
        return
    
    # Check first file
    sample_feat = torch.load(pt_files[0])
    print(f"\nFeature verification for {split}:")
    print(f"  File: {pt_files[0].name}")
    print(f"  Shape: {sample_feat.shape}")
    print(f"  Dtype: {sample_feat.dtype}")
    print(f"  Expected shape: (512,) - video-level feature")
    
    if sample_feat.dim() == 1 and sample_feat.shape[0] == 512:
        print(f"   Feature format correct (video-level, 512-dim)")
    elif sample_feat.dim() == 2:
        print(f"   Feature has temporal dimension {sample_feat.shape}, will apply mean pooling")
    else:
        print(f"   Unexpected feature shape: {sample_feat.shape}")


# ============================================================
# Main Function
# ============================================================

def main():
    """Main training pipeline with MLP classifier"""
    
    # Verify features before training
    print("\n" + "="*60)
    print("VERIFYING FEATURES")
    print("="*60)
    verify_features(FEATURES_DIR, 'train')
    verify_features(FEATURES_DIR, 'val')
    verify_features(FEATURES_DIR, 'test')
    
    # Initialize logger
    logger = ExperimentLogger(
        log_dir=LOGGER_DIR,
        experiment_name=f"train_mlp_clip4clip_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # Updated name for MLP classifier
    )
    
    # Configuration dictionary
    config = {
        'model': 'MLPBaseline (2-layer MLP)',
        'task': 'Multi-label Classification',
        'feature_type': 'CLIP4Clip (video-level, 512-dim)',
        'total_classes': NUM_TOTAL_CLASSES,
        'normal_classes': NUM_NORMAL_CLASSES,
        'hazardous_classes': NUM_HAZARDOUS_CLASSES,
        'feature_dim': 512,
        'feature_extractor': 'CLIP4Clip (ViT-B/32 + Temporal Transformer)',
        'classifier_architecture': 'Linear(512) -> BN -> ReLU -> Dropout(0.3) -> Linear(1024) -> BN -> ReLU -> Dropout(0.3) -> Linear(165)',
        'mlp_hidden_dim': MLP_HIDDEN_DIM,
        'mlp_dropout': MLP_DROPOUT,
        'batch_size': BATCH_SIZE,
        'num_epochs': NUM_EPOCHS,
        'learning_rate': LEARNING_RATE,
        'weight_decay': WEIGHT_DECAY,
        'optimizer': 'Adam',
        'scheduler': 'CosineAnnealingLR',
        'loss_function': 'BCEWithLogitsLoss',
        'threshold': 0.3,
        'device': str(DEVICE),
        'features_directory': str(FEATURES_DIR)
    }
    
    logger.log_config(config)
    
    # Load datasets
    logger.logger.info("\nLoading datasets...")
    train_dataset = iSafetyBenchDataset(DATA_DIR, split='train', features_dir=FEATURES_DIR)
    val_dataset = iSafetyBenchDataset(DATA_DIR, split='val', features_dir=FEATURES_DIR)
    test_dataset = iSafetyBenchDataset(DATA_DIR, split='test', features_dir=FEATURES_DIR)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # Initialize MLP model (replacing linear classifier)
    model = MLPBaseline(
        input_dim=512, 
        hidden_dim=MLP_HIDDEN_DIM,
        num_classes=NUM_TOTAL_CLASSES,
        dropout=MLP_DROPOUT
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.logger.info(f"\nModel Architecture:\n{model}")
    logger.logger.info(f"Total parameters: {total_params:,}")
    logger.logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    
    # Metrics tracker
    tracker = MetricsTracker(metric_name='macro_f1_all', mode='max')
    
    # Training
    logger.log_section("STARTING TRAINING")
    
    best_val_f1_all = 0.0
    best_epoch = 0
    best_metrics = None
    
    for epoch in range(1, NUM_EPOCHS + 1):
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, epoch)
        train_metrics = {'loss': train_loss}
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion)
        
        # Update learning rate
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        
        # Log epoch summary
        logger.log_epoch_summary(
            epoch=epoch,
            total_epochs=NUM_EPOCHS,
            train_metrics=train_metrics,
            val_metrics={
                'f1_all': val_metrics['macro_f1_all'],
                'f1_normal': val_metrics['macro_f1_normal'],
                'f1_hazardous': val_metrics['macro_f1_hazardous'],
                'loss': val_metrics['loss']
            },
            learning_rate=current_lr
        )
        
        # Check if best model
        is_best = tracker.update(val_metrics['macro_f1_all'], epoch, val_metrics)
        
        if is_best:
            logger.log_best_model(epoch, {
                'macro_f1_all': val_metrics['macro_f1_all'],
                'macro_f1_normal': val_metrics['macro_f1_normal'],
                'macro_f1_hazardous': val_metrics['macro_f1_hazardous']
            })
        
        # Save checkpoint
        logger.save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=val_metrics,
            is_best=is_best,
            scheduler_state=scheduler.state_dict()
        )
    
    # Training completed
    logger.log_section("TRAINING COMPLETED")
    logger.logger.info(f"Best Validation Macro F1 (All): {tracker.best_value:.4f} (Epoch {tracker.best_epoch})")
    
    # Test best model
    logger.logger.info("\nLoading best model and evaluating on test set...")
    checkpoint = logger.load_checkpoint(
        model=model,
        checkpoint_path=None,
        load_best=True
    )
    
    test_metrics = evaluate(model, test_loader, criterion)
    
    # Log final results
    logger.log_section("FINAL TEST RESULTS")
    logger.log_metrics(
        metrics={
            'macro_f1_all': test_metrics['macro_f1_all'],
            'macro_f1_normal': test_metrics['macro_f1_normal'],
            'macro_f1_hazardous': test_metrics['macro_f1_hazardous'],
            'macro_recall_all': test_metrics['macro_recall_all'],
            'macro_precision_all': test_metrics['macro_precision_all'],
            'test_loss': test_metrics['loss']
        },
        phase="test"
    )
    
    # Comparison with baseline
    logger.logger.info("-" * 60)
    logger.logger.info("Comparison with iSafetyBench Baseline (8 VLMs average):")
    logger.logger.info(f"  Baseline Macro F1 (all classes): 53.4%")
    logger.logger.info(f"  Our MLP Macro F1 (all classes):   {test_metrics['macro_f1_all']*100:.2f}%")
    improvement = test_metrics['macro_f1_all']*100 - 53.4
    if improvement > 0:
        logger.logger.info(f"   Improvement: +{improvement:.2f}%")
    else:
        logger.logger.info(f"   Gap to baseline: {improvement:.2f}%")
    
    # Save final metrics
    final_metrics = {
        'best_val_epoch': tracker.best_epoch,
        'best_val_f1_all': tracker.best_value,
        'best_val_metrics': tracker.best_metrics,
        'test_metrics': test_metrics
    }
    logger.save_metrics(additional_info=final_metrics)
    
    logger.logger.info(f"\nAll logs and results saved to: {LOGGER_DIR}")
    logger.logger.info(f"Experiment name: {logger.experiment_name}")


if __name__ == "__main__":
    main()