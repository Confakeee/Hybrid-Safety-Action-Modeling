"""
Non-linear Classification Head with SG-NM for iSafetyBench Multi-label Anomaly Detection
Author: Research Team
Date: 2026
Description: MLP classifier + Self-Guided Normality Modeling (SG-NM) auxiliary branch
Based on DSANet (Yin et al., 2025) adapted for multi-label scenario
"""

import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.cluster import KMeans
from datetime import datetime
from collections import Counter
from typing import Dict, List, Tuple, Optional

from utils.logger import ExperimentLogger, MetricsTracker

# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path(r"E:\Paperwriting\experiment\data\processed")
FEATURES_DIR = Path(r"E:\Paperwriting\experiment\data\processed\feature\features")
LOGGER_DIR = Path(r"E:\Paperwriting\experiment\logger")

NUM_NORMAL_CLASSES = 98
NUM_HAZARDOUS_CLASSES = 67
NUM_TOTAL_CLASSES = NUM_NORMAL_CLASSES + NUM_HAZARDOUS_CLASSES  # 165

BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MLP_HIDDEN_DIM = 1024
MLP_DROPOUT = 0.5

# SG-NM hyperparameters
SGNM_MAX_PROTOTYPES = 2       # Max prototypes per class (adaptive)
SGNM_MIN_PROTOTYPES = 1       # Min prototypes per class
SGNM_DECODER_LAYERS = 3       # Cross-attention decoder layers
SGNM_HIDDEN_DIM = 256         # Hidden dim for SG-NM
SGNM_LAMBDA_COMPACT = 0.5    # Weight for compactness loss
SGNM_LAMBDA_RECON = 0.1       # Weight for reconstruction loss
SGNM_LOSS_WEIGHT = 0.5        # Overall SG-NM loss weight
SGNM_MARGIN=0.3

NORMAL_INDICES = list(range(0, NUM_NORMAL_CLASSES))
HAZARDOUS_INDICES = list(range(NUM_NORMAL_CLASSES, NUM_TOTAL_CLASSES))

LOGGER_DIR.mkdir(parents=True, exist_ok=True)

print(f"Using device: {DEVICE}")
print(f"Total classes: {NUM_TOTAL_CLASSES} (Normal: {NUM_NORMAL_CLASSES}, Hazardous: {NUM_HAZARDOUS_CLASSES})")
print(f"MLP hidden dim: {MLP_HIDDEN_DIM}, Dropout: {MLP_DROPOUT}")
print(f"SG-NM: max_prototypes={SGNM_MAX_PROTOTYPES}, decoder_layers={SGNM_DECODER_LAYERS}")


# ============================================================
# Dataset Class 
# ============================================================

class iSafetyBenchDataset(Dataset):
    """Load pre-extracted CLIP4Clip video features for multi-label classification."""
    
    def __init__(self, data_dir: Path, split: str = 'train', features_dir: Path = None):
        self.data_dir = Path(data_dir)
        self.split = split
        
        with open(self.data_dir / "isafetybench_all.json", 'r', encoding='utf-8') as f:
            all_data = json.load(f)
        
        self.name_to_item = {item['video_name']: item for item in all_data}
        
        split_file = self.data_dir / "splits" / f"{split}.txt"
        with open(split_file, 'r', encoding='utf-8') as f:
            self.video_names = [line.strip() for line in f if line.strip()]
        
        if features_dir is None:
            self.features_dir = self.data_dir / "features" / split
        else:
            self.features_dir = Path(features_dir) / split
        
        self.num_actions = len(all_data[0]['multi_label_vector'])
        
        print(f"[{split.upper()}] Loaded {len(self.video_names)} videos, {self.num_actions} classes")
    
    def __len__(self) -> int:
        return len(self.video_names)
    
    def __getitem__(self, idx: int) -> tuple:
        video_name = self.video_names[idx]
        feat_path = self.features_dir / f"{video_name.replace('.mp4', '.pt')}"
        
        if feat_path.exists():
            video_feat = torch.load(feat_path)
            if video_feat.dim() == 2:
                video_feat = video_feat.mean(dim=0)
        else:
            video_feat = torch.zeros(512)
        
        video_feat = video_feat.float()
        label = torch.tensor(
            self.name_to_item[video_name]['multi_label_vector'], 
            dtype=torch.float32
        )
        
        return video_feat, label


# ============================================================
# SG-NM Module 
# ============================================================

class AdaptivePrototypeBank(nn.Module):
    """Adaptive prototype bank with per-class K."""
    
    def __init__(
        self,
        num_classes: int = 165,
        max_prototypes: int = 2,
        min_prototypes: int = 1,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.max_K = max_prototypes
        self.min_K = min_prototypes
        
        # Will be set after counting samples
        self.class_K = [min_prototypes] * num_classes
        
        # Create prototype parameters
        self.prototypes = nn.ParameterList()
        for c in range(num_classes):
            k = self.class_K[c]
            proto = nn.Parameter(torch.randn(k, feature_dim) * 0.01)
            self.prototypes.append(proto)
        
        self.temperature = nn.Parameter(torch.tensor(0.07))
    
    def update_K_from_counts(self, sample_counts: Dict[int, int]):
        """Update K based on sample counts."""
        for c in range(self.num_classes):
            n = sample_counts.get(c, 0)
            k = min(self.max_K, max(self.min_K, n // 2)) if n > 0 else self.min_K
            self.class_K[c] = k
    
    def get_prototypes(self, class_idx: int) -> torch.Tensor:
        return self.prototypes[class_idx]
    
    def get_K(self, class_idx: int) -> int:
        return self.class_K[class_idx]


class CrossAttnLayer(nn.Module):
    """Single cross-attention layer."""
    
    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1, use_residual: bool = True):
        super().__init__()
        self.use_residual = use_residual
        
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, query, key, value, key_padding_mask=None):
        attn_out, _ = self.cross_attn(query, key, value, key_padding_mask=key_padding_mask)
        
        if self.use_residual:
            query = self.norm1(query + attn_out)
        else:
            query = self.norm1(attn_out)
        
        output = self.norm2(query + self.ffn(query))
        return output

class SimplifiedSGNM(nn.Module):
    """Simplified Self-Guided Normality Modeling with Margin Loss."""
    
    def __init__(
        self,
        feature_dim: int = 512,
        num_classes: int = 165,
        max_prototypes: int = 4,
        min_prototypes: int = 1,
        decoder_layers: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        lambda_compact: float = 1.0,
        lambda_recon: float = 0.5,
        margin: float = 0.2,  
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.lambda_compact = lambda_compact
        self.lambda_recon = lambda_recon
        self.margin = margin  
        
        # Prototype bank
        self.prototype_bank = AdaptivePrototypeBank(
            num_classes=num_classes,
            max_prototypes=max_prototypes,
            min_prototypes=min_prototypes,
            feature_dim=feature_dim,
        )
        
        # Feature projection
        self.feat_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        self.proto_proj = nn.Linear(feature_dim, hidden_dim)
        
        # Cross-attention layers
        self.cross_attn_layers = nn.ModuleList([
            CrossAttnLayer(hidden_dim, nhead=4, dropout=dropout, use_residual=(i > 0))
            for i in range(decoder_layers)
        ])
        
        # Reconstruction head
        self.recon_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )
    
    def _gather_positive_prototypes(self, labels: torch.Tensor):
        """Gather prototypes for positive classes."""
        B, C = labels.shape
        device = labels.device
        
        sample_total_K = []
        for b in range(B):
            pos_classes = torch.where(labels[b] > 0.5)[0].cpu().tolist()
            total_k = sum(self.prototype_bank.get_K(c) for c in pos_classes)
            sample_total_K.append(total_k)
        
        max_total_K = max(sample_total_K) if sample_total_K else 1
        
        gathered = torch.zeros(B, max_total_K, self.feature_dim, device=device)
        mask = torch.zeros(B, max_total_K, device=device)
        
        for b in range(B):
            pos_classes = torch.where(labels[b] > 0.5)[0].cpu().tolist()
            offset = 0
            for cls_idx in pos_classes:
                protos = self.prototype_bank.get_prototypes(cls_idx)
                k = protos.shape[0]
                gathered[b, offset:offset+k] = protos
                mask[b, offset:offset+k] = 1.0
                offset += k
        
        return gathered, mask
    
    
    # ========== Method 2: Margin version (primary method) ==========
    def compute_compactness_loss(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compactness Loss with Margin: Force positive similarity to be significantly higher than negative
        
        Core formula: loss = max(0, neg_sim - pos_sim + margin)
        """
        B, D = features.shape
        device = features.device
        
        # 1. Normalize features
        features_norm = F.normalize(features, p=2, dim=-1)  # [B, D]
        
        # 2. Collect all prototypes and record boundaries for each class
        all_protos = []
        class_boundaries = [0]  # Record start index of each class in all_protos
        
        for c in range(self.num_classes):
            protos = self.prototype_bank.get_prototypes(c)  # [K_c, D]
            all_protos.append(protos)
            class_boundaries.append(class_boundaries[-1] + protos.shape[0])
        
        all_protos = torch.cat(all_protos, dim=0)  # [total_K, D]
        all_protos_norm = F.normalize(all_protos, p=2, dim=-1)  # [total_K, D]
        
        # 3. Compute similarity between all features and all prototypes
        sim_all = torch.matmul(features_norm, all_protos_norm.T)  # [B, total_K]
        
        loss = 0.0
        valid = 0
        
        # 4. Compute margin loss for each positive class of each sample
        for b in range(B):
            # Get positive classes for this sample
            pos_classes = torch.where(labels[b] > 0.5)[0].cpu().tolist()
            if not pos_classes:
                continue
            
            for cls_idx in pos_classes:
                # 4.1 Get similarity to prototypes of this class
                start = class_boundaries[cls_idx]
                end = class_boundaries[cls_idx + 1]
                pos_sim = sim_all[b, start:end].max()  # Take max similarity
                
                # 4.2 Create negative mask (exclude current positive class)
                neg_mask = torch.ones(sim_all.shape[1], device=device)
                neg_mask[start:end] = 0  # Set current positive class prototype positions to 0
                
                # 4.3 Find the hardest negative sample (maximum similarity among negative classes)
                # This negative class is often the most confusing one!
                masked_sim = sim_all[b] * neg_mask
                
                # Handle all-zero case (should not happen theoretically, but safe)
                if masked_sim.max() == 0:
                    continue
                    
                hard_neg_sim = masked_sim.max()
                
                # 4.4 Hinge Loss with Margin
                # Require: pos_sim - hard_neg_sim >= margin
                # If not satisfied, generate loss
                margin_violation = hard_neg_sim - pos_sim + self.margin
                loss += torch.clamp(margin_violation, min=0)
                valid += 1
        
        # 5. Return average loss
        return loss / max(valid, 1)
    
    def reconstruct_features(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Reconstruct features using cross-attention."""
        B, D = features.shape
        
        gathered, mask = self._gather_positive_prototypes(labels)
        M = gathered.shape[1]
        
        if M == 0 or mask.sum() == 0:
            return features
        
        query = self.feat_proj(features).unsqueeze(1)  # [B, 1, H]
        key_value = self.proto_proj(gathered)  # [B, M, H]
        key_padding_mask = (mask == 0)  # [B, M]
        
        hidden = query
        for layer in self.cross_attn_layers:
            hidden = layer(
                query=hidden, 
                key=key_value, 
                value=key_value, 
                key_padding_mask=key_padding_mask
            )
        
        return self.recon_head(hidden.squeeze(1))
    
    def compute_reconstruction_loss(self, original: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
        """Cosine distance reconstruction loss."""
        cos_sim = F.cosine_similarity(original, reconstructed, dim=-1)
        return (1 - cos_sim).mean()
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass - Using Margin version of compactness loss
        """
        # Use Margin loss (now default is Margin version)
        loss_compact = self.compute_compactness_loss(features, labels)
        
        # Reconstruction loss
        reconstructed = self.reconstruct_features(features, labels)
        loss_recon = self.compute_reconstruction_loss(features, reconstructed)
        
        # Total loss
        total_loss = self.lambda_compact * loss_compact + self.lambda_recon * loss_recon
        
        return {
            'loss_compact': loss_compact,
            'loss_recon': loss_recon,
            'total_loss': total_loss,
        }

# ============================================================
# Combined Model: MLP + SG-NM
# ============================================================

class MLPWithSGNM(nn.Module):
    """MLP classifier with SG-NM auxiliary branch."""
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 1024,
        num_classes: int = 165,
        dropout: float = 0.3,
        sgnm_max_prototypes: int = 4,
        sgnm_min_prototypes: int = 1,
        sgnm_decoder_layers: int = 3,
        sgnm_hidden_dim: int = 256,
        sgnm_lambda_compact: float = 1.0,
        sgnm_lambda_recon: float = 0.5,
        margin: float = 0.2,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Main classifier
        self.classifier = nn.Sequential(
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
        
        # SG-NM branch
        self.sgnm = SimplifiedSGNM(
            feature_dim=input_dim,
            num_classes=num_classes,
            max_prototypes=sgnm_max_prototypes,
            min_prototypes=sgnm_min_prototypes,
            decoder_layers=sgnm_decoder_layers,
            hidden_dim=sgnm_hidden_dim,
            dropout=dropout,
            lambda_compact=sgnm_lambda_compact,
            lambda_recon=sgnm_lambda_recon,
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        """Forward pass."""
        logits = self.classifier(x)
        
        if labels is not None and self.training:
            sgnm_losses = self.sgnm(x, labels)
            return logits, sgnm_losses
        
        return logits


# ============================================================
# Prototype Initialization
# ============================================================

def initialize_prototypes(model: MLPWithSGNM, dataloader: DataLoader, device: torch.device):
    """Initialize prototypes from training data."""
    model.eval()
    
    print("\n" + "="*60)
    print("INITIALIZING PROTOTYPES FROM DATA")
    print("="*60)
    
    # Collect features per class
    class_features = {c: [] for c in range(model.num_classes)}
    
    with torch.no_grad():
        for video_feat, labels in tqdm(dataloader, desc="Collecting features"):
            video_feat = video_feat.to(device).float()
            labels_np = labels.cpu().numpy()
            
            for b in range(video_feat.shape[0]):
                feat = video_feat[b].cpu().numpy()
                pos_classes = np.where(labels_np[b] > 0.5)[0]
                for cls_idx in pos_classes:
                    class_features[cls_idx].append(feat)
    
    # Count samples and update K
    sample_counts = {c: len(feats) for c, feats in class_features.items()}
    model.sgnm.prototype_bank.update_K_from_counts(sample_counts)
    
    # Print statistics
    print(f"\nSample statistics per class:")
    sample_counts_values = list(sample_counts.values())
    print(f"  Min samples: {min(sample_counts_values)}")
    print(f"  Max samples: {max(sample_counts_values)}")
    print(f"  Mean samples: {np.mean(sample_counts_values):.1f}")
    print(f"  Classes with <4 samples: {sum(1 for v in sample_counts_values if v < 4)}")
    
    # Initialize prototypes
    with torch.no_grad():
        for cls_idx in range(model.num_classes):
            feats = class_features[cls_idx]
            k = model.sgnm.prototype_bank.get_K(cls_idx)
            
            if len(feats) == 0:
                # Keep random initialization
                continue
            
            feats = np.stack(feats, axis=0)
            
            if len(feats) >= k and k > 1:
                # K-means clustering
                kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
                kmeans.fit(feats)
                prototypes = kmeans.cluster_centers_
            else:
                # Use available samples
                prototypes = feats[:k] if len(feats) >= k else feats
                if len(prototypes) < k:
                    # Pad with repeated samples
                    prototypes = np.concatenate([prototypes, feats[:k-len(prototypes)]], axis=0)
            
            # Update parameter (need to replace with new Parameter)
            old_param = model.sgnm.prototype_bank.prototypes[cls_idx]
            new_param = nn.Parameter(torch.from_numpy(prototypes).float().to(device))
            model.sgnm.prototype_bank.prototypes[cls_idx] = new_param
    
    print(f"\nPrototype initialization complete!")
    print(f"K distribution: {Counter([model.sgnm.prototype_bank.get_K(c) for c in range(model.num_classes)])}")
    
    model.train()


# ============================================================
# Evaluation Functions
# ============================================================

def compute_separated_metrics(all_labels: np.ndarray, all_preds: np.ndarray) -> dict:
    """Compute metrics separately for normal and hazardous classes."""
    metrics = {}
    
    metrics['macro_f1_all'] = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['macro_recall_all'] = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    metrics['macro_precision_all'] = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    
    normal_labels = all_labels[:, NORMAL_INDICES]
    normal_preds = all_preds[:, NORMAL_INDICES]
    metrics['macro_f1_normal'] = f1_score(normal_labels, normal_preds, average='macro', zero_division=0)
    metrics['macro_recall_normal'] = recall_score(normal_labels, normal_preds, average='macro', zero_division=0)
    metrics['macro_precision_normal'] = precision_score(normal_labels, normal_preds, average='macro', zero_division=0)
    
    hazardous_labels = all_labels[:, HAZARDOUS_INDICES]
    hazardous_preds = all_preds[:, HAZARDOUS_INDICES]
    metrics['macro_f1_hazardous'] = f1_score(hazardous_labels, hazardous_preds, average='macro', zero_division=0)
    metrics['macro_recall_hazardous'] = recall_score(hazardous_labels, hazardous_preds, average='macro', zero_division=0)
    metrics['macro_precision_hazardous'] = precision_score(hazardous_labels, hazardous_preds, average='macro', zero_division=0)
    
    return metrics


def evaluate(model: nn.Module, dataloader: DataLoader, criterion: nn.Module,
             threshold_normal=0.25, threshold_hazardous=0.15) -> dict:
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
            preds = torch.zeros_like(probs)
            preds[:, :98] = (probs[:, :98] > threshold_normal).float()
            preds[:, 98:] = (probs[:, 98:] > threshold_hazardous).float()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    metrics = compute_separated_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics


def train_one_epoch(
    model: MLPWithSGNM,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    epoch: int,
    sgnm_weight: float = 1.0,
) -> Dict[str, float]:
    """Train for one epoch with SG-NM losses."""
    model.train()
    
    metrics = {
        'loss_cls': 0.0,
        'loss_compact': 0.0,
        'loss_recon': 0.0,
        'loss_total': 0.0,
    }
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} Training")
    for video_feat, labels in pbar:
        video_feat = video_feat.to(DEVICE).float()
        labels = labels.to(DEVICE)
        
        logits, sgnm_losses = model(video_feat, labels)
        
        loss_cls = criterion(logits, labels)
        loss_sgnm = sgnm_losses['total_loss']
        total_loss = loss_cls + sgnm_weight * loss_sgnm
        
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        metrics['loss_cls'] += loss_cls.item()
        metrics['loss_compact'] += sgnm_losses['loss_compact'].item()
        metrics['loss_recon'] += sgnm_losses['loss_recon'].item()
        metrics['loss_total'] += total_loss.item()
        
        pbar.set_postfix({
            'cls': f'{loss_cls.item():.3f}',
            'comp': f"{sgnm_losses['loss_compact'].item():.3f}",
            'recon': f"{sgnm_losses['loss_recon'].item():.3f}",
        })
    
    for k in metrics:
        metrics[k] /= len(dataloader)
    
    return metrics


# ============================================================
# Feature Verification
# ============================================================

def verify_features(features_dir: Path, split: str = 'train'):
    """Verify that features are loaded correctly."""
    split_dir = features_dir / split
    if not split_dir.exists():
        print(f"Warning: {split_dir} does not exist")
        return
    
    pt_files = list(split_dir.glob("*.pt"))
    if not pt_files:
        print(f"Warning: No .pt files found in {split_dir}")
        return
    
    sample_feat = torch.load(pt_files[0])
    print(f"\nFeature verification for {split}:")
    print(f"  File: {pt_files[0].name}")
    print(f"  Shape: {sample_feat.shape}")
    print(f"  Expected: (512,) - video-level feature")
    
    if sample_feat.dim() == 1 and sample_feat.shape[0] == 512:
        print(f"   Feature format correct")
    elif sample_feat.dim() == 2:
        print(f"   Has temporal dim {sample_feat.shape}, will pool")
    else:
        print(f"   Unexpected shape: {sample_feat.shape}")


# ============================================================
# Main Function
# ============================================================

def main():
    """Main training pipeline with MLP + SG-NM."""
    
    # Verify features
    print("\n" + "="*60)
    print("VERIFYING FEATURES")
    print("="*60)
    verify_features(FEATURES_DIR, 'train')
    verify_features(FEATURES_DIR, 'val')
    verify_features(FEATURES_DIR, 'test')
    
    # Initialize logger
    logger = ExperimentLogger(
        log_dir=LOGGER_DIR,
        experiment_name=f"train_mlp_sgnm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    
    config = {
        'model': 'MLPBaseline + SG-NM (DSANet inspired)',
        'task': 'Multi-label Classification',
        'feature_type': 'CLIP4Clip (512-dim)',
        'total_classes': NUM_TOTAL_CLASSES,
        'normal_classes': NUM_NORMAL_CLASSES,
        'hazardous_classes': NUM_HAZARDOUS_CLASSES,
        'batch_size': BATCH_SIZE,
        'num_epochs': NUM_EPOCHS,
        'learning_rate': LEARNING_RATE,
        'weight_decay': WEIGHT_DECAY,
        'mlp_hidden_dim': MLP_HIDDEN_DIM,
        'mlp_dropout': MLP_DROPOUT,
        'sgnm_max_prototypes': SGNM_MAX_PROTOTYPES,
        'sgnm_min_prototypes': SGNM_MIN_PROTOTYPES,
        'sgnm_decoder_layers': SGNM_DECODER_LAYERS,
        'sgnm_hidden_dim': SGNM_HIDDEN_DIM,
        'sgnm_lambda_compact': SGNM_LAMBDA_COMPACT,
        'sgnm_lambda_recon': SGNM_LAMBDA_RECON,
        'sgnm_loss_weight': SGNM_LOSS_WEIGHT,
        'sgnm_margin': SGNM_MARGIN,
        'device': str(DEVICE),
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
    
    # Initialize model
    model = MLPWithSGNM(
        input_dim=512,
        hidden_dim=MLP_HIDDEN_DIM,
        num_classes=NUM_TOTAL_CLASSES,
        dropout=MLP_DROPOUT,
        sgnm_max_prototypes=SGNM_MAX_PROTOTYPES,
        sgnm_min_prototypes=SGNM_MIN_PROTOTYPES,
        sgnm_decoder_layers=SGNM_DECODER_LAYERS,
        sgnm_hidden_dim=SGNM_HIDDEN_DIM,
        sgnm_lambda_compact=SGNM_LAMBDA_COMPACT,
        sgnm_lambda_recon=SGNM_LAMBDA_RECON,
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.logger.info(f"\nModel: MLP + SG-NM")
    logger.logger.info(f"Total parameters: {total_params:,}")
    logger.logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Initialize prototypes from data
    initialize_prototypes(model, train_loader, DEVICE)
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    
    tracker = MetricsTracker(metric_name='macro_f1_all', mode='max')
    
    # Training loop
    logger.log_section("STARTING TRAINING")
    
    for epoch in range(1, NUM_EPOCHS + 1):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, epoch,
            sgnm_weight=SGNM_LOSS_WEIGHT
        )
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion)
        
        # Update LR
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        
        # Log
        logger.log_epoch_summary(
            epoch=epoch,
            total_epochs=NUM_EPOCHS,
            train_metrics={'loss_total': train_metrics['loss_total'], 'loss_cls': train_metrics['loss_cls']},
            val_metrics={
                'f1_all': val_metrics['macro_f1_all'],
                'f1_normal': val_metrics['macro_f1_normal'],
                'f1_hazardous': val_metrics['macro_f1_hazardous'],
                'loss': val_metrics['loss']
            },
            learning_rate=current_lr
        )
        
        # Track best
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

    # Build checkpoint file path
    checkpoint_dir = LOGGER_DIR / "checkpoints"
    best_model_path = checkpoint_dir / f"{logger.experiment_name}_best.pth"

    if best_model_path.exists():
        checkpoint = logger.load_checkpoint(
            model=model, 
            checkpoint_path=str(best_model_path),  # Pass the path
            load_best=True
        )
        logger.logger.info(f" Loaded best model from {best_model_path}")
    else:
        logger.logger.warning(f"Best model not found at {best_model_path}")
        checkpoint = None
    
    test_metrics = evaluate(model, test_loader, criterion)
    
    # Final results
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
    
    # Comparison
    logger.logger.info("-" * 60)
    logger.logger.info("Comparison with iSafetyBench Baseline (53.4%):")
    logger.logger.info(f"  Our MLP+SG-NM Macro F1: {test_metrics['macro_f1_all']*100:.2f}%")
    improvement = test_metrics['macro_f1_all']*100 - 53.4
    logger.logger.info(f"  {'✓' if improvement > 0 else '✗'} Difference: {improvement:+.2f}%")
    
    # Save final metrics
    final_metrics = {
        'best_val_epoch': tracker.best_epoch,
        'best_val_f1_all': tracker.best_value,
        'best_val_metrics': tracker.best_metrics,
        'test_metrics': test_metrics
    }
    logger.save_metrics(additional_info=final_metrics)
    
    logger.logger.info(f"\nAll logs saved to: {LOGGER_DIR}")
    logger.logger.info(f"Experiment name: {logger.experiment_name}")


if __name__ == "__main__":
    main()