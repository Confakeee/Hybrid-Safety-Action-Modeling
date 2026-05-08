"""
Universal Experiment Logger for PyTorch Projects
Author: Research Team
Date: 2026
Description: A reusable logging module for experiment tracking, checkpointing, and metrics management
"""

import logging
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union
import torch
import torch.nn as nn
from torch.optim import Optimizer


class ExperimentLogger:
    """
    Universal experiment logger for PyTorch projects.
    
    Features:
    - Automatic experiment naming with timestamps
    - File and console logging
    - JSON metrics persistence
    - Model checkpointing (best and latest)
    - Configuration logging
    - Flexible metric tracking
    
    Usage:
        logger = ExperimentLogger("./logs", experiment_name="my_experiment")
        logger.log_config(config_dict)
        logger.log_metrics({"loss": 0.5, "acc": 0.95}, epoch=10, phase="val")
        logger.save_checkpoint(model, optimizer, epoch, metrics, is_best=True)
    """
    
    def __init__(
        self,
        log_dir: Union[str, Path],
        experiment_name: Optional[str] = None,
        enable_console: bool = True,
        enable_file: bool = True,
        save_checkpoints: bool = True,
        checkpoint_frequency: int = 1
    ):
        """
        Args:
            log_dir: Directory to save all logs and checkpoints
            experiment_name: Name of the experiment (auto-generated if None)
            enable_console: Whether to print logs to console
            enable_file: Whether to save logs to file
            save_checkpoints: Whether to save model checkpoints
            checkpoint_frequency: Save checkpoint every N epochs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate experiment name with timestamp
        if experiment_name is None:
            experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_name = experiment_name
        
        # Setup directories
        self.log_file = self.log_dir / f"{experiment_name}.log"
        self.metrics_file = self.log_dir / f"{experiment_name}_metrics.json"
        
        if save_checkpoints:
            self.checkpoint_dir = self.log_dir / "checkpoints"
            self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.save_checkpoints = save_checkpoints
        self.checkpoint_frequency = checkpoint_frequency
        
        # Setup logging
        self.logger = self._setup_logger(enable_console, enable_file)
        
        # Store configuration
        self.config = {}
        self.metrics_history = []
    
    def _setup_logger(self, enable_console: bool, enable_file: bool) -> logging.Logger:
        """Configure logger with file and console handlers"""
        logger = logging.getLogger(self.experiment_name)
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        if enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        
        if enable_file:
            file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        return logger
    
    def log_config(self, config: Dict[str, Any], section: str = "CONFIGURATION"):
        """
        Log experiment configuration.
        
        Args:
            config: Dictionary of configuration parameters
            section: Section header for logging
        """
        self.config = config
        self.logger.info("=" * 80)
        self.logger.info(f"{section}")
        self.logger.info("=" * 80)
        
        # Find max key length for alignment
        max_key_len = max(len(str(k)) for k in config.keys()) if config else 0
        
        for key, value in config.items():
            self.logger.info(f"  {str(key):>{max_key_len}} : {value}")
        
        self.logger.info("=" * 80)
    
    def log_metrics(
        self,
        metrics: Dict[str, Any],
        epoch: Optional[int] = None,
        phase: str = "train",
        indent: int = 0
    ):
        """
        Log metrics for a specific phase/epoch.
        
        Args:
            metrics: Dictionary of metric names and values
            epoch: Current epoch number (optional)
            phase: Training phase ('train', 'val', 'test')
            indent: Number of spaces to indent
        """
        indent_str = " " * indent
        
        if epoch is not None:
            self.logger.info(f"{indent_str}[{phase.upper()}] Epoch {epoch:3d}:")
        else:
            self.logger.info(f"{indent_str}[{phase.upper()}] Results:")
        
        # Find max key length for alignment
        max_key_len = max(len(str(k)) for k in metrics.keys()) if metrics else 0
        
        for key, value in metrics.items():
            if isinstance(value, float):
                self.logger.info(f"{indent_str}  {str(key):>{max_key_len}} : {value:.6f}")
            else:
                self.logger.info(f"{indent_str}  {str(key):>{max_key_len}} : {value}")
        
        # Store metrics in history
        self.metrics_history.append({
            'timestamp': datetime.now().isoformat(),
            'epoch': epoch,
            'phase': phase,
            'metrics': metrics
        })
    
    def log_best_model(
        self,
        epoch: int,
        metrics: Dict[str, Any],
        metric_name: str = "val_f1"
    ):
        """
        Log when a new best model is found.
        
        Args:
            epoch: Current epoch number
            metrics: Dictionary of metrics for the best model
            metric_name: Name of the primary metric for logging
        """
        self.logger.info(f"  ★ New best model! (Epoch {epoch})")
        
        for key, value in metrics.items():
            if isinstance(value, float):
                self.logger.info(f"      {key}: {value:.6f}")
            else:
                self.logger.info(f"      {key}: {value}")
    
    def log_epoch_summary(
        self,
        epoch: int,
        total_epochs: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        learning_rate: float
    ):
        """
        Log a formatted summary for each epoch.
        
        Args:
            epoch: Current epoch number
            total_epochs: Total number of epochs
            train_metrics: Training metrics dictionary
            val_metrics: Validation metrics dictionary
            learning_rate: Current learning rate
        """
        self.logger.info("-" * 60)
        self.logger.info(
            f"Epoch [{epoch:3d}/{total_epochs}] | LR: {learning_rate:.2e}"
        )
        
        # Training metrics
        train_str = " | ".join([f"{k}={v:.4f}" for k, v in train_metrics.items()])
        self.logger.info(f"  Train: {train_str}")
        
        # Validation metrics
        val_str = " | ".join([f"{k}={v:.4f}" for k, v in val_metrics.items()])
        self.logger.info(f"  Val:   {val_str}")
        self.logger.info("-" * 60)
    
    def save_metrics(self, additional_info: Optional[Dict] = None):
        """
        Save all logged metrics to JSON file.
        
        Args:
            additional_info: Extra information to include (e.g., test results)
        """
        output = {
            'experiment_name': self.experiment_name,
            'config': self.config,
            'metrics_history': self.metrics_history,
            'timestamp': datetime.now().isoformat()
        }
        
        if additional_info:
            output['additional_info'] = additional_info
        
        with open(self.metrics_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Metrics saved to {self.metrics_file}")
    
    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
        scheduler_state: Optional[Dict] = None,
        additional_info: Optional[Dict] = None
    ):
        """
        Save model checkpoint.
        
        Args:
            model: PyTorch model
            optimizer: PyTorch optimizer
            epoch: Current epoch number
            metrics: Current metrics dictionary
            is_best: Whether this is the best model so far
            scheduler_state: Optional scheduler state dict
            additional_info: Optional additional info to save
        """
        if not self.save_checkpoints:
            return
        
        # Save regular checkpoint based on frequency
        if epoch % self.checkpoint_frequency == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                'config': self.config
            }
            
            if scheduler_state:
                checkpoint['scheduler_state_dict'] = scheduler_state
            
            if additional_info:
                checkpoint['additional_info'] = additional_info
            
            # Save latest checkpoint
            latest_path = self.checkpoint_dir / f"{self.experiment_name}_latest.pth"
            torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                'config': self.config
            }
            
            if scheduler_state:
                best_checkpoint['scheduler_state_dict'] = scheduler_state
            
            best_path = self.checkpoint_dir / f"{self.experiment_name}_best.pth"
            torch.save(best_checkpoint, best_path)
            self.logger.info(f"Best model saved to {best_path}")
    
    def load_checkpoint(
        self,
        model: nn.Module,
        checkpoint_path: Union[str, Path],
        optimizer: Optional[Optimizer] = None,
        load_best: bool = True
    ) -> Dict:
        """
        Load a model checkpoint.
        
        Args:
            model: PyTorch model to load weights into
            checkpoint_path: Path to checkpoint file (if None, loads best/latest)
            optimizer: Optional optimizer to load state into
            load_best: If True and checkpoint_path is None, loads best model
            
        Returns:
            Dictionary containing checkpoint information
        """
        if checkpoint_path is None:
            if load_best:
                checkpoint_path = self.checkpoint_dir / f"{self.experiment_name}_best.pth"
            else:
                checkpoint_path = self.checkpoint_dir / f"{self.experiment_name}_latest.pth"
        
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if provided
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")
        self.logger.info(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        
        if 'metrics' in checkpoint:
            self.logger.info(f"  Metrics: {checkpoint['metrics']}")
        
        return checkpoint
    
    def log_separator(self, char: str = "=", length: int = 80):
        """Log a separator line"""
        self.logger.info(char * length)
    
    def log_section(self, title: str, char: str = "=", length: int = 80):
        """Log a section header"""
        self.logger.info(char * length)
        self.logger.info(title.center(length))
        self.logger.info(char * length)
    
    def log_warning(self, message: str):
        """Log a warning message"""
        self.logger.warning(message)
    
    def log_error(self, message: str):
        """Log an error message"""
        self.logger.error(message)
    
    def get_experiment_info(self) -> Dict:
        """Get experiment information summary"""
        return {
            'experiment_name': self.experiment_name,
            'log_dir': str(self.log_dir),
            'log_file': str(self.log_file),
            'metrics_file': str(self.metrics_file),
            'checkpoint_dir': str(self.checkpoint_dir) if self.save_checkpoints else None,
            'num_metrics_records': len(self.metrics_history)
        }


class MetricsTracker:
    """
    Helper class for tracking best metrics during training.
    
    Usage:
        tracker = MetricsTracker(metric_name='val_f1', mode='max')
        for epoch in range(num_epochs):
            val_f1 = validate()
            is_best = tracker.update(val_f1, epoch, {'val_f1': val_f1})
    """
    
    def __init__(self, metric_name: str = 'val_f1', mode: str = 'max'):
        """
        Args:
            metric_name: Name of the primary metric to track
            mode: 'max' for higher-is-better, 'min' for lower-is-better
        """
        self.metric_name = metric_name
        self.mode = mode
        self.best_value = -float('inf') if mode == 'max' else float('inf')
        self.best_epoch = -1
        self.best_metrics = None
    
    def update(self, current_value: float, epoch: int, metrics: Dict) -> bool:
        """
        Update tracker with current metrics.
        
        Returns:
            True if current model is the best so far
        """
        is_best = False
        
        if self.mode == 'max':
            if current_value > self.best_value:
                is_best = True
                self.best_value = current_value
                self.best_epoch = epoch
                self.best_metrics = metrics.copy()
        else:  # min mode
            if current_value < self.best_value:
                is_best = True
                self.best_value = current_value
                self.best_epoch = epoch
                self.best_metrics = metrics.copy()
        
        return is_best
    
    def get_best_info(self) -> Dict:
        """Get information about the best model"""
        return {
            'metric_name': self.metric_name,
            'best_value': self.best_value,
            'best_epoch': self.best_epoch,
            'best_metrics': self.best_metrics
        }
    
    def reset(self):
        """Reset tracker"""
        self.best_value = -float('inf') if self.mode == 'max' else float('inf')
        self.best_epoch = -1
        self.best_metrics = None