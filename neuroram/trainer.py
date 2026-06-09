"""NeuroRAM Trainer - Training utilities for NeuroRAM memory system."""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from neuroram.architecture import NeuroRAM

class NeuroRAMTrainer:
    """Trainer for NeuroRAM memory system."""
    def __init__(self, model: NeuroRAM, lr=0.001, weight_decay=1e-4):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.loss_fn = nn.MSELoss()

    def train_step(self, keys, target_vectors, attention_mask=None):
        """Single training step."""
        self.model.train()
        self.optimizer.zero_grad()
        results = []
        for key in keys:
            vec = self.model.retrieve_torch(key)
            if vec is not None:
                results.append(vec)
        if results and target_vectors is not None:
            if isinstance(target_vectors, np.ndarray):
                targets = torch.tensor(target_vectors, dtype=torch.float32, device=self.model.device)
            else:
                targets = target_vectors.to(self.model.device)
            pred = torch.stack(results)
            if pred.shape != targets.shape:
                if pred.ndim == 1:
                    pred = pred.unsqueeze(0)
                if targets.ndim == 1:
                    targets = targets.unsqueeze(0)
                if pred.shape[0] > 0 and targets.shape[0] > 0:
                    pred = pred[:targets.shape[0], :targets.shape[1]]
            loss = self.loss_fn(pred, targets)
            loss.backward()
            self.optimizer.step()
            return loss.item()
        return 0.0

    def train_with_pairs(self, pos_keys, neg_keys, target_vec=None):
        """Train with positive and negative key pairs."""
        self.model.train()
        self.optimizer.zero_grad()
        pos_results = []
        for key in pos_keys:
            vec = self.model.retrieve(key)
            if vec is not None:
                pos_results.append(vec)
        loss = 0.0
        if pos_results and target_vec is not None:
            targets = torch.tensor(target_vec, dtype=torch.float32, device=self.model.device)
            pred = torch.stack(pos_results)
            loss = self.loss_fn(pred[:, :targets.shape[0]], targets)
            loss.backward()
            self.optimizer.step()
        return loss.item() if loss > 0 else 0.0

    def save_checkpoint(self, path):
        """Save training checkpoint."""
        torch.save({
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
        }, path)

    def load_checkpoint(self, path):
        """Load training checkpoint."""
        state = torch.load(path, map_location=self.model.device)
        self.model.load_state_dict(state['model_state'])
        self.optimizer.load_state_dict(state['optimizer_state'])

class TrainingDataset:
    """Simple dataset for NeuroRAM training."""
    def __init__(self):
        self.items = []

    def add(self, key, vector):
        """Add a training item."""
        self.items.append((key, vector))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]