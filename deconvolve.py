"""Cell type deconvolution with PyTorch. Estimates proportions from bulk RNA-seq."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import nnls
from typing import Literal


class Model(nn.Module):
    """A[i,j] = scale[i] * p[type(j)] * W[i,j]"""
    def __init__(self, n_samples, n_cells, n_types, type_idx, bounds, device):
        super().__init__()
        self.type_idx, self.bounds = type_idx, bounds
        self.p = nn.Parameter(torch.zeros(n_types, device=device))
        self.s = nn.Parameter(torch.ones(n_samples, device=device))
        self.w = nn.Parameter(torch.zeros(n_samples, n_cells, device=device))
    
    def forward(self, S):
        p = F.softmax(self.p, dim=0)
        W = torch.cat([F.softmax(self.w[:, a:b], dim=1) for a, b in self.bounds], dim=1)
        A = F.softplus(self.s)[:, None] * p[self.type_idx] * W
        return A @ S
    
    def proportions(self):
        return F.softmax(self.p, dim=0).detach().cpu().numpy()


def deconvolve(
    bulk: np.ndarray,
    reference: np.ndarray,
    cell_type_labels: list[int],
    norm: Literal["per_row", "global"] = "per_row",
    lr: float = 0.01,
    max_iters: int = 5000,
    tol: float = 1e-6,
    verbose: bool = True,
) -> tuple[np.ndarray, list[float]]:
    """
    Deconvolve bulk RNA-seq to estimate cell type proportions.
    
    Args:
        bulk: (n_samples, n_genes) bulk expression
        reference: (n_cells, n_genes) single-cell reference  
        cell_type_labels: type index (0 to K-1) for each cell
        norm: "per_row" (each row to unit length) or "global" (whole matrix)
        lr, max_iters, tol: optimization params
    
    Returns:
        proportions: (n_types,) estimated proportions
        loss_history: loss values during training
    """
    device = torch.device("cuda" if torch.cuda.is_available() else 
                         "mps" if torch.backends.mps.is_available() else "cpu")
    
    B = torch.tensor(bulk, dtype=torch.float32, device=device)
    S = torch.tensor(reference, dtype=torch.float32, device=device)
    n_samples, n_genes, n_cells = B.shape[0], B.shape[1], S.shape[0]
    n_types = max(cell_type_labels) + 1
    
    # Normalize
    if norm == "per_row":
        B, S = B / (B.norm(dim=1, keepdim=True) + 1e-8), S / (S.norm(dim=1, keepdim=True) + 1e-8)
    else:  # global
        B, S = B / (B.norm() + 1e-8), S / (S.norm() + 1e-8)
    
    # Sort by type, compute boundaries
    idx = np.argsort(cell_type_labels)
    S, labels = S[idx], [cell_type_labels[i] for i in idx]
    counts = [labels.count(t) for t in range(n_types)]
    bounds = [(sum(counts[:t]), sum(counts[:t+1])) for t in range(n_types)]
    
    if verbose:
        print(f"Device: {device}, Bulk: {n_samples}×{n_genes}, Ref: {n_cells}, Types: {n_types}")
    
    # Model + NNLS init
    model = Model(n_samples, n_cells, n_types, torch.tensor(labels, device=device), bounds, device)
    sig = np.array([S[a:b].cpu().numpy().mean(0) for a, b in bounds])
    p0, _ = nnls(sig.T, B.cpu().numpy().mean(0))
    p0 = np.clip(p0 / (p0.sum() + 1e-8), 0.01, 0.99)
    model.p.data = torch.tensor(np.log(p0 + 1e-8), dtype=torch.float32, device=device)
    
    # Optimize
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=100)
    loss_hist, prev = [], float('inf')
    
    for i in range(max_iters):
        opt.zero_grad()
        loss = torch.norm(model(S) - B)
        loss.backward()
        opt.step()
        loss_hist.append(loss.item())
        sched.step(loss.item())
        if abs(prev - loss.item()) < tol:
            break
        prev = loss.item()
        if verbose and (i+1) % 500 == 0:
            print(f"Iter {i+1}: loss={loss.item():.4f}")
    
    if verbose:
        print(f"Done: {np.round(model.proportions(), 4)}, loss={loss_hist[-1]:.4f}")
    return model.proportions(), loss_hist
