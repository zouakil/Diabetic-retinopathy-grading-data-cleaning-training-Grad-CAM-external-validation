"""
engine.py - Training and evaluation loops, for a 5-class or an ordinal head.

CONTENTS
    OrdinalLoss      BCE on the 4 cumulative targets [y>0, y>1, y>2, y>3]
    to_probs         model outputs -> (N, 5) grade probabilities, for both heads
    predict          grade probabilities -> predicted grade
    train_one_epoch  one pass over the training loader, mixed precision on CUDA.
                     Returns the mean training loss.
    evaluate         one pass over a loader without gradients. Returns a dict:
                     loss, acc, qwk, auc_macro, auc_referable, sensitivity (recall
                     per grade), confusion (5x5 matrix), probs and y_true.

HEADS
    "ce"       5 logits, softmax, cross-entropy (v2)
    "ordinal"  4 logits, logit k = score of "grade > k" (CORAL-style). Grade
               probabilities are differences of the cumulative ones, made monotone
               first. The predicted grade is the number of "grade > k" above 0.5,
               which respects the order of the grades. P(referable) = P(grade > 1).

METRICS
    qwk            quadratic weighted kappa on the predicted grade (main metric)
    auc_macro      mean of the five one-vs-rest AUCs
    auc_referable  AUC of "grade 2 or higher" using the summed probability of
                   grades 2 to 4
    sensitivity    recall per grade, from the confusion matrix

NOTES
    - Works on CPU too (autocast and the grad scaler are enabled only on CUDA).
    - When the epoch is chosen on a set, metrics on that same set are optimistic:
      report the final numbers on a set that was never used for a choice.
"""
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import cohen_kappa_score, roc_auc_score, confusion_matrix

NUM_CLASSES = 5


class OrdinalLoss(nn.Module):
    """Binary cross-entropy on the cumulative targets y > k, k = 0..3."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.register_buffer("ks", torch.arange(num_classes - 1))

    def forward(self, logits, y):
        target = (y[:, None] > self.ks[None, :]).float()
        return nn.functional.binary_cross_entropy_with_logits(logits.float(), target)


def to_probs(outputs, head="ce"):
    """(N, 5) grade probabilities as a float32 tensor."""
    outputs = outputs.float()
    if head == "ce":
        return torch.softmax(outputs, dim=1)
    cum = torch.sigmoid(outputs)                       # P(y > k), k = 0..3
    cum = torch.cummin(cum, dim=1).values              # enforce P(y>0) >= P(y>1) >= ...
    ones = torch.ones_like(cum[:, :1])
    zeros = torch.zeros_like(cum[:, :1])
    ext = torch.cat([ones, cum, zeros], dim=1)         # P(y > -1) = 1, P(y > 4) = 0
    return ext[:, :-1] - ext[:, 1:]


def predict(probs, head="ce"):
    """Predicted grade from (N, 5) numpy probabilities."""
    if head == "ce":
        return probs.argmax(axis=1)
    cum = 1 - np.cumsum(probs, axis=1)[:, :-1]          # P(y > k)
    return (cum > 0.5).sum(axis=1)


def _autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=device.type == "cuda")


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, scheduler=None):
    """scheduler, if given, is stepped once per batch (per-iteration schedules)."""
    model.train()
    total_loss, n = 0.0, 0
    for images, labels in tqdm(loader, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device):                        # mixed precision on CUDA
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * images.size(0)
        n += images.size(0)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, head="ce", tta=False):
    """tta=True averages the probabilities of the image and its horizontal flip."""
    model.eval()
    total_loss, n = 0.0, 0
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device):
            outputs = model(images)
            loss = criterion(outputs, labels)
        probs = to_probs(outputs, head)
        if tta:
            with _autocast(device):
                probs = (probs + to_probs(model(torch.flip(images, dims=[3])), head)) / 2
        total_loss += loss.item() * images.size(0)
        n += images.size(0)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    return {"loss": total_loss / n, **metrics_from_probs(probs, y_true, head)}


def metrics_from_probs(probs, y_true, head="ce"):
    y_pred = predict(probs, head)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = (cm.diagonal() / cm.sum(axis=1)).round(3)
    return {
        "acc": float((y_pred == y_true).mean()),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "auc_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro",
                                         labels=list(range(NUM_CLASSES)))),
        # "referable DR" = grade 2 or higher: the clinically important yes/no question
        "auc_referable": float(roc_auc_score(y_true >= 2, probs[:, 2:].sum(axis=1))),
        "sensitivity": sens,                           # recall per grade
        "confusion": cm,
        "probs": probs,
        "y_true": y_true,
        "y_pred": y_pred,
    }
