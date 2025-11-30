# src/analyze.py
import os
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

def evaluate_and_collect(model, loader, device, class_names, save_misclassified_dir=None):
    model.eval()
    all_preds = []
    all_labels = []

    if save_misclassified_dir is not None:
        save_misclassified_dir = Path(save_misclassified_dir)
        save_misclassified_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            _, preds = outputs.max(1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(targets.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)

    return cm, report
