import torch
from src.dataset import get_dataloaders
from src.model import create_mobilenet_v2, freeze_backbone, get_device
from src.train import fit, evaluate_on_loader

def main():
    device = get_device()
    print("Using device:", device)

    train_loader, val_loader, test_loader, classes = get_dataloaders(
        data_dir="data/processed",
        batch_size=16,
        num_workers=2,
    )
    print("Classes:", classes)

    num_classes = len(classes)
    model = create_mobilenet_v2(num_classes=num_classes, pretrained=True)
    model = freeze_backbone(model, freeze=True)
    model.to(device)

    counts = torch.zeros(num_classes)
    for _, targets in train_loader:
        for t in targets:
            counts[t] += 1
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes

    print("Class counts:", counts.tolist())
    print("Class weights:", weights.tolist())

    model = fit(
        model,
        train_loader,
        val_loader,
        device=device,
        class_weights=weights,
        epochs=20,
        lr=3e-4,
        weight_decay=1e-4,
        patience=5,
        use_amp=True,
        ckpt_path="best_mobilenetv2_covid.pth",
    )
    print("\nLoading best checkpoint and evaluating on TEST set...")
    model.load_state_dict(torch.load("best_mobilenetv2_covid.pth", map_location=device))
    model.to(device)
    evaluate_on_loader(model, test_loader, device)

if __name__ == "__main__":
    main()
