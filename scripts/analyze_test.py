import torch
from src.dataset import get_dataloaders
from src.model import create_mobilenet_v2, get_device
from src.analyze import evaluate_and_collect

def main():
    device = get_device()
    train_loader, val_loader, test_loader, classes = get_dataloaders(
        data_dir="data/processed",
        batch_size=16,
        num_workers=2,
    )
    num_classes = len(classes)
    print("Classes:", classes)

    model = create_mobilenet_v2(num_classes=num_classes, pretrained=False)
    state = torch.load("best_mobilenetv2_covid.pth", map_location=device)
    model.load_state_dict(state)
    model.to(device)

    cm, report = evaluate_and_collect(model, test_loader, device, classes)

    print("Confusion matrix:\n", cm)
    print("\nClassification report:\n", report)

if __name__ == "__main__":
    main()
