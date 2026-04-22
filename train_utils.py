import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from typing import Dict, List, Optional, Tuple


def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,)),
    ])


def load_mnist(batch_size: int = 128, data_dir: str = "./data") -> Tuple[DataLoader, DataLoader]:
    tf = get_transform()
    train_ds = datasets.MNIST(root=data_dir, train=True,  download=True, transform=tf)
    test_ds  = datasets.MNIST(root=data_dir, train=False, download=True, transform=tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    print(f"MNIST: {len(train_ds)} обучающих, {len(test_ds)} тестовых изображений")
    return train_loader, test_loader


def load_fashion_mnist(batch_size: int = 128, data_dir: str = "./data") -> Tuple[DataLoader, DataLoader]:
    tf = get_transform()
    train_ds = datasets.FashionMNIST(root=data_dir, train=True,  download=True, transform=tf)
    test_ds  = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    print(f"FashionMNIST: {len(train_ds)} обучающих, {len(test_ds)} тестовых изображений")
    return train_loader, test_loader


def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    criterion: nn.Module,
                    device: torch.device,
                    head: int = 1) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images, head=head)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(dim=1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def evaluate(model: nn.Module,
             loader: DataLoader,
             criterion: nn.Module,
             device: torch.device,
             head: int = 1) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images, head=head)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(dim=1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train_model(model: nn.Module,
                train_loader: DataLoader,
                test_loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                criterion: nn.Module,
                device: torch.device,
                num_epochs: int,
                head: int = 1,
                secondary_loader: Optional[DataLoader] = None,
                secondary_head: int = 1,
                desc: str = "") -> Dict[str, List[float]]:
    history: Dict[str, List[float]] = {
        'train_loss': [], 'test_loss': [],
        'train_acc':  [], 'test_acc':  [],
    }
    if secondary_loader is not None:
        history['sec_loss'] = []
        history['sec_acc']  = []

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, head=head
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device, head=head
        )

        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        sec_str = ""
        if secondary_loader is not None:
            sec_loss, sec_acc = evaluate(
                model, secondary_loader, criterion, device, head=secondary_head
            )
            history['sec_loss'].append(sec_loss)
            history['sec_acc'].append(sec_acc)
            sec_str = f" | Secondary Loss: {sec_loss:.4f}, Acc: {sec_acc:.4f}"

        print(f"{desc} Epoch [{epoch+1:02d}/{num_epochs}] "
              f"Train: loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"Test:  loss={test_loss:.4f} acc={test_acc:.4f}"
              + sec_str)

    return history


def get_all_logits(model: nn.Module,
                   loader: DataLoader,
                   device: torch.device,
                   head: int = 2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits = []
    all_labels = []
    all_images = []

    with torch.no_grad():
        for imgs, lbls in loader:
            imgs_dev = imgs.to(device)
            logits = model(imgs_dev, head=head)

            all_logits.append(logits.cpu())
            all_labels.append(lbls)
            all_images.append(imgs)

    return (
        torch.cat(all_logits, dim=0),
        torch.cat(all_labels, dim=0),
        torch.cat(all_images, dim=0),
    )
