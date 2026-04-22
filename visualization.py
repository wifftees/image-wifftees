import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from typing import Dict, List, Optional


FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

MNIST_CLASSES = [str(i) for i in range(10)]


def _denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    img = img_tensor.squeeze().numpy()
    img = img * 0.5 + 0.5
    return np.clip(img, 0, 1)


def plot_single_history(history: Dict[str, List[float]],
                        title: str,
                        save_path: Optional[str] = None):
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title, fontsize=14)

    ax1.plot(epochs, history['train_loss'], label="Train")
    ax1.plot(epochs, history['test_loss'],  label="Test")
    ax1.set_xlabel("Эпоха")
    ax1.set_ylabel("Потеря (Cross-Entropy)")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, [a * 100 for a in history['train_acc']], label="Train")
    ax2.plot(epochs, [a * 100 for a in history['test_acc']],  label="Test")
    ax2.set_xlabel("Эпоха")
    ax2.set_ylabel("Точность (%)")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"График сохранён: {save_path}")
    plt.close(fig)


def plot_all_curves(experiments: Dict[str, Dict[str, List[float]]],
                    save_path: str = "all_learning_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Все кривые обучения (Задание 10)", fontsize=15)

    colors = plt.cm.tab10(np.linspace(0, 1, len(experiments)))

    for (name, hist), color in zip(experiments.items(), colors):
        epochs = range(1, len(hist['test_loss']) + 1)

        axes[0].plot(epochs, hist['test_loss'],
                     label=f"{name} (test)",
                     color=color, linewidth=1.8)
        axes[0].plot(epochs, hist['train_loss'],
                     label=f"{name} (train)",
                     color=color, linewidth=1.0, linestyle="--", alpha=0.6)

        axes[1].plot(epochs, [a * 100 for a in hist['test_acc']],
                     label=f"{name} (test)",
                     color=color, linewidth=1.8)
        axes[1].plot(epochs, [a * 100 for a in hist['train_acc']],
                     label=f"{name} (train)",
                     color=color, linewidth=1.0, linestyle="--", alpha=0.6)

    axes[0].set_title("Потеря (Cross-Entropy Loss)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=7)
    axes[0].grid(True)

    axes[1].set_title("Точность (Accuracy)")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=7)
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Все кривые сохранены: {save_path}")
    plt.close(fig)


def plot_most_similar_grid(logits: torch.Tensor,
                            labels: torch.Tensor,
                            images: torch.Tensor,
                            class_names: Optional[List[str]] = None,
                            save_path: str = "most_similar.png"):
    num_classes = logits.size(1)
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    fig = plt.figure(figsize=(22, 22))
    fig.suptitle("Изображение класса C, наиболее похожее на класс T\n"
                 "(строка=истинный класс C, столбец=целевой класс T)",
                 fontsize=13)

    gs = gridspec.GridSpec(num_classes, num_classes,
                           left=0.05, right=0.98,
                           top=0.92, bottom=0.02,
                           hspace=0.05, wspace=0.05)

    for c in range(num_classes):
        mask_c = (labels == c).nonzero(as_tuple=True)[0]

        if len(mask_c) == 0:
            continue

        logits_c = logits[mask_c]
        images_c = images[mask_c]

        for t in range(num_classes):
            ax = fig.add_subplot(gs[c, t])
            ax.axis("off")

            best_idx = logits_c[:, t].argmax().item()
            best_img = _denormalize(images_c[best_idx])

            edge_color = "green" if c == t else "none"
            ax.imshow(best_img, cmap="gray", vmin=0, vmax=1)
            for spine in ax.spines.values():
                spine.set_edgecolor(edge_color)
                spine.set_linewidth(2)

            if t == 0:
                ax.set_ylabel(class_names[c], fontsize=7, rotation=0,
                              labelpad=40, va="center")
            if c == 0:
                ax.set_title(class_names[t], fontsize=7, rotation=45, ha="left")

    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"Сетка похожих изображений сохранена: {save_path}")
    plt.close(fig)
