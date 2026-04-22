import os
import torch
import torch.nn as nn

from model import TwoHeadCNN
from train_utils import (
    load_mnist,
    load_fashion_mnist,
    train_model,
    get_all_logits,
)
from visualization import (
    plot_single_history,
    plot_all_curves,
    plot_most_similar_grid,
    FASHION_CLASSES,
)

BATCH_SIZE   = 128
LR           = 1e-3
NUM_EPOCHS   = 12
RESULTS_DIR  = "results"
CHECKPOINT   = os.path.join(RESULTS_DIR, "checkpoint_after_mnist.pth")

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def make_optimizer(model: TwoHeadCNN, lr: float = LR) -> torch.optim.Adam:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(trainable_params, lr=lr)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    device = get_device()
    print(f"Используем устройство: {device}")

    print("\n" + "="*60)
    print("Загрузка данных (MNIST + FashionMNIST)")
    print("="*60)

    mnist_train, mnist_test     = load_mnist(BATCH_SIZE)
    fashion_train, fashion_test = load_fashion_mnist(BATCH_SIZE)

    criterion = nn.CrossEntropyLoss()

    print("\n" + "="*60)
    print("ЗАДАНИЕ 3-4: Обучение CNN на MNIST (голова 1)")
    print("="*60)

    model = TwoHeadCNN(num_classes_1=10, num_classes_2=10).to(device)
    print(f"Параметров в модели: {model.count_trainable():,}")

    optimizer = make_optimizer(model)

    history_step4 = train_model(
        model, mnist_train, mnist_test,
        optimizer, criterion, device,
        num_epochs=NUM_EPOCHS,
        head=1,
        desc="[Step 4 MNIST]",
    )

    plot_single_history(
        history_step4,
        title="Задание 4: MNIST (голова 1)",
        save_path=os.path.join(RESULTS_DIR, "step4_mnist.png"),
    )

    final_acc_mnist = history_step4['test_acc'][-1]
    print(f"\nТочность на MNIST test: {final_acc_mnist*100:.2f}%")

    print("\n" + "="*60)
    print("ЗАДАНИЕ 5: Сохранение весов модели")
    print("="*60)

    torch.save(model.state_dict(), CHECKPOINT)
    print(f"Веса сохранены в {CHECKPOINT}")

    print("\n" + "="*60)
    print("ЗАДАНИЕ 6: FashionMNIST, backbone заморожен (голова 2)")
    print("="*60)

    model.freeze_shared()
    print(f"Обучаемых параметров после заморозки: {model.count_trainable():,}")

    optimizer_step6 = make_optimizer(model)

    history_step6_h2 = train_model(
        model, fashion_train, fashion_test,
        optimizer_step6, criterion, device,
        num_epochs=NUM_EPOCHS,
        head=2,
        desc="[Step 6 Fashion frozen]",
    )

    plot_single_history(
        history_step6_h2,
        title="Задание 6: FashionMNIST, backbone заморожен",
        save_path=os.path.join(RESULTS_DIR, "step6_fashion_frozen.png"),
    )
    print(f"Точность FashionMNIST test: {history_step6_h2['test_acc'][-1]*100:.2f}%")

    print("\n" + "="*60)
    print("ЗАДАНИЕ 7: FashionMNIST, backbone разморожен (fine-tuning)")
    print("="*60)

    model.unfreeze_shared()
    print(f"Обучаемых параметров после разморозки: {model.count_trainable():,}")

    optimizer_step7 = make_optimizer(model, lr=LR * 0.1)

    history_step7_h2 = train_model(
        model, fashion_train, fashion_test,
        optimizer_step7, criterion, device,
        num_epochs=NUM_EPOCHS,
        head=2,
        secondary_loader=mnist_test,
        secondary_head=1,
        desc="[Step 7 Fashion unfreeze]",
    )

    history_step7_h1 = {
        'train_loss': [],
        'test_loss':  history_step7_h2.get('sec_loss', []),
        'train_acc':  [],
        'test_acc':   history_step7_h2.get('sec_acc',  []),
    }

    plot_single_history(
        history_step7_h2,
        title="Задание 7: FashionMNIST fine-tuning (голова 2)",
        save_path=os.path.join(RESULTS_DIR, "step7_fashion_finetuned.png"),
    )
    print(f"Точность FashionMNIST test: {history_step7_h2['test_acc'][-1]*100:.2f}%")
    if history_step7_h2.get('sec_acc'):
        print(f"Точность MNIST test (голова 1): {history_step7_h2['sec_acc'][-1]*100:.2f}%")

    print("\n" + "="*60)
    print("ЗАДАНИЕ 8: Загрузка сохранённых весов + обучение головы 2 (backbone разморожен)")
    print("="*60)

    model_s8 = TwoHeadCNN().to(device)
    model_s8.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    print("Веса успешно загружены из", CHECKPOINT)

    optimizer_step8 = make_optimizer(model_s8, lr=LR * 0.5)

    history_step8_h2 = train_model(
        model_s8, fashion_train, fashion_test,
        optimizer_step8, criterion, device,
        num_epochs=NUM_EPOCHS,
        head=2,
        secondary_loader=mnist_test,
        secondary_head=1,
        desc="[Step 8 Fashion from_scratch_unfreeze]",
    )

    history_step8_h1 = {
        'train_loss': [],
        'test_loss':  history_step8_h2.get('sec_loss', []),
        'train_acc':  [],
        'test_acc':   history_step8_h2.get('sec_acc',  []),
    }

    plot_single_history(
        history_step8_h2,
        title="Задание 8: FashionMNIST из сохранённых весов",
        save_path=os.path.join(RESULTS_DIR, "step8_fashion_loaded.png"),
    )
    print(f"Точность FashionMNIST test: {history_step8_h2['test_acc'][-1]*100:.2f}%")

    print("\n" + "="*60)
    print("ЗАДАНИЕ 9: Случайная инициализация + заморозка первых N conv-слоёв")
    print("="*60)

    N_FREEZE = 1

    model_s9 = TwoHeadCNN().to(device)
    model_s9.randomize_all_weights()
    model_s9.freeze_first_n_conv(N_FREEZE)

    print(f"Заморожено conv-блоков: {N_FREEZE}")
    print(f"Обучаемых параметров: {model_s9.count_trainable():,}")

    optimizer_step9 = make_optimizer(model_s9)

    history_step9_h2 = train_model(
        model_s9, fashion_train, fashion_test,
        optimizer_step9, criterion, device,
        num_epochs=NUM_EPOCHS,
        head=2,
        desc="[Step 9 Random+Freeze]",
    )

    plot_single_history(
        history_step9_h2,
        title=f"Задание 9: FashionMNIST, случайные веса, заморожено {N_FREEZE} conv-слоёв",
        save_path=os.path.join(RESULTS_DIR, "step9_random_frozen.png"),
    )
    print(f"Точность FashionMNIST test: {history_step9_h2['test_acc'][-1]*100:.2f}%")

    print("\n" + "="*60)
    print("ЗАДАНИЕ 10: Все кривые обучения на одном графике")
    print("="*60)

    all_experiments = {
        "Step4 MNIST (head1)":              history_step4,
        "Step6 Fashion frozen backbone":    history_step6_h2,
        "Step7 Fashion fine-tuned":         history_step7_h2,
        "Step8 Fashion from saved weights": history_step8_h2,
        "Step9 Fashion random+freeze":      history_step9_h2,
    }

    plot_all_curves(
        all_experiments,
        save_path=os.path.join(RESULTS_DIR, "step10_all_curves.png"),
    )

    print("\n" + "="*60)
    print("ЗАДАНИЕ 11: Поиск похожих изображений (наиболее conf. к другому классу)")
    print("="*60)

    candidates = {
        "step6": (history_step6_h2['test_acc'][-1], model),
        "step7": (history_step7_h2['test_acc'][-1], model),
        "step8": (history_step8_h2['test_acc'][-1], model_s8),
        "step9": (history_step9_h2['test_acc'][-1], model_s9),
    }

    best_name = max(candidates, key=lambda k: candidates[k][0])
    best_acc, best_model = candidates[best_name]
    print(f"Лучшая модель: {best_name}, точность на FashionMNIST test: {best_acc*100:.2f}%")

    logits, labels, images = get_all_logits(best_model, fashion_test, device, head=2)
    print(f"Собрано {len(logits)} тестовых изображений FashionMNIST")

    plot_most_similar_grid(
        logits, labels, images,
        class_names=FASHION_CLASSES,
        save_path=os.path.join(RESULTS_DIR, "step11_most_similar.png"),
    )

    print("\n" + "="*60)
    print("ИТОГИ")
    print("="*60)
    print(f"MNIST        (Step 4, head1): {history_step4['test_acc'][-1]*100:.2f}%")
    print(f"Fashion Step 6 (frozen):      {history_step6_h2['test_acc'][-1]*100:.2f}%")
    print(f"Fashion Step 7 (fine-tune):   {history_step7_h2['test_acc'][-1]*100:.2f}%")
    print(f"Fashion Step 8 (from saved):  {history_step8_h2['test_acc'][-1]*100:.2f}%")
    print(f"Fashion Step 9 (random+frz):  {history_step9_h2['test_acc'][-1]*100:.2f}%")
    print(f"\nВсе результаты сохранены в папке: {RESULTS_DIR}/")
    print("="*60)


if __name__ == "__main__":
    main()
