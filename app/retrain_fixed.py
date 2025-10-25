import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
import os
import json
from torch.utils.data import DataLoader
import numpy as np


def retrain_model_simple():
    """Упрощенное дообучение без сложных сэмплеров"""
    print("🔄 Упрощенное дообучение модели...")

    # Пути к данным
    data_dir = "../data/raw"

    if not os.path.exists(data_dir):
        print(f"❌ Папка с данными не найдена: {data_dir}")
        return 0

    # Анализируем данные
    print("📊 Анализ распределения данных...")
    class_counts = {}
    for class_name in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            count = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            class_counts[class_name] = count
            print(f"   {class_name}: {count} изображений")

    # Упрощенные трансформации
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Загрузка данных
    try:
        full_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
        print(f"📁 Классы: {full_dataset.classes}")
        print(f"📊 Всего изображений: {len(full_dataset)}")

    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        return 0

    # Простое разделение на train/val
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )

    # Применяем валидационные трансформации
    val_dataset.dataset.transform = val_transform

    # Простые DataLoader без сэмплера
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # Загрузка модели
    model_path = "../experiments/models/bird_classifier.pth"

    if not os.path.exists(model_path):
        print(f"❌ Файл модели не найден: {model_path}")
        return 0

    checkpoint = torch.load(model_path, map_location='cpu')

    # Создаем модель с предобученными весами
    model = models.resnet18(pretrained=True)
    num_classes = len(full_dataset.classes)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    print(f"🎯 Архитектура: ResNet18 -> {num_classes} классов")

    # Пытаемся загрузить наши веса
    try:
        if 'model_state_dict' in checkpoint:
            pretrained_dict = checkpoint['model_state_dict']
        else:
            pretrained_dict = checkpoint

        model_dict = model.state_dict()

        # Загружаем только совместимые веса
        compatible_dict = {}
        for k, v in pretrained_dict.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                compatible_dict[k] = v

        if compatible_dict:
            model_dict.update(compatible_dict)
            model.load_state_dict(model_dict)
            print(f"✅ Загружено совместимых весов: {len(compatible_dict)}")
        else:
            print("ℹ️  Совместимые веса не найдены, используем предобученные")

    except Exception as e:
        print(f"⚠️  Ошибка загрузки весов: {e}")
        print("🎯 Используем предобученные веса ImageNet")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Устройство: {device}")
    model = model.to(device)

    # Взвешенная функция потерь для балансировки классов
    class_counts_tensor = torch.tensor([class_counts[cls] for cls in full_dataset.classes])
    class_weights = 1.0 / class_counts_tensor.float()
    class_weights = class_weights / class_weights.sum() * len(class_weights)
    class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print("\n🎯 Начинаем дообучение...")
    best_accuracy = 0
    training_losses = []
    val_accuracies = []

    for epoch in range(10):
        # Обучение
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # Точность на обучении
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        # Валидация
        model.eval()
        val_correct = 0
        val_total = 0
        class_correct = [0] * num_classes
        class_total = [0] * num_classes

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                # Точность по классам
                for i in range(labels.size(0)):
                    label = labels[i]
                    class_correct[label] += (predicted[i] == label).item()
                    class_total[label] += 1

        train_accuracy = 100 * train_correct / train_total
        val_accuracy = 100 * val_correct / val_total
        avg_loss = running_loss / len(train_loader)

        training_losses.append(avg_loss)
        val_accuracies.append(val_accuracy)

        print(f'Epoch [{epoch + 1}/10]')
        print(f'  Loss: {avg_loss:.4f}, Train Acc: {train_accuracy:.1f}%, Val Acc: {val_accuracy:.1f}%')

        print("  Точность по классам на валидации:")
        for i, class_name in enumerate(full_dataset.classes):
            if class_total[i] > 0:
                class_acc = 100 * class_correct[i] / class_total[i]
                print(f"    {class_name}: {class_acc:.1f}% ({class_correct[i]}/{class_total[i]})")

        # Сохраняем лучшую модель
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': full_dataset.classes,
                'class_to_idx': full_dataset.class_to_idx,
                'final_accuracy': val_accuracy,
                'training_losses': training_losses,
                'val_accuracies': val_accuracies,
                'total_images': len(full_dataset)
            }, "../experiments/models/improved_bird_classifier.pth")
            print(f"  💾 Сохранена улучшенная модель с точностью {val_accuracy:.1f}%")

        scheduler.step()
        print()

    print(f"✅ Дообучение завершено! Лучшая точность: {best_accuracy:.2f}%")

    # Анализ результатов
    if best_accuracy < 60:
        print("\n⚠️  Точность все еще низкая. Рекомендации:")
        print("   1. Добавьте больше данных в класс 'other_bird' (сейчас всего 34 изображения)")
        print("   2. Проверьте качество изображений и разметку")
        print("   3. Убедитесь, что в классе 'other_bird' разнообразные виды птиц")
    elif best_accuracy < 80:
        print("\n📈 Хороший результат! Можно улучшить:")
        print("   1. Добавьте больше аугментаций")
        print("   2. Попробуйте обучение с разными learning rate")
    else:
        print("\n🎉 Отличный результат! Модель готова к использованию!")

    return best_accuracy


if __name__ == "__main__":
    accuracy = retrain_model_simple()
    if accuracy > 0:
        print(f"\n🎯 Итоговая точность улучшенной модели: {accuracy:.2f}%")
        print("📁 Модель сохранена как: improved_bird_classifier.pth")

        # Тестируем улучшенную модель
        print("\n🧪 Тестируем улучшенную модель...")
        test_improved_model()
    else:
        print("❌ Дообучение не удалось")


def test_improved_model():
    """Быстрое тестирование улучшенной модели"""
    try:
        model_path = "../experiments/models/improved_bird_classifier.pth"
        if not os.path.exists(model_path):
            print("❌ Улучшенная модель не найдена")
            return

        checkpoint = torch.load(model_path, map_location='cpu')
        class_names = checkpoint.get('class_names', ['ostrich', 'other_bird', 'penguin', 'pigeon'])

        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, len(class_names))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        # Простой тест на случайных данных
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        print("📊 Быстрый тест улучшенной модели:")
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

        for i, prob in enumerate(probabilities):
            print(f"   {class_names[i]}: {prob.item() * 100:6.2f}%")

    except Exception as e:
        print(f"❌ Ошибка тестирования: {e}")