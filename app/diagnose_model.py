import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import matplotlib.pyplot as plt
import numpy as np
from torchvision import models
import torch.nn as nn


def analyze_model_performance():
    """Анализ производительности модели"""
    print("🔍 Диагностика модели...")

    # Загружаем модель
    model_path = "../experiments/models/bird_classifier.pth"
    checkpoint = torch.load(model_path, map_location='cpu')
    class_names = checkpoint.get('class_names', ['ostrich', 'other_bird', 'penguin', 'pigeon'])

    # Создаем модель
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    # Проверяем веса
    print("📊 Анализ весов модели:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Всего параметров: {total_params:,}")
    print(f"   Обучаемых параметров: {trainable_params:,}")

    # Проверяем последний слой
    print(f"   Последний слой: {model.fc}")

    return model, class_names


def test_on_samples(model, class_names, num_samples=20):
    """Тестирование на выборке изображений"""
    print(f"\n🧪 Тестирование на {num_samples} изображениях...")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Собираем тестовые изображения
    test_data = []
    data_folders = [
        ("../data/raw/ostrich", "ostrich"),
        ("../data/raw/penguin", "penguin"),
        ("../data/raw/pigeon", "pigeon"),
        ("../data/raw/other_bird", "other_bird")
    ]

    for folder, true_class in data_folders:
        if os.path.exists(folder):
            images = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            for img_file in images[:num_samples // 4]:  # По равному количеству из каждого класса
                test_data.append((os.path.join(folder, img_file), true_class))

    correct = 0
    total = 0
    confusion = {cls: {pred: 0 for pred in class_names} for cls in class_names}

    for img_path, true_class in test_data:
        try:
            image = Image.open(img_path).convert('RGB')
            input_tensor = transform(image).unsqueeze(0)

            with torch.no_grad():
                output = model(input_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                predicted_idx = torch.argmax(probabilities).item()
                predicted_class = class_names[predicted_idx]

            confusion[true_class][predicted_class] += 1

            if predicted_class == true_class:
                correct += 1
            total += 1

        except Exception as e:
            print(f"❌ Ошибка обработки {img_path}: {e}")

    accuracy = (correct / total) * 100 if total > 0 else 0
    print(f"📊 Точность на тесте: {accuracy:.1f}% ({correct}/{total})")

    # Матрица ошибок
    print("\n📈 Матрица ошибок:")
    print("True \\ Pred", *class_names, sep="\t")
    for true_cls in class_names:
        row = [true_cls]
        for pred_cls in class_names:
            row.append(str(confusion[true_cls][pred_cls]))
        print("\t".join(row))

    return accuracy


if __name__ == "__main__":
    model, class_names = analyze_model_performance()
    accuracy = test_on_samples(model, class_names)

    if accuracy < 70:
        print(f"\n⚠️  Низкая точность ({accuracy:.1f}%)! Рекомендуется дообучение.")
    else:
        print(f"\n✅ Хорошая точность ({accuracy:.1f}%)!")