
import torch
from torchvision import transforms, models
import torch.nn as nn
from PIL import Image
import json
import os
import numpy as np
import matplotlib.pyplot as plt


def analyze_model_performance():
    """Анализирует производительность модели на реальных данных"""

    # Загружаем модель
    with open("models/model_info.json", 'r') as f:
        model_info = json.load(f)

    classes = model_info['classes']
    print(f"Классы модели: {classes}")
    print(f"Точность обучения: {model_info['final_accuracy']:.2f}%")

    # Проверяем распределение данных
    print("\n📊 Анализ данных:")
    for class_name in classes:
        class_dir = f"data/raw/{class_name}"
        if os.path.exists(class_dir):
            count = len([f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
            print(f"{class_name}: {count} изображений")

    # Проверяем несколько реальных изображений
    print("\n🔍 Тестирование на реальных изображениях:")

    # Загружаем модель
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load("models/bird_classifier.pth", map_location=device)['model_state_dict'])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Тестируем на реальных изображениях
    test_results = []
    for class_name in classes:
        class_dir = f"data/raw/{class_name}"
        if os.path.exists(class_dir):
            images = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
            for img_name in images[:2]:  # Тестируем по 2 изображения на класс
                img_path = os.path.join(class_dir, img_name)
                try:
                    image = Image.open(img_path).convert('RGB')
                    input_tensor = transform(image).unsqueeze(0).to(device)

                    with torch.no_grad():
                        output = model(input_tensor)
                        probabilities = torch.nn.functional.softmax(output[0], dim=0)
                        predicted_idx = torch.argmax(probabilities).item()
                        confidence = probabilities[predicted_idx].item()

                    predicted_class = classes[predicted_idx]
                    is_correct = predicted_class == class_name

                    test_results.append({
                        'image': img_name,
                        'actual': class_name,
                        'predicted': predicted_class,
                        'confidence': confidence,
                        'correct': is_correct
                    })

                    status = "✓" if is_correct else "✗"
                    print(f"{status} {class_name} -> {predicted_class} ({confidence:.2%})")

                except Exception as e:
                    print(f"❌ Ошибка с {img_name}: {e}")

    # Статистика
    correct = sum(1 for r in test_results if r['correct'])
    total = len(test_results)
    accuracy = correct / total if total > 0 else 0

    print(f"\n📈 Реальная точность: {accuracy:.2%} ({correct}/{total})")

    return accuracy


if __name__ == "__main__":
    analyze_model_performance()