# check_model.py - ФИНАЛЬНАЯ ВЕРСИЯ
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import json


def check_model_status():
    """Проверка статуса модели"""
    print("🐦 Bird Classifier Status Check")
    print("=" * 50)

    # Проверяем файлы моделей
    model_files = {
        "Основная модель": "./models/bird_classifier.pth",
        "EfficientNet": "./outputs/best_efficientnet_b0.pth",
        "Информация о модели": "./models/model_info.json"
    }

    for name, path in model_files.items():
        if os.path.exists(path):
            size = os.path.getsize(path) / 1024 / 1024
            print(f"✅ {name}: {path} ({size:.1f} MB)")
        else:
            print(f"❌ {name}: не найден")

    print("\n📊 Информация о модели:")
    info_path = "./models/model_info.json"
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            info = json.load(f)
        print(f"   🎯 Точность: {info.get('final_accuracy', 'N/A')}%")
        print(f"   📁 Изображений: {info.get('total_images', 'N/A')}")
        print(f"   📈 Эпох: {len(info.get('training_losses', []))}")
        print(f"   🏷️ Классы: {info.get('classes', ['ostrich', 'other_bird', 'penguin', 'pigeon'])}")


def test_model_quick():
    """Быстрый тест модели"""
    print("\n🧪 Быстрый тест модели...")

    try:
        # Загружаем модель
        model_path = "./models/bird_classifier.pth"
        checkpoint = torch.load(model_path, map_location='cpu')
        class_names = checkpoint.get('class_names', ['ostrich', 'other_bird', 'penguin', 'pigeon'])

        # Создаем модель
        model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.eval()

        # Тест на случайном тензоре
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

        print("📊 Тест на случайных данных:")
        for i, prob in enumerate(probabilities):
            print(f"   {class_names[i]}: {prob.item() * 100:6.2f}%")

        predicted = class_names[torch.argmax(probabilities).item()]
        print(f"🎯 Предсказание: {predicted}")

        return True

    except Exception as e:
        print(f"❌ Ошибка теста: {e}")
        return False


def count_test_images():
    """Подсчет тестовых изображений"""
    print("\n📁 Доступные тестовые данные:")

    folders = [
        "../data/raw/ostrich", "../data/raw/other_bird", "../data/raw/penguin", "../data/raw/pigeon",
        "../data/augmented/ostrich", "../data/augmented/other_bird", "../data/augmented/penguin",
        "../data/augmented/pigeon"
    ]

    total = 0
    for folder in folders:
        if os.path.exists(folder):
            count = len([f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"   {os.path.basename(folder):12}: {count:4} изображений")
            total += count

    print(f"   {'Всего':12}: {total:4} изображений")
    return total


def main():
    """Основная функция проверки"""
    print("🔍 Проверка системы классификации птиц\n")

    # 1. Проверка файлов
    check_model_status()

    # 2. Подсчет данных
    total_images = count_test_images()

    # 3. Тест модели
    model_ok = test_model_quick()

    print("\n" + "=" * 50)
    print("📋 ИТОГОВЫЙ СТАТУС:")

    if model_ok and total_images > 0:
        print("🎉 СИСТЕМА ГОТОВА К РАБОТЕ!")
        print("💡 Для использования запустите: python test_classifier.py")
    else:
        print("⚠️ Требуется настройка:")
        if not model_ok:
            print("   - Проверьте файлы модели")
        if total_images == 0:
            print("   - Добавьте тестовые изображения")

    print(f"\n🏷️ Классы: ostrich, other_bird, penguin, pigeon")
    print("🎯 Назначение: классификация изображений птиц")


if __name__ == "__main__":
    main()