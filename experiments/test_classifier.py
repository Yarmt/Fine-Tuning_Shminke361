# test_classifier.py
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import random
import json


def load_classifier():
    """Загрузка классификатора"""
    print("🔄 Загрузка модели...")

    model_path = "./models/bird_classifier.pth"
    checkpoint = torch.load(model_path, map_location='cpu')

    # Получаем информацию о классах
    class_names = checkpoint.get('class_names', ['ostrich', 'other_bird', 'penguin', 'pigeon'])

    # Создаем модель ResNet18
    model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))

    # Загружаем веса
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print("✅ Модель загружена!")
    return model, class_names


def find_test_images():
    """Найти тестовые изображения"""
    possible_paths = [
        "../data/raw/ostrich",
        "../data/raw/other_bird",
        "../data/raw/penguin",
        "../data/raw/pigeon",
        "../data/augmented/ostrich",
        "../data/augmented/other_bird",
        "../data/augmented/penguin",
        "../data/augmented/pigeon",
        "../data/backup_original/ostrich",
        "../data/backup_original/other_bird",
        "../data/backup_original/penguin",
        "../data/backup_original/pigeon"
    ]

    test_images = []

    for folder in possible_paths:
        if os.path.exists(folder):
            for file in os.listdir(folder):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    full_path = os.path.join(folder, file)
                    true_class = os.path.basename(folder)
                    test_images.append((full_path, true_class))

    return test_images


def classify_image(image_path, model, class_names):
    """Классифицировать одно изображение"""
    # Трансформации как при обучении
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        # Загружаем и преобразуем изображение
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0)

        # Предсказание
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)

        # Результаты
        results = []
        for i, prob in enumerate(probabilities):
            results.append({
                'class': class_names[i],
                'probability': prob.item(),
                'percentage': prob.item() * 100
            })

        # Сортируем по вероятности
        results.sort(key=lambda x: x['probability'], reverse=True)
        return results, True

    except Exception as e:
        print(f"❌ Ошибка обработки изображения {image_path}: {e}")
        return None, False


def test_with_random_images(model, class_names, num_tests=5):
    """Протестировать на случайных изображениях"""
    print(f"\n🧪 Тестирование на {num_tests} случайных изображениях...")

    test_images = find_test_images()

    if not test_images:
        print("❌ Тестовые изображения не найдены!")
        return

    # Выбираем случайные изображения
    selected_images = random.sample(test_images, min(num_tests, len(test_images)))

    correct_predictions = 0
    total_predictions = 0

    for img_path, true_class in selected_images:
        print(f"\n🔍 Анализ: {os.path.basename(img_path)}")
        print(f"   Истинный класс: {true_class}")

        results, success = classify_image(img_path, model, class_names)

        if success:
            # Показываем топ-3 предсказания
            for i, result in enumerate(results[:3]):
                marker = "🎯" if i == 0 else "  "
                print(f"   {marker} {result['class']}: {result['percentage']:.2f}%")

            # Проверяем правильность предсказания
            predicted_class = results[0]['class']
            if predicted_class == true_class:
                correct_predictions += 1
                print("   ✅ Правильно!")
            else:
                print(f"   ❌ Ошибка! Предсказано: {predicted_class}")

            total_predictions += 1

    if total_predictions > 0:
        accuracy = (correct_predictions / total_predictions) * 100
        print(f"\n📊 Итоговая точность на тесте: {accuracy:.1f}% ({correct_predictions}/{total_predictions})")


def create_demo_test():
    """Создать демо-тест если нет реальных изображений"""
    print("\n🎨 Создание демо-теста...")

    # Создаем случайные предсказания для демонстрации
    class_names = ['ostrich', 'other_bird', 'penguin', 'pigeon']

    print("Демо-результаты классификации:")
    for i in range(3):
        print(f"\n📸 Тестовое изображение {i + 1}:")
        # Имитируем вероятности
        probs = torch.softmax(torch.randn(4), dim=0)
        for j, prob in enumerate(probs):
            marker = "🎯" if prob == max(probs) else "  "
            print(f"   {marker} {class_names[j]}: {prob.item() * 100:.2f}%")


if __name__ == "__main__":
    # Загружаем модель
    model, class_names = load_classifier()
    print(f"🎯 Классы модели: {class_names}")

    # Показываем информацию о модели
    info_path = "./models/model_info.json"
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            model_info = json.load(f)
        print(f"📊 Точность при обучении: {model_info.get('final_accuracy', 'N/A')}%")

    # Тестируем на реальных изображениях
    test_with_random_images(model, class_names, num_tests=3)

    # Если изображений нет, показываем демо
    test_images = find_test_images()
    if not test_images:
        print("\n⚠️ Реальные изображения не найдены, показываю демо...")
        create_demo_test()

    print(f"\n🎉 Классификатор готов к работе!")
    print("💡 Использование:")
    print("   from test_classifier import load_classifier, classify_image")
    print("   model, classes = load_classifier()")
    print("   results = classify_image('path/to/image.jpg', model, classes)")