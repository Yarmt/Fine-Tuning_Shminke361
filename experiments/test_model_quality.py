# test_model_quality.py в папке experiments
import torch
import torchvision.transforms as transforms
from PIL import Image
import onnxruntime as ort
import numpy as np
import os
import matplotlib.pyplot as plt


def test_model_on_samples():
    """Тестирование модели на известных классах"""
    # Загрузка модели
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_model_path = os.path.join(project_root, "onnx_model", "bird_classifier.onnx")

    if not os.path.exists(onnx_model_path):
        print(f"❌ Модель не найдена: {onnx_model_path}")
        return

    ort_session = ort.InferenceSession(onnx_model_path)
    class_names = ["ostrich", "pigeon", "penguin"]

    # Трансформы (такие же как в app.py)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    print("🧪 ТЕСТИРОВАНИЕ МОДЕЛИ НА ИЗВЕСТНЫХ КЛАССАХ")
    print("=" * 60)

    # Тестируем на test_samples
    test_cases = []

    for class_name in class_names:
        class_path = os.path.join(project_root, "test_samples", class_name)
        if os.path.exists(class_path):
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            for img_name in images:
                test_cases.append((os.path.join(class_path, img_name), class_name))
        else:
            print(f"⚠️ Папка не найдена: {class_path}")

    if not test_cases:
        print("❌ Нет тестовых изображений в папке test_samples/")
        print("📁 Создайте папки: test_samples/ostrich/, test_samples/pigeon/, test_samples/penguin/")
        return

    correct_predictions = 0
    total_predictions = 0
    results = []

    for img_path, expected_class in test_cases:
        if os.path.exists(img_path):
            try:
                image = Image.open(img_path).convert('RGB')
                input_tensor = preprocess(image)
                input_batch = input_tensor.unsqueeze(0)
                input_batch = input_batch.numpy().astype(np.float32)

                outputs = ort_session.run(['output'], {'input': input_batch})[0]
                probabilities = np.exp(outputs) / np.sum(np.exp(outputs), axis=1, keepdims=True)

                predicted_class_idx = np.argmax(probabilities[0])
                predicted_class = class_names[predicted_class_idx]
                confidence = probabilities[0][predicted_class_idx]

                is_correct = predicted_class == expected_class
                status = "✅" if is_correct else "❌"

                result = {
                    'file': os.path.basename(img_path),
                    'expected': expected_class,
                    'predicted': predicted_class,
                    'confidence': confidence,
                    'correct': is_correct,
                    'all_probabilities': probabilities[0]
                }
                results.append(result)

                print(f"{status} {os.path.basename(img_path)}")
                print(f"   Ожидалось: {expected_class}")
                print(f"   Предсказано: {predicted_class} ({confidence:.1%})")

                if is_correct:
                    correct_predictions += 1
                total_predictions += 1

                # Покажем топ-3 предсказания
                top_3_indices = np.argsort(probabilities[0])[-3:][::-1]
                print("   Топ-3:")
                for idx in top_3_indices:
                    print(f"     {class_names[idx]}: {probabilities[0][idx]:.1%}")
                print("-" * 40)

            except Exception as e:
                print(f"❌ Ошибка обработки {img_path}: {e}")
        else:
            print(f"⚠️ Файл не найден: {img_path}")

    # Статистика
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
    avg_confidence = np.mean([r['confidence'] for r in results]) if results else 0

    print("=" * 60)
    print(f"📊 ИТОГОВАЯ СТАТИСТИКА:")
    print(f"   Точность: {accuracy:.1%} ({correct_predictions}/{total_predictions})")
    print(f"   Средняя уверенность: {avg_confidence:.1%}")

    if accuracy < 0.7:
        print("⚠️  Точность низкая! Возможно нужно дообучить модель.")
    elif accuracy < 0.9:
        print("✅ Модель работает нормально, есть место для улучшений.")
    else:
        print("🎉 Модель работает отлично!")

    return results


def test_unknown_birds():
    """Тест на неизвестных птицах и объектах"""
    print("\n🦜 ТЕСТИРОВАНИЕ НА НЕИЗВЕСТНЫХ ПТИЦАХ")
    print("=" * 60)

    # Загрузка модели
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_model_path = os.path.join(project_root, "onnx_model", "bird_classifier.onnx")

    if not os.path.exists(onnx_model_path):
        print(f"❌ Модель не найдена: {onnx_model_path}")
        return

    ort_session = ort.InferenceSession(onnx_model_path)
    class_names = ["ostrich", "pigeon", "penguin"]

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Тестируем других птиц
    unknown_birds_path = os.path.join(project_root, "test_samples", "other_birds")
    unknown_cases = []

    if os.path.exists(unknown_birds_path):
        for img_name in os.listdir(unknown_birds_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                bird_name = os.path.splitext(img_name)[0]  # убираем расширение
                img_path = os.path.join(unknown_birds_path, img_name)
                unknown_cases.append((img_path, bird_name))

    if not unknown_cases:
        print("⚠️ Нет изображений других птиц в test_samples/other_birds/")
        print("📁 Добавьте фото синиц, воробьев, орлов и т.д.")
        return

    high_confidence_unknown = 0
    total_unknown = 0

    for img_path, bird_name in unknown_cases:
        if os.path.exists(img_path):
            try:
                image = Image.open(img_path).convert('RGB')
                input_tensor = preprocess(image)
                input_batch = input_tensor.unsqueeze(0)
                input_batch = input_batch.numpy().astype(np.float32)

                outputs = ort_session.run(['output'], {'input': input_batch})[0]
                probabilities = np.exp(outputs) / np.sum(np.exp(outputs), axis=1, keepdims=True)

                max_confidence = np.max(probabilities[0])
                predicted_class = class_names[np.argmax(probabilities[0])]

                total_unknown += 1
                if max_confidence > 0.7:
                    high_confidence_unknown += 1
                    print(f"❌ {bird_name} → {predicted_class} ({max_confidence:.1%}) - СЛИШКОМ УВЕРЕНА!")
                else:
                    print(f"✅ {bird_name} → {predicted_class} ({max_confidence:.1%}) - адекватная уверенность")

                # Покажем распределение вероятностей
                print("   Распределение:")
                for i, class_name in enumerate(class_names):
                    print(f"     {class_name}: {probabilities[0][i]:.1%}")
                print("-" * 40)

            except Exception as e:
                print(f"❌ Ошибка обработки {img_path}: {e}")

    if total_unknown > 0:
        problematic_rate = high_confidence_unknown / total_unknown
        print(f"📊 На {problematic_rate:.1%} неизвестных птиц модель слишком уверена")

        if problematic_rate > 0.5:
            print("⚠️  Модель часто ошибочно уверена в неизвестных птицах!")
        else:
            print("✅ Модель адекватно реагирует на неизвестных птиц")


def test_confidence_distribution():
    """Анализ распределения уверенности модели"""
    print("\n📈 АНАЛИЗ РАСПРЕДЕЛЕНИЯ УВЕРЕННОСТИ")
    print("=" * 60)

    # Загрузка модели
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_model_path = os.path.join(project_root, "onnx_model", "bird_classifier.onnx")

    if not os.path.exists(onnx_model_path):
        return

    ort_session = ort.InferenceSession(onnx_model_path)
    class_names = ["ostrich", "pigeon", "penguin"]
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Соберем все изображения для анализа
    all_images = []
    for class_name in class_names:
        class_path = os.path.join(project_root, "test_samples", class_name)
        if os.path.exists(class_path):
            images = [os.path.join(class_path, f) for f in os.listdir(class_path)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            all_images.extend(images)

    if not all_images:
        return

    confidences = []

    for img_path in all_images:
        try:
            image = Image.open(img_path).convert('RGB')
            input_tensor = preprocess(image)
            input_batch = input_tensor.unsqueeze(0)
            input_batch = input_batch.numpy().astype(np.float32)

            outputs = ort_session.run(['output'], {'input': input_batch})[0]
            probabilities = np.exp(outputs) / np.sum(np.exp(outputs), axis=1, keepdims=True)

            max_confidence = np.max(probabilities[0])
            confidences.append(max_confidence)

        except Exception as e:
            continue

    if confidences:
        avg_conf = np.mean(confidences)
        max_conf = np.max(confidences)
        min_conf = np.min(confidences)
        hundred_percent = sum(1 for c in confidences if c > 0.99) / len(confidences)

        print(f"   Средняя уверенность: {avg_conf:.1%}")
        print(f"   Максимальная уверенность: {max_conf:.1%}")
        print(f"   Минимальная уверенность: {min_conf:.1%}")
        print(f"   Предсказаний с 100% уверенностью: {hundred_percent:.1%}")

        if hundred_percent > 0.3:
            print("⚠️  Слишком много 100% предсказаний - возможное переобучение!")
        elif avg_conf > 0.95:
            print("⚠️  Средняя уверенность слишком высокая!")
        else:
            print("✅ Распределение уверенности выглядит нормально")


def main():
    """Основная функция тестирования"""
    print("🚀 ЗАПУСК ТЕСТИРОВАНИЯ МОДЕЛИ КЛАССИФИКАЦИИ ПТИЦ")
    print("=" * 60)

    # Тест 1: Известные классы
    results = test_model_on_samples()

    # Тест 2: Неизвестные птицы
    test_unknown_birds()

    # Тест 3: Анализ уверенности
    test_confidence_distribution()

    print("\n" + "=" * 60)
    print("🎯 РЕКОМЕНДАЦИИ:")

    if results:
        accuracy = sum(1 for r in results if r['correct']) / len(results)

        if accuracy < 0.7:
            print("1. 🎓 Дообучить модель с большим количеством данных")
            print("2. 🔧 Увеличить аугментации и регуляризацию")
            print("3. 📊 Проверить качество размеченных данных")
        else:
            print("1. ✅ Модель готова к использованию")
            print("2. 🛡️ Добавьте проверку на неизвестные классы в app.py")
            print("3. 📈 Мониторьте качество на новых данных")

    print("=" * 60)


if __name__ == "__main__":
    main()