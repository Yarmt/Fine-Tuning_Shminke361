# debug_model.py
import onnxruntime as ort
import numpy as np
import os


def test_model_loading():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_model_path = os.path.join(project_root, "onnx_model", "bird_classifier.onnx")

    print(f"🔍 Проверяем модель: {onnx_model_path}")
    print(f"📁 Файл существует: {os.path.exists(onnx_model_path)}")

    if not os.path.exists(onnx_model_path):
        print("❌ Модель не найдена!")
        return

    try:
        ort_session = ort.InferenceSession(onnx_model_path)
        print("✅ Модель загружена успешно!")

        # Проверим входы и выходы
        inputs = ort_session.get_inputs()
        outputs = ort_session.get_outputs()

        print("📊 Информация о модели:")
        print(f"   Входы: {[input.name for input in inputs]}")
        for input in inputs:
            print(f"     {input.name}: {input.shape}")

        print(f"   Выходы: {[output.name for output in outputs]}")
        for output in outputs:
            print(f"     {output.name}: {output.shape}")

        # Тестовый инференс
        dummy_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
        result = ort_session.run(['output'], {'input': dummy_input})

        print(f"✅ Инференс работает! Размер выхода: {result[0].shape}")
        print(f"   Пример вывода: {result[0][0]}")

        # Проверим количество классов
        num_classes = result[0].shape[1]
        print(f"🎯 Количество классов в модели: {num_classes}")

        return num_classes

    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return None


if __name__ == "__main__":
    num_classes = test_model_loading()
    if num_classes == 3:
        print("\n⚠️  ВНИМАНИЕ: Модель имеет 3 класса, но в app.py ожидается 4 класса!")
        print("🔧 Нужно переэкспортировать модель с 4 классами")
    elif num_classes == 4:
        print("\n✅ Модель имеет 4 класса - все правильно!")