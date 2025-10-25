# diagnose_data.py в папке experiments
import os
from pathlib import Path


def diagnose_data_structure():
    """Диагностирует структуру данных"""
    data_dir = "../data/raw"

    print("🔍 Диагностика структуры данных...")
    print(f"📁 Путь к данным: {os.path.abspath(data_dir)}")
    print(f"📁 Директория существует: {os.path.exists(data_dir)}")

    if not os.path.exists(data_dir):
        print("❌ Папка data/raw не существует!")
        return

    print("\n📊 Содержимое data/raw:")
    items = os.listdir(data_dir)
    print(f"   Всего элементов: {len(items)}")

    for item in items:
        item_path = os.path.join(data_dir, item)
        if os.path.isdir(item_path):
            print(f"   📁 Папка: {item}")
            # Смотрим что внутри папки
            sub_items = os.listdir(item_path)
            print(f"      Файлов в папке: {len(sub_items)}")

            # Анализируем типы файлов
            file_types = {}
            for sub_item in sub_items[:10]:  # Покажем первые 10 файлов
                if os.path.isfile(os.path.join(item_path, sub_item)):
                    ext = Path(sub_item).suffix.lower()
                    file_types[ext] = file_types.get(ext, 0) + 1

            print(f"      Типы файлов: {file_types}")

            # Покажем примеры файлов
            if sub_items:
                print(f"      Примеры файлов: {sub_items[:5]}")
        else:
            print(f"   📄 Файл: {item}")

    # Проверим конкретно папки с классами
    expected_classes = ["ostrich", "pigeon", "penguin", "other_bird"]
    print(f"\n🎯 Проверка ожидаемых классов: {expected_classes}")

    for class_name in expected_classes:
        class_path = os.path.join(data_dir, class_name)
        if os.path.exists(class_path):
            files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
            image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
            print(f"   ✅ {class_name}: {len(image_files)} изображений")

            if image_files:
                print(f"      Примеры: {image_files[:3]}")
        else:
            print(f"   ❌ {class_name}: папка не существует!")


if __name__ == "__main__":
    diagnose_data_structure()