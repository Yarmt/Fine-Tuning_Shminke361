
import os
from PIL import Image
import matplotlib.pyplot as plt


def analyze_dataset():
    data_path = "../data/raw"

    print("📊 Анализ датасета:")
    print("=" * 50)

    for class_name in ["ostrich", "pigeon", "penguin"]:
        class_path = os.path.join(data_path, class_name)

        if not os.path.exists(class_path):
            # Попробуем найти с опечаткой
            if class_name == "penguin":
                class_path = os.path.join(data_path, "penguin")

        if os.path.exists(class_path):
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f"📁 {class_name}: {len(images)} изображений")

            if images:
                # Покажем размеры первых 3 изображений
                for i, img_name in enumerate(images[:3]):
                    img_path = os.path.join(class_path, img_name)
                    try:
                        with Image.open(img_path) as img:
                            print(f"   {img_name}: {img.size} | {img.mode}")
                    except Exception as e:
                        print(f"   {img_name}: ошибка загрузки - {e}")
        else:
            print(f"❌ Папка {class_name} не найдена!")

    print("=" * 50)


if __name__ == "__main__":
    analyze_dataset()