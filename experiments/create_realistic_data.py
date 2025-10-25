# create_realistic_data.py в папке experiments
import os
import numpy as np
from PIL import Image, ImageDraw
import random


def create_realistic_bird_images():
    """Создает реалистичные синтетические изображения птиц"""
    data_path = "../data/raw"

    # Параметры для каждого класса птиц
    bird_profiles = {
        "ostrich": {
            "body_color": (160, 120, 80),  # Коричневый
            "neck_color": (200, 180, 140),  # Светлый шея
            "legs_color": (120, 100, 60),  # Темные ноги
            "size": (180, 120),  # Большой размер
            "neck_length": 80  # Длинная шея
        },
        "pigeon": {
            "body_color": (180, 180, 200),  # Серо-голубой
            "neck_color": (220, 220, 240),  # Светлая шея
            "legs_color": (100, 100, 100),  # Серые ноги
            "size": (100, 80),  # Средний размер
            "neck_length": 30  # Короткая шея
        },
        "penguin": {
            "body_color": (30, 30, 40),  # Темно-синий
            "neck_color": (250, 250, 250),  # Белая грудь
            "legs_color": (255, 200, 100),  # Оранжевые ноги
            "size": (120, 100),  # Компактный
            "neck_length": 20  # Короткая шея
        },
        "other_bird": {
            "body_color": (200, 150, 50),  # Разные цвета
            "neck_color": (180, 130, 30),
            "legs_color": (120, 80, 40),
            "size": (110, 90),
            "neck_length": 40
        }
    }

    images_per_class = 40  # Увеличим количество

    print("🎨 Создаем реалистичные синтетические изображения птиц...")

    for class_name, profile in bird_profiles.items():
        class_path = os.path.join(data_path, class_name)
        os.makedirs(class_path, exist_ok=True)

        print(f"🖼️ Создаем {class_name}...")

        for img_num in range(images_per_class):
            # Создаем фон (разные сценарии)
            bg_type = random.choice(['sky', 'grass', 'neutral'])
            if bg_type == 'sky':
                bg_color = (135, 206, 235)  # Голубое небо
            elif bg_type == 'grass':
                bg_color = (34, 139, 34)  # Зеленая трава
            else:
                bg_color = (200, 200, 200)  # Нейтральный серый

            # Создаем изображение
            img = Image.new('RGB', (224, 224), color=bg_color)
            draw = ImageDraw.Draw(img)

            # Добавляем вариативность цветам
            body_color = tuple(np.clip(np.array(profile["body_color"]) +
                                       np.random.randint(-15, 15, 3), 0, 255))
            neck_color = tuple(np.clip(np.array(profile["neck_color"]) +
                                       np.random.randint(-10, 10, 3), 0, 255))

            # Позиция птицы
            bird_x = random.randint(80, 144)
            bird_y = random.randint(80, 144)
            size_var = random.uniform(0.8, 1.2)
            bird_width = int(profile["size"][0] * size_var)
            bird_height = int(profile["size"][1] * size_var)
            neck_length = int(profile["neck_length"] * size_var)

            # Рисуем тело птицы (овал)
            body_bbox = [
                bird_x - bird_width // 2,
                bird_y - bird_height // 2,
                bird_x + bird_width // 2,
                bird_y + bird_height // 2
            ]
            draw.ellipse(body_bbox, fill=body_color, outline=(0, 0, 0))

            # Рисуем шею и голову
            head_x = bird_x
            head_y = bird_y - bird_height // 2 - neck_length

            # Шея
            if class_name == "ostrich":
                # Длинная изогнутая шея для страуса
                neck_points = [
                    (bird_x, bird_y - bird_height // 2),
                    (bird_x - 10, bird_y - bird_height // 2 - neck_length // 2),
                    (head_x, head_y)
                ]
                draw.line(neck_points, fill=neck_color, width=8)
            else:
                # Прямая шея для других птиц
                draw.line([
                    (bird_x, bird_y - bird_height // 2),
                    (head_x, head_y)
                ], fill=neck_color, width=6)

            # Голова
            head_size = max(15, int(bird_width * 0.2))
            head_bbox = [
                head_x - head_size // 2,
                head_y - head_size // 2,
                head_x + head_size // 2,
                head_y + head_size // 2
            ]
            draw.ellipse(head_bbox, fill=body_color)

            # Клюв
            beak_length = random.randint(5, 15)
            beak_color = (255, 200, 100)  # Оранжевый клюв
            draw.polygon([
                (head_x, head_y),
                (head_x + beak_length, head_y - beak_length // 2),
                (head_x + beak_length, head_y + beak_length // 2)
            ], fill=beak_color)

            # Ноги
            if class_name == "ostrich":
                # Длинные ноги страуса
                leg_height = random.randint(40, 60)
                leg_width = 4
                draw.rectangle([
                    bird_x - leg_width - 10, bird_y + bird_height // 2,
                    bird_x - leg_width - 8, bird_y + bird_height // 2 + leg_height
                ], fill=profile["legs_color"])
                draw.rectangle([
                    bird_x + leg_width + 8, bird_y + bird_height // 2,
                    bird_x + leg_width + 10, bird_y + bird_height // 2 + leg_height
                ], fill=profile["legs_color"])
            else:
                # Короткие ноги других птиц
                leg_height = random.randint(15, 25)
                leg_width = 3
                draw.rectangle([
                    bird_x - leg_width - 5, bird_y + bird_height // 2,
                    bird_x - leg_width - 2, bird_y + bird_height // 2 + leg_height
                ], fill=profile["legs_color"])
                draw.rectangle([
                    bird_x + leg_width + 2, bird_y + bird_height // 2,
                    bird_x + leg_width + 5, bird_y + bird_height // 2 + leg_height
                ], fill=profile["legs_color"])

            # Добавляем текстуру/шум для реалистичности
            img_array = np.array(img)
            noise = np.random.randint(-10, 10, img_array.shape, dtype=np.int16)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(img_array)

            # Сохраняем
            img_path = os.path.join(class_path, f"{class_name}_{img_num + 1:02d}.jpg")
            img.save(img_path, 'JPEG', quality=95)

            if (img_num + 1) % 10 == 0:
                print(f"   ✅ Создано {img_num + 1}/{images_per_class}")

        print(f"   🎉 Готово: {images_per_class} изображений {class_name}")

    print(f"\n📊 Итог:")
    print(f"   📁 Всего создано: {images_per_class * 4} изображений")
    print(f"   📂 Расположение: {data_path}")


if __name__ == "__main__":
    create_realistic_bird_images()