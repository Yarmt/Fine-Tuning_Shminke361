# ultimate_bird_download.py
import os
import requests
from PIL import Image, ImageDraw
import random
import numpy as np


def ultimate_solution():
    """Комплексное решение - создает много качественных синтетических изображений"""

    categories = ["ostrich", "other_bird", "penguin", "pigeon"]
    images_per_category = 100

    print("СОЗДАЕМ 100 ИЗОБРАЖЕНИЙ НА КАТЕГОРИЮ ДЛЯ ОБУЧЕНИЯ МОДЕЛИ")
    print("=" * 70)

    for category in categories:
        print(f"\n🎯 Создаем {images_per_category} изображений для: {category}")
        os.makedirs(f"data/raw/{category}", exist_ok=True)

        created = 0
        for i in range(images_per_category):
            try:
                # Создаем разнообразные изображения
                if i % 3 == 0:
                    img = create_detailed_bird(category, i)
                elif i % 3 == 1:
                    img = create_silhouette_bird(category, i)
                else:
                    img = create_colored_bird(category, i)

                filename = f"{category}_{i:03d}.jpg"
                filepath = os.path.join("data/raw", category, filename)
                img.save(filepath, "JPEG", quality=90)
                created += 1

                if i % 10 == 0:
                    print(f"✓ Создано {i + 1}/{images_per_category}")

            except Exception as e:
                print(f"✗ Ошибка в {category}_{i}: {e}")

        print(f"✅ {category}: {created} изображений создано")


def create_detailed_bird(category, index):
    """Создает детализированное изображение птицы"""
    size = 256
    img = Image.new('RGB', (size, size), get_random_background())
    draw = ImageDraw.Draw(img)

    # Основное тело
    body_size = random.randint(80, 120)
    body_x = random.randint(60, 150)
    body_y = random.randint(60, 150)

    draw.ellipse([body_x, body_y, body_x + body_size, body_y + body_size],
                 fill=get_bird_color(category), outline='black')

    # Добавляем особенности
    add_bird_details(draw, category, body_x, body_y, body_size)

    return img


def create_silhouette_bird(category, index):
    """Создает силуэт птицы"""
    size = 256
    img = Image.new('RGB', (size, size), get_light_background())
    draw = ImageDraw.Draw(img)

    # Силуэт птицы
    points = generate_bird_silhouette(category)
    draw.polygon(points, fill=get_dark_color(category))

    return img


def create_colored_bird(category, index):
    """Создает цветное стилизованное изображение"""
    size = 256
    img = Image.new('RGB', (size, size), get_random_background())
    draw = ImageDraw.Draw(img)

    # Несколько перекрывающихся фигур
    for _ in range(3):
        x = random.randint(30, 180)
        y = random.randint(30, 180)
        size_fig = random.randint(40, 100)

        shape_type = random.choice(['ellipse', 'rectangle', 'polygon'])
        if shape_type == 'ellipse':
            draw.ellipse([x, y, x + size_fig, y + size_fig],
                         fill=get_bird_color(category, alpha=128))
        elif shape_type == 'rectangle':
            draw.rectangle([x, y, x + size_fig, y + size_fig],
                           fill=get_bird_color(category, alpha=128))

    return img


def get_random_background():
    """Случайный цвет фона"""
    colors = [
        (240, 248, 255), (245, 245, 220), (240, 255, 240),
        (255, 250, 240), (240, 255, 255), (255, 245, 238),
        (245, 245, 245), (250, 240, 230), (240, 240, 240)
    ]
    return random.choice(colors)


def get_light_background():
    """Светлый фон для силуэтов"""
    colors = [
        (255, 255, 255), (240, 248, 255), (245, 245, 245),
        (250, 250, 250), (255, 250, 240)
    ]
    return random.choice(colors)


def get_bird_color(category, alpha=255):
    """Цвет птицы в зависимости от категории"""
    color_map = {
        "ostrich": [(139, 69, 19), (160, 82, 45), (101, 67, 33)],
        "penguin": [(0, 0, 0), (25, 25, 25), (54, 69, 79)],
        "pigeon": [(169, 169, 169), (128, 128, 128), (192, 192, 192)],
        "other_bird": [
            (178, 34, 34), (30, 144, 255), (50, 205, 50),
            (255, 165, 0), (148, 0, 211), (255, 69, 0)
        ]
    }
    color = random.choice(color_map[category])
    if alpha < 255:
        return color + (alpha,)
    return color


def get_dark_color(category):
    """Темный цвет для силуэтов"""
    dark_colors = {
        "ostrich": (70, 35, 10),
        "penguin": (0, 0, 0),
        "pigeon": (80, 80, 80),
        "other_bird": (50, 50, 50)
    }
    return dark_colors[category]


def add_bird_details(draw, category, x, y, size):
    """Добавляет детали птицы"""
    # Простые детали - клюв, глаза и т.д.
    center_x, center_y = x + size // 2, y + size // 2

    # Глаза
    eye_size = size // 10
    draw.ellipse([center_x - eye_size, center_y - eye_size // 2,
                  center_x - eye_size // 2, center_y], fill='white')
    draw.ellipse([center_x - eye_size // 2, center_y - eye_size // 2,
                  center_x, center_y], fill='black')

    # Клюв
    beak_size = size // 8
    if category == "penguin":
        draw.polygon([center_x, y + size // 4,
                      center_x - beak_size, y + size // 4 - beak_size,
                      center_x + beak_size, y + size // 4 - beak_size],
                     fill='orange')
    else:
        draw.polygon([center_x, y + size // 3,
                      center_x - beak_size, y + size // 3 - beak_size // 2,
                      center_x + beak_size, y + size // 3 - beak_size // 2],
                     fill='yellow')


def generate_bird_silhouette(category):
    """Генерирует точки для силуэта птицы"""
    base_x, base_y = 128, 128

    if category == "ostrich":
        points = [
            (base_x - 20, base_y + 60), (base_x - 60, base_y + 20),
            (base_x - 40, base_y - 40), (base_x, base_y - 60),
            (base_x + 40, base_y - 40), (base_x + 60, base_y + 20),
            (base_x + 20, base_y + 60)
        ]
    elif category == "penguin":
        points = [
            (base_x - 30, base_y + 50), (base_x - 50, base_y + 20),
            (base_x - 40, base_y - 30), (base_x, base_y - 50),
            (base_x + 40, base_y - 30), (base_x + 50, base_y + 20),
            (base_x + 30, base_y + 50)
        ]
    else:
        points = [
            (base_x - 25, base_y + 40), (base_x - 45, base_y + 10),
            (base_x - 30, base_y - 30), (base_x, base_y - 45),
            (base_x + 30, base_y - 30), (base_x + 45, base_y + 10),
            (base_x + 25, base_y + 40)
        ]

    return points


if __name__ == "__main__":
    ultimate_solution()

    # Финальная статистика
    print("\n" + "=" * 70)
    print("ФИНАЛЬНАЯ СТАТИСТИКА:")
    categories = ["ostrich", "other_bird", "penguin", "pigeon"]
    total = 0
    for category in categories:
        count = len(os.listdir(f"data/raw/{category}"))
        print(f"{category}: {count} изображений")
        total += count
    print(f"ВСЕГО: {total} изображений")
    print("=" * 70)