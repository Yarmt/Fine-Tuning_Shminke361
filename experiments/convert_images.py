import os
from PIL import Image
import shutil


def convert_and_clean_images():
    """Конвертирует все изображения в JPEG и очищает данные"""
    data_path = "../data/raw"
    backup_path = "../data/backup_original"

    # Создаем backup
    if os.path.exists(data_path):
        shutil.copytree(data_path, backup_path, dirs_exist_ok=True)
        print(f"📦 Создан backup: {backup_path}")

    supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp', '.avif')
    converted_count = 0
    deleted_count = 0

    for class_name in ["ostrich", "pigeon", "penguin", "other_bird"]:
        class_path = os.path.join(data_path, class_name)

        if not os.path.exists(class_path):
            print(f"⚠️ Папка не найдена: {class_path}")
            continue

        images = [f for f in os.listdir(class_path) if any(f.lower().endswith(fmt) for fmt in supported_formats)]

        print(f"🔧 Обрабатываем {class_name}...")

        for img_name in images:
            img_path = os.path.join(class_path, img_name)

            try:
                # Открываем изображение
                with Image.open(img_path) as img:
                    # Конвертируем в RGB если нужно
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    # Создаем новое имя файла с расширением .jpg
                    new_name = os.path.splitext(img_name)[0] + '.jpg'
                    new_path = os.path.join(class_path, new_name)

                    # Сохраняем как JPEG
                    img.save(new_path, 'JPEG', quality=95)

                    # Если имя файла изменилось, удаляем старый файл
                    if new_name != img_name:
                        os.remove(img_path)

                    converted_count += 1

            except Exception as e:
                print(f"❌ Ошибка конвертации {img_name}: {e}")
                try:
                    os.remove(img_path)
                    deleted_count += 1
                except:
                    pass

    print(f"\n📊 Результаты конвертации:")
    print(f"   ✅ Конвертировано: {converted_count} файлов")
    print(f"   🗑️ Удалено: {deleted_count} файлов")

    # Посчитаем итоговые файлы
    total_final = 0
    for class_name in ["ostrich", "pigeon", "penguin", "other_bird"]:
        class_path = os.path.join(data_path, class_name)
        if os.path.exists(class_path):
            jpg_files = [f for f in os.listdir(class_path) if f.lower().endswith('.jpg')]
            print(f"   📁 {class_name}: {len(jpg_files)} .jpg файлов")
            total_final += len(jpg_files)

    print(f"   📈 Всего .jpg файлов: {total_final}")

    return total_final


if __name__ == "__main__":
    convert_and_clean_images()