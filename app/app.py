import os
import sys
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont
import gradio as gr
import json
from pathlib import Path

# Добавляем путь к experiments для импорта моделей
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'experiments'))


class BirdClassifier:
    def __init__(self):
        self.model = None
        self.class_names = []
        self.transform = None
        self.load_model()

    def load_model(self):
        """Загрузка модели классификации птиц"""
        try:
            model_path = os.path.join('models', 'bird_classifier.pth')

            if not os.path.exists(model_path):
                model_path = os.path.join('..', 'experiments', 'models', 'bird_classifier.pth')

            print(f"🔄 Загрузка модели из: {model_path}")
            checkpoint = torch.load(model_path, map_location='cpu')

            # Получаем классы
            self.class_names = checkpoint.get('class_names', ['ostrich', 'other_bird', 'penguin', 'pigeon'])

            # Создаем модель ResNet18
            self.model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=False)
            self.model.fc = torch.nn.Linear(self.model.fc.in_features, len(self.class_names))

            # Загружаем веса
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)

            self.model.eval()

            # Трансформации для изображений
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

            print("✅ Модель загружена успешно!")
            print(f"🎯 Классы: {self.class_names}")

        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            raise

    def predict(self, image):
        """Предсказание класса птицы"""
        try:
            # Конвертируем в RGB если нужно
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Применяем трансформации
            input_tensor = self.transform(image).unsqueeze(0)

            # Предсказание
            with torch.no_grad():
                output = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)

            # Формируем результаты
            results = []
            for i, prob in enumerate(probabilities):
                results.append({
                    'class': self.class_names[i],
                    'probability': prob.item(),
                    'percentage': prob.item() * 100
                })

            # Сортируем по убыванию вероятности
            results.sort(key=lambda x: x['probability'], reverse=True)

            return results

        except Exception as e:
            print(f"❌ Ошибка предсказания: {e}")
            return []

    def create_result_image(self, original_image, results):
        """Создаем изображение с результатами"""
        # Создаем копию для аннотаций
        result_image = original_image.copy()
        draw = ImageDraw.Draw(result_image)

        # Пытаемся загрузить шрифт, иначе используем стандартный
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()

        # Добавляем текст с результатами
        y_offset = 10
        for i, result in enumerate(results[:3]):  # Топ-3 результата
            text = f"{result['class']}: {result['percentage']:.1f}%"
            color = "green" if i == 0 else "orange" if i == 1 else "red"

            # Фон для текста
            bbox = draw.textbbox((0, 0), text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            draw.rectangle([10, y_offset, 15 + text_width, y_offset + text_height + 5], fill="black")
            draw.text((12, y_offset), text, fill=color, font=font)

            y_offset += text_height + 10

        return result_image


def classify_bird(image):
    """Функция для Gradio интерфейса"""
    if image is None:
        return None, "⚠️ Пожалуйста, загрузите изображение"

    try:
        results = classifier.predict(image)

        if not results:
            return None, "❌ Ошибка при классификации изображения"

        # Создаем изображение с результатами
        result_image = classifier.create_result_image(image, results)

        # Формируем текстовый результат
        result_text = "🔍 Результаты классификации:\n\n"
        for i, result in enumerate(results):
            emoji = "🎯" if i == 0 else "📊" if i == 1 else "   "
            result_text += f"{emoji} {result['class']}: {result['percentage']:.1f}%\n"

        # Добавляем уверенность предсказания
        top_confidence = results[0]['percentage']
        if top_confidence > 80:
            confidence_level = "🟢 Высокая уверенность"
        elif top_confidence > 60:
            confidence_level = "🟡 Средняя уверенность"
        else:
            confidence_level = "🔴 Низкая уверенность"

        result_text += f"\n{confidence_level}"

        return result_image, result_text

    except Exception as e:
        return None, f"❌ Ошибка: {str(e)}"


def get_class_info():
    """Информация о классах птиц"""
    class_descriptions = {
        'ostrich': '🦩 Страус - крупная нелетающая птица',
        'other_bird': '🐦 Другие птицы - различные виды птиц',
        'penguin': '🐧 Пингвин - нелетающая морская птица',
        'pigeon': '🕊️ Голубь - городская и дикая птица'
    }

    info_text = "🏷️ Классы птиц в системе:\n\n"
    for class_name, description in class_descriptions.items():
        info_text += f"• {description}\n"

    return info_text


def get_model_info():
    """Информация о модели"""
    try:
        info_path = os.path.join('..', 'experiments', 'models', 'model_info.json')
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                model_info = json.load(f)

            info_text = "📊 Информация о модели:\n\n"
            info_text += f"• Точность: {model_info.get('final_accuracy', 'N/A')}%\n"
            info_text += f"• Обучающих изображений: {model_info.get('total_images', 'N/A')}\n"
            info_text += f"• Эпох обучения: {len(model_info.get('training_losses', []))}\n"
            info_text += f"• Архитектура: ResNet18\n"

            return info_text
    except:
        pass

    return "📊 Модель: ResNet18, дообучена на 4 класса птиц"


# Инициализация классификатора
print("🚀 Запуск Bird Classifier App...")
classifier = BirdClassifier()

# Создаем интерфейс Gradio
with gr.Blocks(theme=gr.themes.Soft(), title="Bird Species Classifier") as demo:
    gr.Markdown(
        """
        # 🐦 Классификатор видов птиц
        **Загрузите изображение птицы и получите предсказание вида**
        """
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="🖼️ Загрузите изображение птицы",
                type="pil",
                sources=["upload", "clipboard"],
                height=300
            )

            classify_btn = gr.Button(
                "🔍 Классифицировать птицу",
                variant="primary",
                size="lg"
            )

            with gr.Accordion("ℹ️ Информация о системе", open=False):
                gr.Markdown(get_class_info())
                gr.Markdown(get_model_info())

        with gr.Column():
            image_output = gr.Image(
                label="📊 Результат с аннотациями",
                height=300
            )

            text_output = gr.Textbox(
                label="📈 Детальные результаты",
                lines=8,
                max_lines=10
            )

    # Примеры изображений
    gr.Markdown("## 🎲 Примеры для тестирования")

    # Пытаемся найти примеры изображений
    example_images = []
    example_folders = [
        "../data/raw/ostrich",
        "../data/raw/penguin",
        "../data/raw/pigeon",
        "../data/raw/other_bird"
    ]

    for folder in example_folders:
        if os.path.exists(folder):
            for file in os.listdir(folder)[:2]:  # Берем по 2 изображения из каждой папки
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    example_images.append(os.path.join(folder, file))

    if example_images:
        gr.Examples(
            examples=example_images[:8],  # Максимум 8 примеров
            inputs=image_input,
            outputs=[image_output, text_output],
            fn=classify_bird,
            cache_examples=False
        )

    # Обработчик кнопки
    classify_btn.click(
        fn=classify_bird,
        inputs=image_input,
        outputs=[image_output, text_output]
    )

    # Инструкция
    gr.Markdown(
        """
        ## 📖 Инструкция по использованию:

        1. **Загрузите изображение** птицы через загрузку или перетаскивание
        2. **Нажмите кнопку** "Классифицировать птицу" 
        3. **Получите результат** с вероятностями для каждого класса
        4. **Используйте примеры** для быстрого тестирования

        ### 🎯 Поддерживаемые классы:
        - 🦩 **Страус** (ostrich)
        - 🐦 **Другие птицы** (other_bird) 
        - 🐧 **Пингвин** (penguin)
        - 🕊️ **Голубь** (pigeon)

        ### 💡 Советы:
        - Используйте четкие изображения птиц
        - Птица должна быть хорошо видна
        - Лучшие результаты на фотографиях с естественным освещением
        """
    )

if __name__ == "__main__":
    # Создаем необходимые папки
    os.makedirs('models', exist_ok=True)

    print("🌐 Запуск веб-интерфейса...")
    print("📧 Доступно по адресу: http://localhost:7860")
    print("🛑 Для остановки нажмите Ctrl+C")

    demo.launch(
        server_name="0.0.0.0",  # Доступ с других устройств
        server_port=7861,
        share=False,  # Поставьте True для публичной ссылки
        inbrowser=True  # Автоматически открыть браузер
    )