# train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import time
import logging
import json
from pathlib import Path

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BirdDataset(Dataset):
    def __init__(self, data_dir, transform=None, target_size=(224, 224)):
        self.data_dir = data_dir
        self.transform = transform
        self.target_size = target_size
        self.classes = sorted([d.name for d in Path(data_dir).iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.samples = []

        logger.info(f"Загрузка данных из {data_dir}")
        logger.info(f"Классы: {self.classes}")

        # Безопасная загрузка изображений - без удаления файлов
        for class_name in self.classes:
            class_dir = Path(data_dir) / class_name
            if not class_dir.exists():
                logger.warning(f"Директория {class_dir} не существует, пропускаем")
                continue

            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    self.samples.append((img_path, self.class_to_idx[class_name]))

        logger.info(f"Загружено {len(self.samples)} изображений")

        if len(self.samples) == 0:
            logger.warning("Не найдено ни одного изображения для обучения!")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            # Пытаемся загрузить изображение
            image = Image.open(img_path).convert('RGB')

            # Автоматически исправляем ориентацию на основе EXIF данных
            try:
                exif = image._getexif()
                if exif:
                    orientation = exif.get(0x0112)
                    if orientation == 3:
                        image = image.rotate(180, expand=True)
                    elif orientation == 6:
                        image = image.rotate(270, expand=True)
                    elif orientation == 8:
                        image = image.rotate(90, expand=True)
            except Exception:
                pass  # Игнорируем ошибки EXIF

            # Изменяем размер если нужно
            if image.size != self.target_size:
                image = image.resize(self.target_size, Image.Resampling.LANCZOS)

            if self.transform:
                image = self.transform(image)

            return image, label

        except Exception as e:
            logger.warning(f"Ошибка загрузки {img_path}: {e}")
            # Вместо удаления файла, создаем черное изображение как заглушку
            dummy_image = Image.new('RGB', self.target_size, color='black')
            if self.transform:
                dummy_image = self.transform(dummy_image)
            return dummy_image, label


class BirdClassifier:
    def __init__(self, num_classes, model_name='resnet18'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Используется устройство: {self.device}")

        if model_name == 'resnet18':
            self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        elif model_name == 'efficientnet':
            self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, num_classes)
        else:
            raise ValueError(f"Неизвестная модель: {model_name}")

        self.model = self.model.to(self.device)
        logger.info(f"Модель {model_name} инициализирована для {num_classes} классов")

    def get_transforms(self):
        """Аугментация данных для обучения и преобразования для валидации"""
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        return train_transform, val_transform

    def train(self, train_loader, val_loader, epochs=25, lr=0.001):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        train_losses = []
        val_accuracies = []

        logger.info("Начинаем обучение...")

        for epoch in range(epochs):
            start_time = time.time()

            # Обучение
            self.model.train()
            running_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            # Валидация
            self.model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            epoch_loss = running_loss / len(train_loader)
            epoch_acc = 100 * correct / total
            epoch_time = time.time() - start_time

            train_losses.append(epoch_loss)
            val_accuracies.append(epoch_acc)

            logger.info(f'Epoch [{epoch + 1}/{epochs}] | '
                        f'Loss: {epoch_loss:.4f} | '
                        f'Accuracy: {epoch_acc:.2f}% | '
                        f'Time: {epoch_time:.2f}s')

            scheduler.step()

        return train_losses, val_accuracies

    def save_model(self, path, class_names, class_to_idx):
        """Сохраняет модель и информацию о классах"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'class_names': class_names,
            'class_to_idx': class_to_idx,
            'model_architecture': 'resnet18'
        }, path)
        logger.info(f"Модель сохранена в {path}")


def create_data_loaders(data_dir, batch_size=32, val_split=0.2):
    """Создает DataLoader'ы для обучения и валидации"""

    # Сначала создаем датасет чтобы получить информацию о классах
    full_dataset = BirdDataset(data_dir)

    if len(full_dataset) == 0:
        raise ValueError("Не найдено изображений для обучения!")

    # Получаем трансформы
    classifier = BirdClassifier(num_classes=len(full_dataset.classes))
    train_transform, val_transform = classifier.get_transforms()

    # Создаем отдельные датасеты для обучения и валидации
    train_dataset = BirdDataset(data_dir, transform=train_transform)
    val_dataset = BirdDataset(data_dir, transform=val_transform)

    # Разделяем индексы для train/val
    dataset_size = len(full_dataset.samples)
    indices = list(range(dataset_size))
    split = int(np.floor(val_split * dataset_size))

    np.random.seed(42)
    np.random.shuffle(indices)

    train_indices, val_indices = indices[split:], indices[:split]

    # Применяем разделение к датасетам
    train_dataset.samples = [train_dataset.samples[i] for i in train_indices]
    val_dataset.samples = [val_dataset.samples[i] for i in val_indices]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(f"Train: {len(train_dataset)} images, Val: {len(val_dataset)} images")

    return train_loader, val_loader, full_dataset.classes, full_dataset.class_to_idx


def plot_training_history(train_losses, val_accuracies, save_path='training_history.png'):
    """Визуализирует процесс обучения"""
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Validation Accuracy', color='orange')
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Графики обучения сохранены в {save_path}")


def main():
    # Конфигурация
    DATA_DIR = "data/raw"  # Путь к данным
    BATCH_SIZE = 16
    EPOCHS = 15
    LEARNING_RATE = 0.001
    MODEL_SAVE_PATH = "models/bird_classifier.pth"

    try:
        logger.info("=== ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ КЛАССИФИКАЦИИ ПТИЦ ===")

        # Проверяем наличие данных
        if not os.path.exists(DATA_DIR):
            logger.error(f"Директория с данными {DATA_DIR} не существует!")
            return

        # Создаем директорию для моделей
        os.makedirs("models", exist_ok=True)
        os.makedirs("experiments/outputs", exist_ok=True)

        # Создаем DataLoader'ы
        logger.info("Создание DataLoader'ов...")
        train_loader, val_loader, classes, class_to_idx = create_data_loaders(DATA_DIR, BATCH_SIZE)

        # Инициализируем модель
        logger.info("Инициализация модели...")
        classifier = BirdClassifier(num_classes=len(classes), model_name='resnet18')

        # Обучаем модель
        logger.info("Запуск обучения...")
        train_losses, val_accuracies = classifier.train(
            train_loader, val_loader,
            epochs=EPOCHS,
            lr=LEARNING_RATE
        )

        # Сохраняем модель
        classifier.save_model(MODEL_SAVE_PATH, classes, class_to_idx)

        # Визуализируем процесс обучения
        plot_training_history(train_losses, val_accuracies, 'experiments/outputs/training_history.png')

        # Финальная оценка
        final_accuracy = val_accuracies[-1] if val_accuracies else 0
        logger.info(f"Обучение завершено! Финальная точность: {final_accuracy:.2f}%")

        # Сохраняем информацию о классах
        class_info = {
            'classes': classes,
            'class_to_idx': class_to_idx,
            'final_accuracy': final_accuracy,
            'training_losses': train_losses,
            'val_accuracies': val_accuracies,
            'total_images': len(train_loader.dataset) + len(val_loader.dataset)
        }

        # Сохраняем информацию о модели
        info_path = "models/model_info.json"
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(class_info, f, indent=2, ensure_ascii=False)
        logger.info(f"Информация о модели сохранена в {info_path}")

        # Сохраняем результаты обучения
        results_path = "experiments/outputs/training_results.txt"
        with open(results_path, 'w', encoding='utf-8') as f:
            f.write("=== РЕЗУЛЬТАТЫ ОБУЧЕНИЯ ===\n")
            f.write(f"Финальная точность: {final_accuracy:.2f}%\n")
            f.write(f"Всего изображений: {class_info['total_images']}\n")
            f.write(f"Классы: {', '.join(classes)}\n")
            f.write(f"Количество эпох: {EPOCHS}\n")
            f.write(f"Размер батча: {BATCH_SIZE}\n")
            f.write(f"Learning rate: {LEARNING_RATE}\n")

        logger.info(f"Результаты сохранены в {results_path}")
        logger.info("=== ОБУЧЕНИЕ УСПЕШНО ЗАВЕРШЕНО ===")

    except Exception as e:
        logger.error(f"Критическая ошибка во время обучения: {e}")
        import traceback
        logger.error(traceback.format_exc())
        logger.info("Проверьте наличие данных в директории data/raw/")


if __name__ == "__main__":
    main()