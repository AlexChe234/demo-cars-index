"""
Основной модуль демонстрации работы с Pinecone vector database..

Этот скрипт:
1. Подключается к Pinecone
2. Загружает embedding-модель
3. Создает индекс при необходимости
4. Генерирует embeddings для данных об автомобилях
5. Загружает данные в Pinecone
6. Выполняет семантический поиск по тестовым запросам
7. Выводит результаты в удобном формате

Для запуска необходимо настроить файл .env с API ключом Pinecone.
"""

import time
import os
from dotenv import load_dotenv

from data import get_car_data, get_car_count
from embeddings import EmbeddingModel
from pinecone_client import PineconeClient


# Тестовые запросы для демонстрации семантического поиска
SEARCH_QUERIES = [
    "электрический автомобиль для города",
    "быстрый спортивный автомобиль",
    "экономичный расход топлива",
    "надежный семейный кроссовер",
    "автомобиль с автопилотом",
]


def load_environment() -> tuple[str, str]:
    """
    Загружает переменные окружения из файла .env.
    
    Returns:
        tuple: (api_key, index_name)
        
    Raises:
        ValueError: Если необходимые переменные не найдены
    """
    load_dotenv()
    
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    
    if not api_key:
        raise ValueError(
            "PINECONE_API_KEY не найден в .env файле. "
            "Скопируйте .env.example в .env и добавьте ваш API ключ."
        )
    
    if not index_name:
        raise ValueError(
            "PINECONE_INDEX_NAME не найден в .env файле. "
            "Скопируйте .env.example в .env и добавьте имя индекса."
        )
    
    return api_key, index_name


def prepare_metadata(car_data: list[dict]) -> list[dict]:
    """
    Подготавливает метаданные для загрузки в Pinecone.
    
    Args:
        car_data: Список записей с автомобилями
        
    Returns:
        list: Список метаданных с исходным текстом
    """
    return [{"text": item["text"]} for item in car_data]


def print_search_results(query: str, results: list[dict]):
    """
    Выводит результаты поиска в удобном формате.
    
    Args:
        query: Текст запроса
        results: Результаты поиска от Pinecone
    """
    print("\n" + "=" * 60)
    print(f"Запрос: {query}")
    print("-" * 60)
    
    if not results:
        print("Результаты не найдены")
        return
    
    for i, match in enumerate(results, 1):
        score = match.get("score", 0)
        metadata = match.get("metadata", {})
        text = metadata.get("text", "Текст не найден")
        vec_id = match.get("id", "unknown")
        
        print(f"\n{i}. ID: {vec_id}")
        print(f"   Score: {score:.4f}")
        print(f"   Text: {text}")


def print_header(text: str):
    """
    Выводит заголовок раздела.
    
    Args:
        text: Текст заголовка
    """
    print("\n" + "=" * 60)
    print(f" {text}")
    print("=" * 60)


def main():
    """
    Основная функция демонстрации работы с Pinecone.
    """
    total_start_time = time.time()
    
    print_header("ДЕМОНСТРАЦИЯ PINECONE VECTOR DATABASE")
    
    # Шаг 1: Загрузка переменных окружения
    print_header("ШАГ 1: Загрузка конфигурации")
    try:
        api_key, index_name = load_environment()
        print(f"API Key: {api_key[:10]}...{api_key[-5:]}")
        print(f"Index Name: {index_name}")
    except ValueError as e:
        print(f"Ошибка: {e}")
        return
    
    # Шаг 2: Инициализация embedding-модели
    print_header("ШАГ 2: Инициализация embedding-модели")
    embedding_model = EmbeddingModel()
    print(f"Модель: {embedding_model.get_model_name()}")
    print(f"Размерность вектора: {embedding_model.get_dimension()}")
    
    # Шаг 3: Подключение к Pinecone и создание индекса
    print_header("ШАГ 3: Работа с Pinecone индексом")
    client = PineconeClient(api_key=api_key, index_name=index_name)
    
    # Создаем индекс если не существует (или пересоздаем при несовпадении размерности)
    client.create_index(dimension=embedding_model.get_dimension(), metric="cosine")
    
    # Подключаемся к индексу
    client.connect_to_index()
    
    # Получаем информацию об индексе
    index_info = client.get_index_info()
    print(f"\nИнформация об индексе:")
    print(f"  - Название: {index_info.name}")
    print(f"  - Размерность: {index_info.dimension}")
    print(f"  - Метрика: {index_info.metric}")
    
    # Шаг 4: Загрузка данных
    print_header("ШАГ 4: Подготовка и загрузка данных")
    car_data = get_car_data()
    print(f"Количество записей: {get_car_count()}")
    
    # Извлекаем тексты и ID
    texts = [item["text"] for item in car_data]
    ids = [item["id"] for item in car_data]
    
    # Очищаем индекс перед загрузкой
    client.clear_index()
    
    # Генерируем embeddings
    print_header("ШАГ 5: Генерация embeddings")
    embeddings = embedding_model.encode_texts(texts)
    
    # Подготавливаем метаданные
    metadata = prepare_metadata(car_data)
    
    # Загружаем векторы в Pinecone
    print_header("ШАГ 6: Загрузка векторов в Pinecone")
    uploaded_count = client.upsert_vectors(
        vectors=embeddings,
        ids=ids,
        metadata=metadata
    )
    print(f"Успешно загружено векторов: {uploaded_count}")
    
    # Получаем статистику индекса
    stats = client.get_index_stats()
    print(f"Общее количество векторов в индексе: {stats.get('total_vector_count', 'N/A')}")
    
    # Шаг 7: Семантический поиск
    print_header("ШАГ 7: Семантический поиск")
    
    for query in SEARCH_QUERIES:
        print(f"\nВыполнение поиска: '{query}'")
        
        # Генерируем embedding для запроса
        query_embedding = embedding_model.encode_single(query)
        
        # Выполняем поиск
        results = client.search(query_vector=query_embedding, top_k=3)
        
        # Выводим результаты
        print_search_results(query, results)
    
    # Итоговая статистика
    total_time = time.time() - total_start_time
    print_header("ИТОГИ")
    print(f"Общее время выполнения: {total_time:.2f} сек.")
    print(f"Количество обработанных документов: {get_car_count()}")
    print(f"Количество поисковых запросов: {len(SEARCH_QUERIES)}")
    print(f"Embedding модель: {embedding_model.get_model_name()}")
    print(f"Размерность вектора: {embedding_model.get_dimension()}")
    print("\nДемонстрация завершена успешно!")


if __name__ == "__main__":
    main()
