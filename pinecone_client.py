"""
Модуль для работы с Pinecone vector database.
Содержит класс клиента для управления индексом и выполнения поиска.
"""

import time
from typing import List, Dict, Any, Optional
from pinecone import Pinecone, ServerlessSpec


class PineconeClient:
    """
    Клиент для работы с Pinecone vector database.
    
    Attributes:
        api_key: API ключ Pinecone
        index_name: Название индекса
        pc: Экземпляр клиента Pinecone
        index: Экземпляр индекса
    """
    
    def __init__(self, api_key: str, index_name: str):
        """
        Инициализирует клиент Pinecone.
        
        Args:
            api_key: API ключ Pinecone
            index_name: Название индекса для работы
        """
        self.api_key = api_key
        self.index_name = index_name
        self.pc = None
        self.index = None
        self._connect()
    
    def _connect(self):
        """
        Подключается к Pinecone с использованием API ключа.
        """
        print("Подключение к Pinecone...")
        self.pc = Pinecone(api_key=self.api_key)
        print("Подключение успешно установлено")
    
    def index_exists(self) -> bool:
        """
        Проверяет существование индекса.
        
        Returns:
            bool: True если индекс существует, иначе False
        """
        existing_indexes = self.pc.list_indexes().names()
        return self.index_name in existing_indexes
    
    def create_index(self, dimension: int, metric: str = "cosine"):
        """
        Создает новый индекс в Pinecone.
        
        Args:
            dimension: Размерность векторов
            metric: Метрика сходства (cosine, euclidean, dotproduct)
        """
        if self.index_exists():
            # Проверяем соответствие размерности
            existing_index = self.pc.describe_index(self.index_name)
            if existing_index.dimension != dimension:
                print(f"ВНИМАНИЕ: Индекс '{self.index_name}' существует с размерностью {existing_index.dimension},")
                print(f"           а требуется {dimension}.")
                print(f"           Индекс будет пересоздан.")
                self.delete_index()
            else:
                print(f"Индекс '{self.index_name}' уже существует с правильной размерностью")
                return
        
        print(f"Создание индекса '{self.index_name}' (dimension={dimension}, metric={metric})...")
        start_time = time.time()
        
        self.pc.create_index(
            name=self.index_name,
            dimension=dimension,
            metric=metric,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        
        # Ждем готовности индекса
        print("Ожидание готовности индекса...")
        while not self.pc.describe_index(self.index_name).status["ready"]:
            time.sleep(1)
        
        create_time = time.time() - start_time
        print(f"Индекс создан за {create_time:.2f} сек.")
    
    def delete_index(self):
        """
        Удаляет индекс из Pinecone.
        """
        if not self.index_exists():
            print(f"Индекс '{self.index_name}' не существует")
            return
        
        print(f"Удаление индекса '{self.index_name}'...")
        start_time = time.time()
        
        self.pc.delete_index(self.index_name)
        
        delete_time = time.time() - start_time
        print(f"Индекс удален за {delete_time:.2f} сек.")
    
    def connect_to_index(self):
        """
        Подключается к существующему индексу.
        """
        if not self.index_exists():
            raise ValueError(f"Индекс '{self.index_name}' не существует")
        
        print(f"Подключение к индексу '{self.index_name}'...")
        self.index = self.pc.Index(self.index_name)
        print("Подключение к индексу успешно")
    
    def clear_index(self):
        """
        Очищает индекс, удаляя все векторы.
        """
        if self.index is None:
            raise ValueError("Сначала подключитесь к индексу")
        
        print("Очистка индекса...")
        start_time = time.time()
        
        try:
            self.index.delete(delete_all=True)
            clear_time = time.time() - start_time
            print(f"Индекс очищен за {clear_time:.2f} сек.")
        except Exception as e:
            # Проверяем, не ошибка ли это пустого namespace
            error_msg = str(e)
            if "404" in error_msg or "not found" in error_msg.lower():
                print("Индекс уже пуст или namespace не существует")
            else:
                raise e
        
        clear_time = time.time() - start_time
        print(f"Очистка завершена за {clear_time:.2f} сек.")
    
    def upsert_vectors(
        self,
        vectors: List[List[float]],
        ids: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None
    ) -> int:
        """
        Загружает векторы в индекс через upsert.
        
        Args:
            vectors: Список векторов для загрузки
            ids: Список уникальных идентификаторов
            metadata: Список метаданных (опционально)
            
        Returns:
            int: Количество успешно загруженных векторов
        """
        if self.index is None:
            raise ValueError("Сначала подключитесь к индексу")
        
        if len(vectors) != len(ids):
            raise ValueError("Количество векторов и ID должно совпадать")
        
        print(f"Загрузка {len(vectors)} векторов в Pinecone...")
        start_time = time.time()
        
        # Формируем данные для upsert
        upsert_data = []
        for i, (vec, vec_id) in enumerate(zip(vectors, ids)):
            item = {"id": vec_id, "values": vec}
            if metadata and i < len(metadata):
                item["metadata"] = metadata[i]
            upsert_data.append(item)
        
        # Выполняем upsert
        self.index.upsert(vectors=upsert_data)
        
        upsert_time = time.time() - start_time
        print(f"Векторы загружены за {upsert_time:.2f} сек.")
        
        return len(vectors)
    
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        include_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Выполняет семантический поиск по индексу.
        
        Args:
            query_vector: Вектор запроса
            top_k: Количество результатов для возврата
            include_metadata: Включать ли метаданные в результат
            
        Returns:
            List[Dict]: Список результатов поиска
        """
        if self.index is None:
            raise ValueError("Сначала подключитесь к индексу")
        
        results = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=include_metadata
        )
        
        return results.get("matches", [])
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Получает статистику индекса.
        
        Returns:
            Dict: Статистика индекса
        """
        if self.index is None:
            raise ValueError("Сначала подключитесь к индексу")
        
        return self.index.describe_index_stats()
    
    def get_index_info(self) -> Dict[str, Any]:
        """
        Получает информацию об индексе.
        
        Returns:
            Dict: Информация об индексе
        """
        return self.pc.describe_index(self.index_name)
