"""
Модуль для работы с embedding-моделью.
Использует ProxyAPI (OpenAI-совместимый API) для генерации векторных представлений текста.
Документация: https://proxyapi.ru/docs/openai-embeddings
"""

import time
from typing import List
from openai import OpenAI
import os


class EmbeddingModel:
    """
    Класс для управления embedding-моделью и генерации векторов.
    
    Attributes:
        model_name (str): Название модели для загрузки
        client: OpenAI клиент (ProxyAPI)
        dimension (int): Размерность выходных векторов
    """
    
    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        base_url: str = "https://api.proxyapi.ru/openai/v1"
    ):
        """
        Инициализирует embedding-модель через ProxyAPI.
        
        Args:
            model_name: Название модели (text-embedding-3-small или text-embedding-3-large)
            base_url: Базовый URL API ProxyAPI
        """
        self.model_name = model_name
        self.base_url = base_url
        self.client = None
        self.dimension = None
        self._init_client()
    
    def _init_client(self):
        """
        Инициализирует OpenAI клиент (ProxyAPI) и определяет размерность векторов.
        """
        print(f"Загрузка embedding-модели: {self.model_name}...")
        start_time = time.time()
        
        api_key = os.getenv("PROXYAPI_API_KEY")
        if not api_key:
            raise ValueError(
                "PROXYAPI_API_KEY не найден в переменных окружения. "
                "Добавьте ключ в .env файл."
            )
        
        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url
        )
        
        # Определяем размерность через пробный запрос
        test_embedding = self.client.embeddings.create(
            input="test",
            model=self.model_name
        ).data[0].embedding
        
        self.dimension = len(test_embedding)
        
        load_time = time.time() - start_time
        print(f"Модель загружена за {load_time:.2f} сек. Размерность вектора: {self.dimension}")
    
    def encode_texts(self, texts: List[str], show_progress: bool = True) -> List[List[float]]:
        """
        Генерирует embeddings для списка текстов.
        
        Args:
            texts: Список текстов для кодирования
            show_progress: Показывать ли прогресс-бар
            
        Returns:
            List[List[float]]: Список векторных представлений
        """
        if not texts:
            return []
        
        print(f"Генерация embeddings для {len(texts)} текстов...")
        start_time = time.time()
        
        # ProxyAPI принимает до 2048 текстов за запрос
        embeddings = []
        batch_size = 100  # Оптимальный размер батча
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model_name
            )
            embeddings.extend([item.embedding for item in response.data])
        
        gen_time = time.time() - start_time
        print(f"Embeddings сгенерированы за {gen_time:.2f} сек.")
        
        return embeddings
    
    def encode_single(self, text: str) -> List[float]:
        """
        Генерирует embedding для одного текста.
        
        Args:
            text: Текст для кодирования
            
        Returns:
            List[float]: Векторное представление
        """
        response = self.client.embeddings.create(
            input=[text],
            model=self.model_name
        )
        return response.data[0].embedding
    
    def get_dimension(self) -> int:
        """
        Возвращает размерность векторов модели.
        
        Returns:
            int: Размерность вектора
        """
        return self.dimension
    
    def get_model_name(self) -> str:
        """
        Возвращает название модели.
        
        Returns:
            str: Название модели
        """
        return self.model_name
