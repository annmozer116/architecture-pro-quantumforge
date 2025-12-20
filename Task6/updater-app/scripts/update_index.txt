"""
Скрипт автоматического обновления векторного индекса
Обнаруживает новые/измененные документы и обновляет векторную БД
"""

import os
import sys
import json
import logging
import hashlib
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Set, Tuple
import argparse

from langchain_community.document_loaders import TextLoader
# from pprint import pprint

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================
class Config:
    """Конфигурация индексатора"""
    
    # Пути
    SCRIPT_DIR = Path(__file__).parent  # Директория где лежит скрипт
    TASK_DIR = SCRIPT_DIR.parent.parent
    DOCS_DIR = TASK_DIR / 'knowledge_base'                  # Мониторимая директория
    VECTOR_STORE_PATH = TASK_DIR / 'chroma-db' 
    LOGS_DIR = SCRIPT_DIR.parent / "logs" 
    CACHE_DIR = TASK_DIR.parent / 'cache' 
    COLLECTION_NAME = "quantumforge_knowledge_base"
    STATE_FILE = SCRIPT_DIR.parent / ".index_state.json"   # Файл состояния
    
    # Параметры обработки
    CHUNK_SIZE = 300
    CHUNK_OVERLAP = 200
    EMBEDDING_MODEL = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'
    
    # Поддерживаемые форматы
    SUPPORTED_EXTENSIONS = {
        '.txt': TextLoader
    }
    
    # Логирование
    LOG_LEVEL = logging.INFO
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    @classmethod
    def setup_directories(cls):
        """Создает необходимые директории"""
        for directory in [cls.DOCS_DIR, cls.VECTOR_STORE_PATH, cls.LOGS_DIR]:
            directory.mkdir(exist_ok=True, parents=True)

# ============================================================================
# ЛОГИРОВАНИЕ
# ============================================================================
class JsonLogger:
    """Логирование в JSON формате"""
    
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        log_dir.mkdir(exist_ok=True)
    
    def create_log_entry(self, operation: str, **kwargs) -> Dict:
        """Создает запись лога"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            **kwargs
        }
        return entry
    
    def save_log(self, entry: Dict):
        """Сохраняет лог в файл"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.log_dir / f"index_update_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(entry, f, indent=2, ensure_ascii=False)
        
        # Также выводим в stdout для Docker
        print(json.dumps(entry, ensure_ascii=False))
        
        return filename

# ============================================================================
# УПРАВЛЕНИЕ СОСТОЯНИЕМ
# ============================================================================
class StateManager:
    """Управление состоянием индексации (отслеживает обработанные файлы)"""
    
    def __init__(self, state_file: Path):
        self.state_file = state_file
        self.state = self._load_state()
    
    def _load_state(self) -> Dict:
        """Загружает состояние из файла"""
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        
        # Состояние по умолчанию
        return {
            "last_updated": None,
            "processed_files": {},  # {file_path: {"hash": "...", "mtime": ..., "chunks_count": ...}}
            "total_chunks": 0
        }
    
    def save_state(self):
        """Сохраняет состояние в файл"""
        self.state["last_updated"] = datetime.now().isoformat()
        
        with open(self.state_file, 'w', encoding='utf-8') as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
    
    def get_file_hash(self, file_path: Path) -> str:
        """Вычисляет хэш файла"""
        with open(file_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def is_file_changed(self, file_path: Path) -> Tuple[bool, bool]:
        """
        Проверяет, изменился ли файл
        
        Returns:
            (is_new, is_changed)
        """
        file_str = str(file_path)
        mtime = file_path.stat().st_mtime
        
        if file_str not in self.state["processed_files"]:
            return True, True  # Новый файл
        
        file_info = self.state["processed_files"][file_str]
        
        # Проверяем изменение времени модификации
        if mtime > file_info.get("mtime", 0):
            # Проверяем хэш для уверенности
            current_hash = self.get_file_hash(file_path)
            if current_hash != file_info.get("hash", ""):
                return False, True  # Изменен
        
        return False, False  # Не изменился
    
    def update_file_state(self, file_path: Path, chunks_count: int):
        """Обновляет состояние файла"""
        file_str = str(file_path)
        
        self.state["processed_files"][file_str] = {
            "hash": self.get_file_hash(file_path),
            "mtime": file_path.stat().st_mtime,
            "chunks_count": chunks_count,
            "updated": datetime.now().isoformat()
        }
    
    def remove_deleted_files(self, existing_files: Set[str]) -> List[str]:
        """Удаляет из состояния удаленные файлы"""
        # state_files = set()

        state_files = set(self.state["processed_files"].keys())
        deleted_files = list(state_files - existing_files)
        
        for file_path in deleted_files:
            if file_path in state_files:
                # Уменьшаем счетчик чанков
                chunks_count = self.state["processed_files"][file_path].get("chunks_count", 0)
                self.state["total_chunks"] = max(0, self.state["total_chunks"] - chunks_count)
                del self.state["processed_files"][file_path]
        
        return deleted_files

# ============================================================================
# ОБРАБОТЧИК ДОКУМЕНТОВ
# ============================================================================
class DocumentProcessor:
    """Обработчик документов"""
    
    def __init__(self, config: Config):
        self.config = config
        
        # Инициализация компонентов
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP,
                length_function=len,
                add_start_index=True,
                separators=[" "]
            )

        
        # Загружаем векторную БД
        self.vector_store = Chroma(
            persist_directory=str(config.VECTOR_STORE_PATH),
            embedding_function=self.embeddings,
            collection_name=self.config.COLLECTION_NAME
        )
    
    def scan_documents(self) -> Tuple[List[Path], List[Path], List[str]]:
        """
        Сканирует директорию с документами
        
        Returns:
            (new_files, changed_files, deleted_files)
        """
        state_manager = StateManager(self.config.STATE_FILE)
        
        new_files = []
        changed_files = []
        existing_files = set()
        
        # Ищем все поддерживаемые файлы
        for ext in self.config.SUPPORTED_EXTENSIONS.keys():
            for file_path in self.config.DOCS_DIR.rglob(f"*{ext}"):
                existing_files.add(str(file_path))
                
                is_new, is_changed = state_manager.is_file_changed(file_path)
                
                if is_new:
                    new_files.append(file_path)
                elif is_changed:
                    changed_files.append(file_path)
        
        # Находим удаленные файлы
        deleted_files = state_manager.remove_deleted_files(existing_files)
        
        return new_files, changed_files, deleted_files
    
    def chunking(self, document):

        chunks = self.text_splitter.split_documents([document])
        all_chunks = []
        source_path = document.metadata['source']

        # Добавляем уникальные ID и позиционную информацию
        for i, chunk in enumerate(chunks):
            # Генерируем уникальный ID для чанка
            chunk_id = hashlib.md5(
                f"{source_path}_{i}".encode()
            ).hexdigest()[:16]

            chunk.metadata.update({
                    'chunk_id': chunk_id,
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'char_length': len(chunk.page_content),
                    'processing_date': datetime.now().isoformat(),
                    'source': source_path
                })           
            all_chunks.append(chunk)
        
        return all_chunks

    def process_file(self, file_path: Path):
        """Обрабатывает один файл и возвращает чанки"""
        try:
            loader  = TextLoader(str(file_path))
            
            documents = loader.load()
            all_chunks = []
            # Добавляем метаданные
            for doc in documents:
                doc.metadata.update({
                    'source_path': str(file_path),
                    'file_name': file_path.name,
                    'file_size': file_path.stat().st_size,
                    'last_modified': datetime.fromtimestamp(
                        file_path.stat().st_mtime
                    ).isoformat(),
                    'indexed_at': datetime.now().isoformat()
                })
                chunks = self.chunking(doc)
                all_chunks.extend(chunks)
            
            return all_chunks
            
        except Exception as e:
            raise Exception(f"Ошибка обработки файла {file_path}: {str(e)}")
    
    def update_vector_store(self, chunks: List[any], remove_deleted: bool = False, reindexing: bool = False):
        """
        Обновляет векторную БД
        
        Args:
            chunks: Новые чанки для добавления
            remove_deleted: Удалять ли чанки удаленных файлов
        """
        if not chunks:
            return 0
        if reindexing:
            self.vector_store.reset_collection()

        batch_size = 300
        total_batches = (len(chunks) + batch_size - 1) // batch_size
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = start_idx + batch_size
            batch = chunks[start_idx:end_idx]
            self.vector_store.add_documents(batch)

        # Добавляем чанки в векторную БД
        
        # Сохраняем изменения
        # self.vector_store.persist()
        
        return len(chunks)
    
    def get_stats(self) -> Dict:
        """Возвращает статистику векторной БД"""
        try:
            count = self.vector_store._collection.count()
            return {
                "total_chunks": count,
                "index_size_mb": self._get_index_size()
            }
        except:
            return {"total_chunks": 0, "index_size_mb": 0}
    
    def _get_index_size(self) -> float:
        """Возвращает размер индекса в МБ"""
        total_size = 0
        for file_path in self.config.VECTOR_STORE_PATH.rglob('*'):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        
        return total_size / (1024 * 1024)

# ============================================================================
# ОСНОВНОЙ СКРИПТ
# ============================================================================
class IndexUpdater:
    """Основной класс для обновления индекса"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = JsonLogger(config.LOGS_DIR)
        self.state_manager = StateManager(config.STATE_FILE)
        self.processor = DocumentProcessor(config)
        
        # Настройка логирования
        logging.basicConfig(
            level=config.LOG_LEVEL,
            format=config.LOG_FORMAT
        )
        self.log = logging.getLogger(__name__)
    
    def run(self, full_reindex: bool = False) -> Dict:
        """
        Запускает обновление индекса
        
        Args:
            full_reindex: Полная переиндексация всех документов
        
        Returns:
            Словарь с результатами
        """
        start_time = time.time()
        log_entry = self.logger.create_log_entry("index_update_start")
        
        try:
            self.log.info("🚀 Запуск обновления векторного индекса")
            
            if full_reindex:
                result = self._full_reindex()
            else:
                result = self._incremental_update()
            
            # Добавляем метрики
            result.update({
                "execution_time_seconds": time.time() - start_time,
                "success": True
            })
            
            log_entry.update(result)
            self.logger.save_log(log_entry)
            
            self.log.info(f"✅ Обновление завершено за {result['execution_time_seconds']:.1f} сек")
            
            return result
            
        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "execution_time_seconds": time.time() - start_time
            }
            
            log_entry.update(error_result)
            self.logger.save_log(log_entry)
            
            self.log.error(f"❌ Ошибка обновления индекса: {e}")
            raise
    
    def _incremental_update(self) -> Dict:
        """Инкрементальное обновление (только новые/измененные файлы)"""
        self.log.info("🔍 Сканирование документов...")
        
        # Сканируем документы
        new_files, changed_files, deleted_files = self.processor.scan_documents()
        
        self.log.info(f"📊 Найдено: {len(new_files)} новых, "
                     f"{len(changed_files)} измененных, "
                     f"{len(deleted_files)} удаленных файлов")
        
        # Обрабатываем новые и измененные файлы

        all_chunks = []
        processed_files = []

        for file_path in new_files:
            try: 
                chunks = self.processor.process_file(file_path)
                all_chunks.extend(chunks)
                processed_files.append({
                        "file": str(file_path),
                        "status": "new",
                        "chunks": len(chunks)
                    })
                self.state_manager.update_file_state(file_path, len(chunks))
                self.log.info(f"✅ Обработан {file_path.name}: {len(chunks)} чанков")
                
            except Exception as e:
                    self.log.error(f"❌ Ошибка обработки {file_path}: {e}")
        
        
        # for file_list, status in [(new_files, "new"), (changed_files, "changed")]:
        #     for file_path in file_list:
        #         try:
        #             chunks = self.processor.process_file(file_path)
        #             all_chunks.extend(chunks)
        #             processed_files.append({
        #                 "file": str(file_path),
        #                 "status": status,
        #                 "chunks": len(chunks)
        #             })
                    
        #             # Обновляем состояние
        #             self.state_manager.update_file_state(file_path, len(chunks))
                    
        #             self.log.info(f"✅ Обработан {file_path.name}: {len(chunks)} чанков")
                    
        #         except Exception as e:
        #             self.log.error(f"❌ Ошибка обработки {file_path}: {e}")
        
        # Обновляем векторную БД
        self.log.info(f"📥 Добавление {len(all_chunks)} чанков в векторную БД...")
        added_chunks = self.processor.update_vector_store(all_chunks)
        
        # Обновляем счетчик чанков
        if added_chunks > 0:
            self.state_manager.state["total_chunks"] += added_chunks
        
        # Сохраняем состояние
        self.state_manager.save_state()
        
        # Получаем статистику
        stats = self.processor.get_stats()
        
        return {
            "operation": "incremental_update",
            "processed_files": processed_files,
            "new_files_count": len(new_files),
            "changed_files_count": len(changed_files),
            "deleted_files_count": len(deleted_files),
            "added_chunks": added_chunks,
            "total_chunks": stats["total_chunks"],
            "index_size_mb": stats["index_size_mb"],
            "deleted_files": deleted_files
        }
    
    def _full_reindex(self) -> Dict:
        """Полная переиндексация всех документов"""
        self.log.info("🔄 Запуск полной переиндексации...")
        
        # Очищаем состояние
        self.state_manager.state["processed_files"] = {}
        self.state_manager.state["total_chunks"] = 0
        
        # Находим все файлы
        
        all_files = list(self.config.DOCS_DIR.rglob('*.txt'))
        # all_files = list(self.config.DOCS_DIR.rglob('1.txt'))
        
        self.log.info(f"📁 Всего файлов для индексации: {len(all_files)}")
        
        # Обрабатываем все файлы
        all_chunks = []
        processed_files = []
        
        for file_path in all_files:
            try:
                chunks = self.processor.process_file(file_path)
                all_chunks.extend(chunks)
                
                processed_files.append({
                    "file": str(file_path),
                    "chunks": len(chunks)
                })
                
                # Обновляем состояние
                self.state_manager.update_file_state(file_path, len(chunks))
                
                self.log.info(f"✅ Обработан {file_path.name}: {len(chunks)} чанков")
                
            except Exception as e:
                self.log.error(f"❌ Ошибка обработки {file_path}: {e}")
        
        # Создаем новую векторную БД
        self.log.info(f"🎯 Создание нового индекса из {len(all_chunks)} чанков...")
        
        # Удаляем старую БД
        # import shutil
        # if self.config.VECTOR_STORE_PATH.exists():
        #     shutil.rmtree(self.config.VECTOR_STORE_PATH)

        # self.processor.vector_store.reset_collection()
        batches = self.processor.update_vector_store(all_chunks, reindexing=True)
        # Создаем новую
    
        # self.processor.vector_store.persist()
        
        # Обновляем состояние
        self.state_manager.state["total_chunks"] = len(all_chunks)
        self.state_manager.save_state()
        
        # Получаем статистику
        stats = self.processor.get_stats()
        
        return {
            "operation": "full_reindex",
            "added_chunks": len(all_chunks),
            "processed_files_count": len(processed_files),
            # "total_chunks": stats["total_chunks"],
            "total_chunks": self.processor.vector_store._collection.count(),
            "index_size_mb": stats["index_size_mb"],
            "processed_files": processed_files
        }

# ============================================================================
# CLI ИНТЕРФЕЙС
# ============================================================================
def main():
    """Точка входа"""
    parser = argparse.ArgumentParser(
        description="Обновление векторного индекса документов"
    )
    
    parser.add_argument(
        '--full-reindex',
        action='store_true',
        help='Выполнить полную переиндексацию всех документов'
    )
    
    parser.add_argument(
        '--docs-dir',
        type=Path,
        default=Config.DOCS_DIR,
        help='Директория с документами'
    )
    
    parser.add_argument(
        '--vector-store-dir',
        type=Path,
        default=Config.VECTOR_STORE_PATH,
        help='Директория векторной БД'
    )
    
    parser.add_argument(
        '--config',
        type=Path,
        help='Файл конфигурации YAML'
    )
    
    args = parser.parse_args()
    
    # Обновляем конфигурацию из аргументов
    if args.docs_dir:
        Config.DOCS_DIR = args.docs_dir
    if args.vector_store_dir:
        Config.VECTOR_STORE_PATH = args.vector_store_dir
    
    # Создаем директории
    Config.setup_directories()
    
    # Загружаем конфигурацию из файла если указана
    if args.config and args.config.exists():
        import yaml
        with open(args.config, 'r') as f:
            config_data = yaml.safe_load(f)
            for key, value in config_data.items():
                if hasattr(Config, key):
                    setattr(Config, key, value)
    
    # Запускаем обновление
    updater = IndexUpdater(Config)

    try:
        result = updater.run(full_reindex=args.full_reindex)
        
        # Выводим сводку
        print("\n" + "="*60)
        print("📊 СВОДКА ОБНОВЛЕНИЯ ИНДЕКСА")
        print("="*60)
        
        if result["success"]:
            print(f"✅ Операция: {result['operation']}")
            print(f"📁 Обработано файлов: {result.get('processed_files_count', 'N/A')}")
            print(f"📄 Добавлено чанков: {result.get('added_chunks', 'N/A')}")
            print(f"📊 Всего чанков в индексе: {result['total_chunks']}")
            print(f"💾 Размер индекса: {result['index_size_mb']:.2f} МБ")
            print(f"⏱️  Время выполнения: {result['execution_time_seconds']:.1f} сек")
        else:
            print(f"❌ Ошибка: {result.get('error', 'Unknown error')}")
        
        print("="*60)
        
        sys.exit(0 if result["success"] else 1)
        
    except KeyboardInterrupt:
        print("\n⚠️  Прервано пользователем")
        sys.exit(130)
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()