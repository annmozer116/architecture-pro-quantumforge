import os
# import json
# import argparse
from pathlib import Path
from typing import List, Dict, Any
import hashlib
from datetime import datetime
import shutil
import time

from langchain_community.document_loaders import TextLoader
# from pprint import pprint
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

SCRIPT_DIR = Path(__file__).parent  # Директория где лежит скрипт
DATA_DIR = SCRIPT_DIR.parent / 'Task2' / 'knowledge_base' 

DB_DIR = SCRIPT_DIR.parent / 'chroma-db' 
CACHE_DIR = SCRIPT_DIR.parent / 'cache' 

CHUNK_SIZE = 300
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'

# # all-mpnet-base-v2 плох для русского и коротких запросов
# DB_EMBEDDING_MAPPER = [
#     {
#         "EMBEDDING_MODEL": 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
#         "DB_DIR": DB_DIR+"paraphrase-multilingual-mpnet-base-v2"
#     },
#     {
#         "EMBEDDING_MODEL": 'intfloat/multilingual-e5-large',
#         "DB_DIR": DB_DIR+"multilingual-e5-large"
#     },
#     {
#         "EMBEDDING_MODEL": 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
#         "DB_DIR": DB_DIR+"paraphrase-multilingual-MiniLM-L12-v2"
#     }
# ]

def chunking(document, chunk_size=700,chunk_overlap = 200) -> Any:

    text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                add_start_index=True,
                separators=[" "]
            )
    chunks = text_splitter.split_documents([document])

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

def load_file(file_path:str) -> List[Any]:
    start_time = time.time()
    try:
        loader  = TextLoader(file_path)
        documents  = loader.load() #получили обьект типа Document
    except:
        raise ImportError(f'Не удалось загрузить файл:{file_path}')
    end_time = time.time()
    elapsed_time = end_time - start_time
    return documents

def save_to_vectors(embeddings:HuggingFaceEmbeddings, chunks:list[Any], persist_directory = DB_DIR ):
    #Clear out the database first.
    if os.path.exists(persist_directory):
       print('Clearing path...')
       shutil.rmtree(persist_directory)

    print("📍 Started saving to db...")
    start_time = time.time()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_directory),
        collection_name="quantumforge_knowledge_base"
    )
    #vector_store.persist()
    end_time = time.time()
    elapsed_time = end_time - start_time
    collection_cnt = vector_store._collection.count()
    print(f'Сохранено! Объем коллекции quantumforge_knowledge_base: {collection_cnt}')
    print(f"""📍 Используемые параметры: 
        CHUNK_SIZE={CHUNK_SIZE}, \n
        CHUNK_OVERLAP={CHUNK_OVERLAP} \n
        EMBEDDING_MODEL = {EMBEDDING_MODEL} \n
        """)
    print(f"🕒 Время создания векторной БД: {elapsed_time:.2f} секунд")
    print(f"   ({elapsed_time/60:.2f} минут)")
    return vector_store     

def main():

    documents = []
    # пробегаемся по всем файлам в папке
    all_chunks = []

    if DATA_DIR.exists():
        files = list(DATA_DIR.rglob('*.txt'))
        print(f"Файлов: {len(files)}")
    else:
        return
    
    for file_path in files:

        print(f'Started loading {file_path}')
        documents = load_file(str(file_path))

        for document in documents:
            # приправим лишней метой, вдруг нужны будут только свежие файлы
            document.metadata.update({
                'source_path': str(file_path),
                'file_name': file_path.name,
                'file_extension': file_path.suffix,
                'file_size': os.path.getsize(file_path),
                'last_modified': datetime.fromtimestamp(
                    os.path.getmtime(file_path)).isoformat()
                    })
            # бьем на чанки
            chunks = chunking(document, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
            all_chunks.extend(chunks)

    print(f'Loaded: {len(all_chunks)} chunks, first chunk len: {len(all_chunks[0].page_content)}')
    
    print('Loading embeddings...')
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={
            'normalize_embeddings': True
            },
        cache_folder=str(CACHE_DIR)
    )
    print('Embeddings loaded')

    vectordb = save_to_vectors(embeddings=embeddings, chunks=all_chunks)

if __name__ == "__main__":
    main()