from langchain_huggingface.embeddings import HuggingFaceEmbeddings
import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
import requests
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent  # Директория где лежит скрипт

VECTOR_STORE_PATH = SCRIPT_DIR.parent / 'chroma-db' 
CACHE_DIR = SCRIPT_DIR.parent / 'cache' 

CHUNK_SIZE = 700
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'

TEST_QUERIES = [
    "Кто такой Иван Попов",
    "Иван Попов и Аглая",
    "Кто лучший друг Ивана Попова",
    "Кто директор академии",
    "Кто директор школы"
]

TEST_QUERY = TEST_QUERIES[0]
COLLECTION_NAME = "quantumforge_knowledge_base"
SEARCHING_SIZE = 3


def vector_search(vector_store, query=TEST_QUERY):
    print(f'📍 Вопрос: {query}\n')
    results = vector_store.similarity_search_with_relevance_scores(query, k=SEARCHING_SIZE)

    context_text = "\n\n---\n\n".join(["Текст: " + str({doc.page_content}) + " (" + str({doc.metadata.get('source')}) + ")" + ", score=" + str(_score)  for doc, _score in results])

    formatted_response = f"✅ Ответ: {context_text}\n"
    print(formatted_response)

def main():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={
            'normalize_embeddings': True,
            },
        cache_folder=str(CACHE_DIR)
    )   

    vector_store = Chroma(
        persist_directory=str(VECTOR_STORE_PATH),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    collection_count = vector_store._collection.count()
    print(f"Векторная БД загружена, документов: {collection_count}")

    while True:
        print("❓ Вы спрашиваете: \n")
        query = input()

        if query == '/exit':
            print("Хватит на сегодня...")
            break

        print("💭 Ищем....\n")
        vector_search(query=query, vector_store=vector_store)

if __name__ == '__main__':
    main()
