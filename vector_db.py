import chromadb
from chromadb.utils import embedding_functions


class VectorDatabase:
    def __init__(self, persist_directory: str, collection_name: str, embedding_model: str):
        self.embedding_fn = embedding_functions.OllamaEmbeddingFunction(
            model_name=embedding_model
        )
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )

    def count(self) -> int:
        return self.collection.count()

    def add_documents(self, documents: list, metadatas: list, ids: list):
        if documents:
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids,
            )

    def query(self, query_text: str, n_results: int = 2):
        return self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
        )