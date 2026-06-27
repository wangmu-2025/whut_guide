# tools/local_retriever.py
import jieba
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class LocalTfidfRetriever:
    def __init__(self, vectorizer, tfidf_matrix, chunks):
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.chunks = chunks

    def get_relevant_documents(self, query: str):
        # 对查询分词并用空格连接
        query_tokens = list(jieba.cut(query))
        query_str = " ".join(query_tokens)
        query_vec = self.vectorizer.transform([query_str])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:2]
        docs = []
        for idx in top_indices:
            if similarities[idx] > 0.1:
                docs.append({"content": self.chunks[idx], "score": float(similarities[idx])})
        return docs

def load_local_retriever():
    with open("whut_tfidf/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("whut_tfidf/matrix.pkl", "rb") as f:
        matrix = pickle.load(f)
    with open("whut_tfidf/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return LocalTfidfRetriever(vectorizer, matrix, chunks)