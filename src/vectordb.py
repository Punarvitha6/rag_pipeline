import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from config import OPENAI_API_KEY, EMBEDDING_MODEL

class VectorDBManager:
    def __init__(self, index_folder="vector_index"):
        self.index_folder = index_folder
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=OPENAI_API_KEY, 
            model=EMBEDDING_MODEL
        )

    def create_and_save_index(self, chunks):
        """Creates FAISS index and saves to local folder"""
        print(f"--- Creating Vector Store in {self.index_folder} ---")
        vectorstore = FAISS.from_texts(chunks, self.embeddings)
        vectorstore.save_local(self.index_folder)
        return vectorstore

    def load_index(self):
        """Loads FAISS index from local folder"""
        if not os.path.exists(os.path.join(self.index_folder, "index.faiss")):
            return None
        return FAISS.load_local(
            self.index_folder, 
            self.embeddings, 
            allow_dangerous_deserialization=True
        )