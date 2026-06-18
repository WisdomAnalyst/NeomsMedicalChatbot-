from src.helper import load_pdf_file, text_split, download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os

load_dotenv()

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

extracted_data = load_pdf_file(data_path="data/")
text_chunks = text_split(extracted_data)
embeddings = download_hugging_face_embeddings()

print(f"Loaded {len(text_chunks)} text chunks. Uploading to Pinecone...")

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name="medibot",
    embedding=embeddings,
)

print("Index created and documents stored successfully.")
