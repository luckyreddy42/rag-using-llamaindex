import os

from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core import Settings
import chromadb
# Set API key
os.environ["GROQ_API_KEY"] = ""
# Set LLM and embedding
Settings.llm = Groq(model="llama-3.1-8b-instant")
embed_model = HuggingFaceEmbedding()
# configuration
vector_db_path = ""
collection_name="documents_collection"
# Load Chroma collection
db = chromadb.PersistentClient(path=vector_db_path)
chroma_collection = db.get_or_create_collection(collection_name)
#connect to the vector store
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
# Load index from Chroma
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    storage_context=storage_context,
    embed_model=embed_model
)
# Create the query engine again
query_engine = index.as_query_engine(similarity_top_k=3)
# Ask your question
response = query_engine.query("What does the document say about adaptive radiation?")
print(response.response)