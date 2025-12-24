# import os

# from llama_index.core import Settings
# from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
# from llama_index.vector_stores.chroma import ChromaVectorStore
# from llama_index.core.node_parser import SimpleNodeParser
# from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# import chromadb
# import nltk
# nltk.download("punkt_tab")
# nltk.download("stopwords")
# docs_dir_path = ""
# vector_db_path = ""
# collection_name="documents_collection"
# # define embedding function
# embed_model = HuggingFaceEmbedding()
# # directory loader
# loader = SimpleDirectoryReader(input_dir=docs_dir_path)
# # load the documents
# documents = loader.load_data()
# # Define persistent DB location
# db = chromadb.PersistentClient(path=vector_db_path)
# # Create or retrieve the vector collection
# chroma_collection = db.get_or_create_collection(name=collection_name)
# # Create parser with chunking strategy
# parser = SimpleNodeParser.from_defaults(chunk_size=1024, chunk_overlap=50)
# # Convert documents to chunks (nodes)
# nodes = parser.get_nodes_from_documents(documents)
# # Create vector store
# vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
# # Create storage context
# storage_context = StorageContext.from_defaults(vector_store=vector_store)
# # Create the vector store index
# index = VectorStoreIndex(
#     nodes, 
#     storage_context=storage_context, 
#     vector_store=vector_store, 
#     embed_model=embed_model
# )
# print("vector database created")


#here we're giving our local data or documents to chroma db which we're using from 
# vector and we're converting the text into number format by using embedding from huggingface
#  and later we're parsing the documents using simplenodeparser
#into smaller chunks and storing them in vector store index.no llm is running here
#just giving documents to db


from llama_index.core import VectorStoreIndex,SimpleDirectoryReader,StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb
import nltk
nltk.download("punkt_tab")
nltk.download("stopwords")

#setting up configuration
docs_dir_path = "" 
vector_db_path = "" 
collectio_name = "document collection"

#load the embedding model
embedding = HuggingFaceEmbedding()

#directory loader
loader = SimpleDirectoryReader(input_dir = docs_dir_path)
#load the documents from the directory
documents = loader.load_data()
#create persistent client which means the vector db will be stored on disk
db = chroma.db.persistentclient(path = vector_db_path)

#creating a collection where the user data will be stored
chroma_collection = db.get_or_create_collection(name=collection_name)

#now we need to parse the documents into smaller nodes or chunks
parser = SimpleNodeParser.from defaults(
    chunk_size =  1024,
    chunk_overlap = 50
)
nodes = parser.get_nodes_from_documents(documents)

#creating vector store
vector_store = ChromaVectorStore(chroma_collection = chroma_collection)
#creating storage context where the vector store is stored
StorageContext = StorageContext.from_defaults(
    vector_store = vector_store    
)
#finally we're creating the vector stor index
index = VectorStoreIndex(
    nodes,
    storage_context = storage_context,
    vector_store = vector_store,
    embed_model = embedding

)
print()
