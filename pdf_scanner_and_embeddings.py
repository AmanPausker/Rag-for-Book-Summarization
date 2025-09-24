import os
import google.generativeai
from dotenv import load_dotenv
import glob 
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFDirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import CharacterTextSplitter
import numpy as np

# Load environment variables from .env file
load_dotenv(override=True)

# Set Google API key from environment variables
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# Base directory containing folders with PDFs
base_path = "to_be_extracted"

# Get all folders inside base_path
all_entries_in_base_path = glob.glob(f"{base_path}/*")
folders = [entry for entry in all_entries_in_base_path if os.path.isdir(entry)]

# Text loader config (for non-PDF if needed later)
text_loader_kwargs = {
    "encoding": "utf-8"
}

documents = []
# Loop through each folder
for folder in folders:
    doc_type = os.path.basename(folder)  # Folder name used as "doc_type" metadata
    
    # Check if folder has at least one PDF
    if any(f.lower().endswith('.pdf') for f in os.listdir(folder)):
        loader = PyPDFDirectoryLoader(folder)  # Load PDFs from folder
    else:
        print(f"skipping folder '{folder}': No pdf file detected.")
        continue

    # Load documents from PDFs
    folder_docs = loader.load()
    if not folder_docs:
        print(f"Warning: No documents were loaded from folder '{folder}' by the pdf loader.")
        
    # Add metadata and collect documents
    for doc in folder_docs:
        doc.metadata["doc_type"] = doc_type
        documents.append(doc)

# Split documents into smaller chunks for embedding
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

# Print number of chunks created
a = len(chunks)
print(a)

# Print all doc_types found in chunks
doc_types = set(chunk.metadata['doc_type'] for chunk in chunks)
print(f"Document types found: {', '.join(doc_types)}")

# Import Google GenAI embeddings and LLM
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Initialize embeddings model (Google’s embedding API)
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    task_type="RETRIEVAL_QUERY"
)

# Create or overwrite a persistent Chroma vector database
db_name = "vector_db"
if os.path.exists(db_name):
    try:
        # Try deleting old collection before creating new one
        Chroma(persist_directory=db_name, embedding_function=embeddings).delete_collection()
    except Exception as e:
        print(f"Could not delete existing Chroma Collection: {e}. Proceeding to overwrite.")

# Create new vectorstore with embedded chunks
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=db_name)
print(f"Vectorstore created with {vectorstore._collection.count()} documents.")

# Access Chroma’s internal collection
collection = vectorstore._collection

# Check embedding dimensions by retrieving one sample vector
sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
dimensions = len(sample_embedding)
print(f"The vectors have {dimensions:,} dimensions.")

# Retrieve embeddings, documents, and metadata for inspection
result = collection.get(include=['embeddings', 'documents', 'metadatas'])
vectors = np.array(result['embeddings'])
documents = result['documents']
doc_types_list = [metadata['doc_type'] for metadata in result['metadatas']]

# Initialize LLM (Google Gemini 1.5 Flash)
MODEL = "gemini-1.5-flash"
llm = ChatGoogleGenerativeAI(temperature=0.7, model=MODEL)

# Memory for holding conversation history
memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)

# Create retriever from vectorstore (for semantic search)
retriever = vectorstore.as_retriever()

# Build Conversational Retrieval Chain (LLM + Retriever + Memory)
conversation_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory
)

# Example query
query = "Please explain the concept of blue ocean strategy."
result = conversation_chain.invoke({"question": query, "chat_history": []})

# Print the model’s answer
print(result["answer"])
