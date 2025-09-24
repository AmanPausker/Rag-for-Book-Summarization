import os
import google.generativeai
from dotenv import load_dotenv
import glob 
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFDirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import CharacterTextSplitter
import numpy as np

from langchain_google_genai import GoogleGenerativeAIEmbeddings 
from langchain_google_genai import ChatGoogleGenerativeAI 
from langchain.chains import ConversationalRetrievalChain 
from langchain.memory import ConversationBufferMemory


load_dotenv(override = True)
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
model = "gemini-1.5-flash"
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    task_type="RETRIEVAL_QUERY"
)
db_name =  "vector_db"
if os.path.exists(db_name):
    print(f"Loading existing vectorstores from '{db_name}'.")
    vectorstore = Chroma(persist_directory = db_name,embedding_function = embeddings)
else:
    print(f"Vectorstore '{db_name}' not found.")

collection = vectorstore._collection
print(f"Vectorstore has {collection.count()} documents.")

sample_embedding = collection.get(limit=1, include =["embeddings"])["embeddings"][0]
dimensions = len(sample_embedding)
print(f"The vectors have {dimensions} dimensions.")

result = collection.get(include = ["embeddings","documents","metadatas"])
vectors = np.array(result['embeddings'])
doc_types_list = [metadata['doc_type'] for metadata in result['metadatas']]
llm = ChatGoogleGenerativeAI(temperature = 0.7, model = model)
memory = ConversationBufferMemory(memory_key='chat_history', return_messages = True, input_keys = 'question')
retriever = vectorstore.as_retriever()

conversation_chain = ConversationalRetrievalChain.from_llm(
    llm = llm,
    retriever = retriever,
    memory = memory

)
query = "Please exmplain the key concepts of Blue Ocean Stratergy"
result = conversation_chain.invoke({"question":query, "chat_history":[]})
print(result["answer"])