import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain.chat_models import init_chat_model
from langgraph.graph import START, StateGraph
from langchain_core.documents import Document
from typing_extensions import List, TypedDict
from sqlalchemy import create_engine
from dotenv import load_dotenv
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,  # Ensure logs go to Docker logs
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True
)
logger = logging.getLogger(__name__)

load_dotenv()

class State(TypedDict):
    question: str
    context: List[Document]
    answer: str

def get_llm():
    llm = init_chat_model("gpt-4o-mini", model_provider="openai")
    return llm

def get_embedding_model():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    return embedding_model

def get_vector_store(embeddings):
    db_url = os.getenv("POSTGRES_URL")
    engine = create_engine(db_url)

    vector_store = PGVector(
    embeddings=embeddings,
    collection_name=os.getenv("DB_COLLECTION"),
    connection=engine,
    )
    
    return vector_store

def get_data(dir_path):
    files = os.listdir(dir_path)
    return files

# load and chunk data
def load_data(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    for doc in docs:
        doc.page_content = doc.page_content.replace('\x00', '')

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,       
        chunk_overlap=200,     
        add_start_index=True,  
    )
    
    all_splits = text_splitter.split_documents(docs)
    return all_splits

def store_data(vector_store, all_splits):
    document_ids = vector_store.add_documents(documents=all_splits)
    return document_ids

def prompt(context, query):
    chunks = context.split("\n\n")
    formatted_context = "\n\n---\n\n".join(
        [f"Chunk {i+1}:\n{chunk.strip()}" for i, chunk in enumerate(chunks[:5])]
    )

    return f"""You are a helpful assistant. Use the following context to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{formatted_context}

Question:
{query}

Answer:"""



def query_rewrite(query: str, llm):
    query_rewrite_prompt = f"""Rewrite the following user query into a concise search-friendly statement for semantic search.
Do not add explanations.

User Query:
{query}

Rewritten Query:"""

    response = llm.invoke(query_rewrite_prompt)

    # Handle object or string response
    if hasattr(response, "content"):
        return response.content.strip()
    return str(response).strip()



def retrieve(state: State, vector_store):
    logger.info("retrieve() function called")

    query = state["question"]
    
    # Ensure the query is a plain string
    if hasattr(query, "content"):
        query = query.content

    retrieved_docs = vector_store.similarity_search(query)
    
    logger.info("RETRIEVING FOR: %s", query)
    logger.info("FOUND: %s", [doc.page_content[:100] for doc in retrieved_docs])

    return {"context": retrieved_docs}



def generate(state: State, llm):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    formatted_prompt = prompt(docs_content, state["question"])
    response = llm.invoke(formatted_prompt)

    logger.info(f"FINAL PROMPT:\n{formatted_prompt}")
    logger.info(f"LLM RESPONSE RAW:\n{response}")

    
    return {"answer": response.content}


def query_rewrite_node(state: State, llm):
    rewritten_query = query_rewrite(state["question"], llm)
    return {"question": rewritten_query}

def build_rag_graph(llm, vector_store):
    graph_builder = StateGraph(State)
    
    graph_builder.add_node("rewrite", lambda state: query_rewrite_node(state, llm))
    graph_builder.add_node("retrieve", lambda state: retrieve(state, vector_store))
    graph_builder.add_node("generate", lambda state: generate(state, llm))
    
    graph_builder.set_entry_point("rewrite")
    graph_builder.add_edge("rewrite", "retrieve")
    graph_builder.add_edge("retrieve", "generate")

    return graph_builder.compile()

llm = get_llm()
embeddings = get_embedding_model()
vector_store = get_vector_store(embeddings)
rag_graph = build_rag_graph(llm, vector_store)







