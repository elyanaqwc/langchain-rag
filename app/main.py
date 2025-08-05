from contextlib import asynccontextmanager
import os 
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from .rag_pipeline import rag_graph, get_data, store_data, load_data, vector_store
from dotenv import load_dotenv
import concurrent.futures
from concurrent.futures import TimeoutError


class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

def load_wrapper(file_path):
    return load_data(file_path)

def safe_load_data(file_path, timeout=20):
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
        future = executor.submit(load_wrapper, file_path)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            print(f"[TIMEOUT] Skipping file (took too long): {file_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load {file_path}: {e}")
    return []

def process_and_store_documents(data_folder="data", file_ext="pdf", timeout=20):
    load_dotenv()
    print("Starting document processing...")
    all_splits = []
    files = get_data(data_folder)
    print(f"Found {len(files)} files")
    for file in files:
        if file.endswith(file_ext):
            path = os.path.join(data_folder, file)
            print(f"Loading data from {file}")
            chunks = safe_load_data(path, timeout=timeout)
            print(f"Got {len(chunks)} chunks from {file}")
            all_splits.extend(chunks)
    print(f"Total chunks to store: {len(all_splits)}")
    store_data(vector_store, chunks)
    print("Data stored to vector_store.")

'''
@asynccontextmanager
async def lifespan(app: FastAPI):
    print(">>> Lifespan startup running...")
    process_and_store_documents()
    print(">>> Done processing documents.")
    yield


app = FastAPI(lifespan=lifespan)
'''

app = FastAPI()

@app.get('/', tags=["General"])
def root():
    return RedirectResponse('/docs')

@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    result = rag_graph.invoke({"question": request.question})
    return {"answer": result["answer"]}