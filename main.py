from fastapi import FastAPI
from pydantic import BaseModel


from project import build_my_rag_pipeline

app = FastAPI(
    title="Ademola RAG API",
    description="RAG system built from personal PDF profile",
    version="1.0.0"
)

rag = build_my_rag_pipeline()
conv_chain = rag["conv_chain"]


class QueryRequest(BaseModel):
    question: str
    session_id: str

@app.get("/")
def health_check():
    return {"status": "RAG API is running"}

@app.post("/chat")
def chat_rag(request: QueryRequest):
    response = conv_chain.invoke(
        {"question": request.question},
        config={"configurable": {"session_id": request.session_id}}
    )

    return {
        "question": request.question,
        "answer": response,
        "session_id": request.session_id
    }
