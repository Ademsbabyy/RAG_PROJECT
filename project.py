def build_my_rag_pipeline():
  
    from dotenv import load_dotenv
    from PyPDF2 import PdfReader

    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from langchain_community.vectorstores import Chroma
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_core.runnables import RunnableParallel, RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables.history import RunnableWithMessageHistory
    from langchain_core.chat_history import InMemoryChatMessageHistory

    load_dotenv()
    api_key = os.getenv("api_key")

    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")

    print("✅ API key loaded")

    pdf_path = "/Users/mac/Desktop/RAG/Akinrinde_Ademola_RAG_Profile.pdf"
    reader = PdfReader(pdf_path)

    documents = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            documents.append(Document(page_content=text))

    print(f"Loaded {len(documents)} pages as Document objects")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=15,
        length_function=len
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} pages into {len(chunks)} chunks")

    embeddings = OpenAIEmbeddings(openai_api_key=api_key)

    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        collection_name="my_rag_collection",
        persist_directory="./chroma_db"
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    print("✅ Vector store & retriever created")

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0,
        openai_api_key=api_key
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful assistant. Answer using ONLY the provided context. "
            "If the answer is not in the context, say I don't have enough information to answer this question."
        ),
        ("human", "{question}\n\nContext:\n{context}")
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        RunnableParallel(
            context=retriever | format_docs,
            question=RunnablePassthrough()
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    print("✅ RAG chain created")

    chat_store = {}

    def get_session_history(session_id: str):
        if session_id not in chat_store:
            chat_store[session_id] = InMemoryChatMessageHistory()
        return chat_store[session_id]

    conv_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Answer using the context provided."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Context: {context}\n\nQuestion: {question}")
    ])

    conv_chain_base = (
        RunnableParallel(
            context=lambda x: format_docs(retriever.invoke(x["question"])),
            question=lambda x: x["question"],
            chat_history=lambda x: x.get("chat_history", [])
        )
        | conv_prompt
        | llm
        | StrOutputParser()
    )

    conv_chain = RunnableWithMessageHistory(
        conv_chain_base,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history"
    )

    print("✅ Conversational chain created")

    return {
        "rag_chain": rag_chain,
        "conv_chain": conv_chain,
        "retriever": retriever,
        "vectorstore": vectorstore
    }









rag = build_my_rag_pipeline()

response = rag["conv_chain"].invoke(
    {"question": "Which primary school did Ademola attend?"},
    config={"configurable": {"session_id": "session1"}}
)

print(response)
