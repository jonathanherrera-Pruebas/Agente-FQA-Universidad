from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from llm import llm


def crear_agente():

    loader = TextLoader("documentos/faq.txt", encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    documentos = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    vectorstore = Chroma.from_documents(
        documents=documentos,
        embedding=embeddings,
        persist_directory="chroma_db",
    )

    retriever = vectorstore.as_retriever()

    prompt = ChatPromptTemplate.from_template(
        """
Eres un asistente de una universidad.

Responde únicamente utilizando la información proporcionada en el contexto.

Si la respuesta no existe en el contexto responde:
"No encontré información sobre esa pregunta."

Contexto:
{context}

Pregunta:
{input}
"""
    )

    question_answer_chain = create_stuff_documents_chain(
        llm,
        prompt,
    )

    rag_chain = create_retrieval_chain(
        retriever,
        question_answer_chain,
    )

    return rag_chain