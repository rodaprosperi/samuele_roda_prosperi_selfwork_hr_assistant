import chainlit as cl
from config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    CONTEXT_LINES,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
    LLM_MODEL,
    N_RESULTS,
)
from document_processor import DocumentProcessor
from utils import create_prompt, get_system_prompt, stream_chat_response
from vector_db import VectorDatabase

vector_db = VectorDatabase(
    persist_directory=CHROMA_DB_DIR,
    collection_name=COLLECTION_NAME,
    embedding_model=EMBEDDING_MODEL,
)

if vector_db.count() == 0:
    processor = DocumentProcessor(
        documents_dir=DOCUMENTS_DIR,
        context_lines=CONTEXT_LINES,
    )
    docs, metas, ids = processor.process_documents()
    vector_db.add_documents(documents=docs, metadatas=metas, ids=ids)


@cl.on_chat_start
def on_chat_start():
    cl.user_session.set(
        "messages",
        [{"role": "system", "content": get_system_prompt()}],
    )


@cl.on_message
async def handle_message(message: cl.Message):
    messages = cl.user_session.get("messages", [])

    results = vector_db.query(query_text=message.content, n_results=N_RESULTS)
    augmented_prompt = create_prompt(message.content, results)

    conversation = messages + [{"role": "user", "content": augmented_prompt}]

    response_message = cl.Message(content="")
    await response_message.send()

    try:
        stream = stream_chat_response(model=LLM_MODEL, messages=conversation)
        for chunk in stream:
            await response_message.stream_token(chunk["message"]["content"])

        messages.append({"role": "user", "content": message.content})
        messages.append({"role": "assistant", "content": response_message.content})
        await response_message.update()
        cl.user_session.set("messages", messages)
    except Exception as exc:
        await cl.Message(content=f"Errore durante la generazione della risposta: {exc}").send()