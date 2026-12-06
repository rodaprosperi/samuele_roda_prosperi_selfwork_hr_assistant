import os
import chromadb
from chromadb.utils import embedding_functions
import chainlit as cl
import ollama


def load_documents(documents_dir: str = "resumes"):
    documents = []
    metadatas = []
    ids = []
    doc_id = 0

    for filename in sorted(os.listdir(documents_dir)):
        if filename.endswith(".txt"):
            filepath = os.path.join(documents_dir, filename)
            with open(filepath, "r", encoding="utf-8") as file:
                content = file.read()
                lines = [line.strip() for line in content.splitlines() if line.strip()]
                header_info = " | ".join(lines[:6])
                chunks = content.replace("\n", ".").split("### ")
                for chunk in chunks:
                    if chunk.strip():
                        documents.append(chunk.strip())
                        metadatas.append({"source": filename, "info": header_info})
                        ids.append(str(doc_id))
                        doc_id += 1

    return documents, metadatas, ids


ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    model_name="nomic-embed-text"
)

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="CVs",
    embedding_function=ollama_ef,
)

if collection.count() == 0:
    docs, metas, doc_ids = load_documents("resumes")
    collection.add(documents=docs, metadatas=metas, ids=doc_ids)


@cl.on_chat_start
def on_chat_start():
    cl.user_session.set(
        "messages",
        [
            {
                "role": "system",
                "content": (
                    "Sei un assistente HR specializzato nella selezione del personale. "
                    "Rispondi in modo chiaro, professionale e sintetico basandoti esclusivamente "
                    "sul contesto fornito."
                ),
            }
        ],
    )


@cl.on_message
async def handle_message(message: cl.Message):
    messages = cl.user_session.get("messages", [])

    results = collection.query(query_texts=[message.content], n_results=1)
    best_doc = results["documents"][0][0]
    best_meta = results["metadatas"][0][0]

    prompt = (
        f"Contesto recuperato dal file {best_meta['source']}:\n"
        f"{best_doc}\n\n"
        f"Dati del candidato: {best_meta['info']}\n\n"
        f"Domanda dell'utente: {message.content}\n"
        "Individua il candidato più adatto argomentando in base al contesto e riporta "
        "nome, email e numero di telefono a fine risposta. Se il contesto non è pertinente, "
        "dichiaralo chiaramente senza inventare informazioni."
    )

    messages.append({"role": "user", "content": prompt})

    response_message = cl.Message(content="")
    await response_message.send()

    stream = ollama.chat(model="llama3.2", messages=messages, stream=True)
    for chunk in stream:
        await response_message.stream_token(chunk["message"]["content"])

    messages.append({"role": "assistant", "content": response_message.content})
    await response_message.update()
    cl.user_session.set("messages", messages)