import ollama


def get_system_prompt() -> str:
    return (
        "Sei un assistente HR esperto, cortese e preciso, specializzato nella ricerca e selezione "
        "di profili professionali. Rispondi alle richieste del recruiter basandoti esclusivamente sui "
        "curriculum recuperati nel contesto. Se nessun profilo corrisponde ai requisiti richiesti, "
        "indicalo esplicitamente senza inventare informazioni."
    )


def create_prompt(user_question: str, query_results: dict) -> str:
    documents = query_results.get("documents", [[]])[0]
    metadatas = query_results.get("metadatas", [[]])[0]

    if not documents:
        return (
            f"Domanda dell'utente: {user_question}\n"
            "Nessun documento pertinente è stato trovato nell'archivio."
        )

    context_blocks = []
    for idx, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        block = (
            f"--- RISULTATO {idx} (File: {meta.get('source', 'N/D')}) ---\n"
            f"Intestazione e contatti candidato:\n{meta.get('info', '')}\n\n"
            f"Sezione rilevante del CV:\n{doc}"
        )
        context_blocks.append(block)

    full_context = "\n\n".join(context_blocks)

    return (
        f"CONTESTO RECUPERATO:\n{full_context}\n\n"
        f"RICHIESTA DEL RECRUITER: {user_question}\n\n"
        "Istruzioni per la risposta:\n"
        "1. Indica chiaramente all'inizio il nome del candidato più adatto e il ruolo ricoperto.\n"
        "2. Argomenta la scelta citando competenze, certificazioni ed esperienze presenti nel contesto.\n"
        "3. Riporta alla fine i recapiti completi del candidato (email, telefono, eventuale LinkedIn/GitHub).\n"
        "4. Se i profili recuperati non soddisfano i requisiti richiesti, dichiaralo apertamente."
    )


def stream_chat_response(model: str, messages: list):
    return ollama.chat(model=model, messages=messages, stream=True)