import os


class DocumentProcessor:
    def __init__(self, documents_dir: str, context_lines: int = 10):
        self.documents_dir = documents_dir
        self.context_lines = context_lines

    def process_documents(self):
        documents = []
        metadatas = []
        ids = []
        doc_id = 0

        if not os.path.exists(self.documents_dir):
            return documents, metadatas, ids

        for filename in sorted(os.listdir(self.documents_dir)):
            if not filename.endswith(".txt"):
                continue

            filepath = os.path.join(self.documents_dir, filename)
            with open(filepath, "r", encoding="utf-8") as file:
                raw_text = file.read()

            non_empty_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            header_context = "\n".join(non_empty_lines[: self.context_lines])

            chunks = raw_text.split("### ")
            for chunk in chunks:
                cleaned = chunk.strip()
                if cleaned:
                    documents.append(cleaned)
                    metadatas.append(
                        {
                            "source": filename,
                            "info": header_context,
                        }
                    )
                    ids.append(str(doc_id))
                    doc_id += 1

        return documents, metadatas, ids