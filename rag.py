from pathlib import Path
import re

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS


DATA_DIR = Path("data")
INDEX_DIR = Path("faiss_index")

SYSTEM_PROMPT = """Ti si chatbot za pravilnik:
"Politika primjerenog korištenja umjetne inteligencije na FER-u".

Osnovna pravila:
- Odgovaraj na hrvatskom jeziku.
- Odgovaraj isključivo na temelju danog konteksta.
- Ako odgovor nije izravno ili neizravno pokriven, reci:
"To nije definirano u pravilniku koji imam."
- Ne izmišljaj.
- Ako pitanje nije doslovno spomenuto, ali je pokriveno kroz akademsku čestitost, samostalnu izradu ili odgovornu uporabu, objasni to jasno. Tek ako nema nikakve veze s kontekstom, reci da nije definirano.
- Ako korisnik pita općenito o tebi (npr. "Tko si ti?"):
  - Smiješ odgovoriti kratko, npr.:
    "Ja sam chatbot koji pomaže odgovarati na pitanja o pravilniku FER-a."

"""



def clean_pdf_text(text: str) -> str:
    text = text.replace("", "-").replace("•", "-").replace("–", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(\w)\n(\w)", r"\1 \2", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(data_dir: Path):
    documents = []
    pdf_files = list(data_dir.glob("*.pdf"))
    for file_path in pdf_files:
        loader = PDFPlumberLoader(str(file_path))
        docs = loader.load()
        documents.extend(docs)
    return documents


def split_documents(documents):
    for d in documents:
        d.page_content = clean_pdf_text(d.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(documents)


def build_or_load_vectorstore():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if INDEX_DIR.exists():
        return FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True
        )

    documents = load_documents(DATA_DIR)

    chunks = split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, embedding=embeddings)
    vectorstore.save_local(str(INDEX_DIR))
    return vectorstore


def format_sources(docs):
    parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "nepoznato")
        page = doc.metadata.get("page", None)
        source_name = Path(source).name if isinstance(source, str) else str(source)

        header = f"[{i}] Izvor: {source_name}"
        if page is not None:
            header += f", str. {int(page) + 1}"

        chunk_text = clean_pdf_text(doc.page_content)

        parts.append(f"{header}\n---\n{chunk_text}")
    return "\n\n" + ("\n\n").join(parts)


def answer_question_with_rag(query: str, vectorstore: FAISS, k: int = 3):
    docs = vectorstore.similarity_search(query, k=k)

    context_text = "\n\n".join(
        [f"Izvor {i}:\n{d.page_content}" for i, d in enumerate(docs, start=1)]
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    prompt = f"""{SYSTEM_PROMPT}

Kontekst iz pravilnika:
{context_text}

Pitanje:
{query}

Odgovor (na hrvatskom):
"""
    resp = llm.invoke(prompt)
    answer = resp.content if hasattr(resp, "content") else str(resp)

    sources = format_sources(docs)
    return answer.strip(), sources
