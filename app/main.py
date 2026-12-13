import io
import os
import csv
import re

from docx import Document as DocxDocument
from dotenv import load_dotenv
from google import genai
from fastapi import FastAPI, File, HTTPException, UploadFile
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.database import engine
from app.models import Chunk, Document

load_dotenv()

app = FastAPI(
    title="ContextIQ",
    description="Enterprise AI Knowledge Assistant",
    version="1.0.0",
)

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def chunk_text(text: str, size: int = 500, overlap: int = 100):
    text = text.strip()
    if not text:
        return []

    units = []
    for part in re.split(r"\n\s*\n|(?<=[.!?])\s+|\n", text):
        part = part.strip()
        while len(part) > size:
            cut = part.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            units.append(part[:cut])
            part = part[cut:].strip()
        if part:
            units.append(part)

    chunks, current = [], ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)
            tail = current[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = f"{tail}\n{unit}"
        else:
            current = f"{current}\n{unit}" if current else unit
    if current:
        chunks.append(current)
    return chunks


def index_document(session: Session, doc: Document) -> int:
    session.execute(delete(Chunk).where(Chunk.document_id == doc.id))
    pieces = chunk_text(doc.content or "")
    if not pieces:
        session.commit()
        return 0
    vectors = get_model().encode(pieces, normalize_embeddings=True)
    for i, (piece, vec) in enumerate(zip(pieces, vectors)):
        session.add(
            Chunk(
                document_id=doc.id,
                chunk_index=i,
                content=piece,
                embedding=vec.tolist(),
            )
        )
    session.commit()
    return len(pieces)


@app.get("/")
def home():
    return {"message": "Welcome to ContextIQ!", "status": "running"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "project": "ContextIQ"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    data = await file.read()
    name = file.filename or "unknown"
    lower = name.lower()

    if lower.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            raise HTTPException(400, "Could not read this PDF")
        meta = {"type": "pdf", "pages": len(reader.pages)}
    elif lower.endswith(".docx"):
        try:
            d = DocxDocument(io.BytesIO(data))
        except Exception:
            raise HTTPException(400, "Could not read this DOCX")
        lines = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                lines.append(" | ".join(c.text.strip() for c in row.cells))
        text = "\n".join(lines)
        meta = {"type": "docx"}
    elif lower.endswith(".csv"):
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8", errors="ignore"))))
        text = "\n".join(
            " | ".join(f"{k}: {v}" for k, v in row.items()) for row in rows
        )
        meta = {"type": "csv", "rows": len(rows)}
    elif lower.endswith((".txt", ".md")):
        text = data.decode("utf-8", errors="ignore")
        meta = {"type": "text"}
    else:
        raise HTTPException(400, "Supported files: PDF, DOCX, CSV, TXT, MD")
    with Session(engine) as session:
        doc = Document(filename=name, content=text, doc_metadata=meta)
        session.add(doc)
        session.commit()
        session.refresh(doc)
        n_chunks = index_document(session, doc)
        return {
            "id": doc.id,
            "filename": doc.filename,
            "characters": len(text),
            "chunks": n_chunks,
        }


@app.post("/reindex/{doc_id}")
def reindex(doc_id: int):
    with Session(engine) as session:
        doc = session.get(Document, doc_id)
        if not doc:
            raise HTTPException(404, "Document not found")
        return {"id": doc.id, "chunks": index_document(session, doc)}


@app.get("/documents")
def list_documents():
    with Session(engine) as session:
        docs = session.scalars(select(Document).order_by(Document.id)).all()
        return [
            {
                "id": d.id,
                "filename": d.filename,
                "characters": len(d.content or ""),
                "metadata": d.doc_metadata,
                "created_at": d.created_at,
            }
            for d in docs
        ]


@app.get("/search")
def search(q: str, k: int = 5):
    qvec = get_model().encode(q, normalize_embeddings=True).tolist()
    distance = Chunk.embedding.cosine_distance(qvec)
    with Session(engine) as session:
        rows = session.execute(
            select(Chunk, Document.filename, distance.label("distance"))
            .join(Document, Document.id == Chunk.document_id)
            .order_by(distance)
            .limit(k)
        ).all()
        return [
            {
                "document": filename,
                "chunk_index": chunk.chunk_index,
                "distance": round(float(dist), 4),
                "content": chunk.content,
            }
            for chunk, filename, dist in rows
        ]

@app.get("/ask")
def ask(q: str, k: int = 4):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(500, "GEMINI_API_KEY is missing in .env")

    qvec = get_model().encode(q, normalize_embeddings=True).tolist()
    distance = Chunk.embedding.cosine_distance(qvec)
    with Session(engine) as session:
        rows = session.execute(
            select(Chunk, Document.filename, distance.label("distance"))
            .join(Document, Document.id == Chunk.document_id)
            .order_by(distance)
            .limit(k)
        ).all()
        sources = [
            {
                "document": filename,
                "chunk_index": chunk.chunk_index,
                "distance": round(float(dist), 4),
                "content": chunk.content,
            }
            for chunk, filename, dist in rows
        ]

    if not sources:
        return {"answer": "No documents have been indexed yet.", "sources": []}

    context = "\n\n".join(
        f"[{i + 1}] ({s['document']}, chunk {s['chunk_index']})\n{s['content']}"
        for i, s in enumerate(sources)
    )
    prompt = (
        "You are ContextIQ, an enterprise knowledge assistant. "
        "Answer the question using ONLY the context below. "
        "Cite the sources you used like [1] or [2]. "
        "If the context does not contain the answer, say you could not find it "
        "in the uploaded documents.\n\n"
        f"Context:\n{context}\n\nQuestion: {q}\n\nAnswer:"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )
    except Exception as e:
        raise HTTPException(502, f"LLM call failed: {e}")

    return {"answer": response.text, "sources": sources}

@app.post("/reindex-all")
def reindex_all():
    with Session(engine) as session:
        docs = session.scalars(select(Document)).all()
        return [{"id": d.id, "chunks": index_document(session, d)} for d in docs]


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int):
    with Session(engine) as session:
        doc = session.get(Document, doc_id)
        if not doc:
            raise HTTPException(404, "Document not found")
        session.execute(delete(Chunk).where(Chunk.document_id == doc_id))
        session.delete(doc)
        session.commit()
        return {"deleted": doc_id}