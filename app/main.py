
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
from sqlalchemy import delete, select, func
from sqlalchemy.orm import Session

from app.database import engine
from app.models import Chunk, Document


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

app = FastAPI(
    title="ContextIQ",
    description="Agentic Enterprise Knowledge Assistant",
    version="1.0.0",
)

_model = None
_reranker = None


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------

def get_model():
    global _model

    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")

    return _model


def get_reranker():
    global _reranker

    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    return _reranker


# --------------------------------------------------
# QUERY REWRITING
# --------------------------------------------------

def rewrite_query(q: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            500,
            "GEMINI_API_KEY is missing in .env"
        )

    prompt = (
        "You are a query rewriting assistant for an enterprise RAG system. "
        "Rewrite the user's question into a clear, specific search query "
        "that improves document retrieval. "
        "Preserve the original meaning and important entities. "
        "Do not answer the question. "
        "Do not invent facts or assumptions. "
        "Return only the rewritten search query.\n\n"
        f"Original question: {q}"
    )

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )

        rewritten = (response.text or "").strip()

        return rewritten if rewritten else q

    except Exception:
        # Continue retrieval using the original question
        return q


# --------------------------------------------------
# DOCUMENT CHUNKING
# --------------------------------------------------

def chunk_text(
    text: str,
    size: int = 500,
    overlap: int = 100
):
    text = text.strip()

    if not text:
        return []

    units = []

    for part in re.split(
        r"\n\s*\n|(?<=[.!?])\s+|\n",
        text
    ):
        part = part.strip()

        while len(part) > size:
            cut = part.rfind(" ", 0, size)
            cut = cut if cut > 0 else size

            units.append(part[:cut])
            part = part[cut:].strip()

        if part:
            units.append(part)

    chunks = []
    current = ""

    for unit in units:
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)

            tail = current[-overlap:]
            tail = (
                tail[tail.find(" ") + 1:]
                if " " in tail
                else tail
            )

            current = f"{tail}\n{unit}"

        else:
            current = (
                f"{current}\n{unit}"
                if current
                else unit
            )

    if current:
        chunks.append(current)

    return chunks


# --------------------------------------------------
# DOCUMENT INDEXING
# --------------------------------------------------

def index_document(session: Session, doc: Document) -> int:

    session.execute(
        delete(Chunk).where(
            Chunk.document_id == doc.id
        )
    )

    pieces = chunk_text(doc.content or "")

    if not pieces:
        session.commit()
        return 0

    vectors = get_model().encode(
        pieces,
        normalize_embeddings=True
    )

    for i, (piece, vec) in enumerate(
        zip(pieces, vectors)
    ):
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


# --------------------------------------------------
# BASIC ENDPOINTS
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to ContextIQ!",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "ContextIQ"
    }


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...)
):

    data = await file.read()

    name = file.filename or "unknown"
    lower = name.lower()

    # PDF extraction
    if lower.endswith(".pdf"):

        try:
            reader = PdfReader(
                io.BytesIO(data)
            )

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        except Exception:
            raise HTTPException(
                400,
                "Could not read this PDF"
            )

        meta = {
            "type": "pdf",
            "pages": len(reader.pages)
        }

    # DOCX extraction
    elif lower.endswith(".docx"):

        try:
            d = DocxDocument(
                io.BytesIO(data)
            )

        except Exception:
            raise HTTPException(
                400,
                "Could not read this DOCX"
            )

        lines = [
            p.text
            for p in d.paragraphs
            if p.text.strip()
        ]

        for table in d.tables:
            for row in table.rows:
                lines.append(
                    " | ".join(
                        c.text.strip()
                        for c in row.cells
                    )
                )

        text = "\n".join(lines)

        meta = {
            "type": "docx"
        }

    # CSV extraction
    elif lower.endswith(".csv"):

        rows = list(
            csv.DictReader(
                io.StringIO(
                    data.decode(
                        "utf-8",
                        errors="ignore"
                    )
                )
            )
        )

        text = "\n".join(
            " | ".join(
                f"{k}: {v}"
                for k, v in row.items()
            )
            for row in rows
        )

        meta = {
            "type": "csv",
            "rows": len(rows)
        }

    # TXT and Markdown extraction
    elif lower.endswith((".txt", ".md")):

        text = data.decode(
            "utf-8",
            errors="ignore"
        )

        meta = {
            "type": "text"
        }

    else:
        raise HTTPException(
            400,
            "Supported files: PDF, DOCX, CSV, TXT, MD"
        )

    if not text.strip():
        raise HTTPException(
            400,
            "The uploaded document contains no extractable text."
        )

    with Session(engine) as session:

        doc = Document(
            filename=name,
            content=text,
            doc_metadata=meta
        )

        session.add(doc)
        session.commit()
        session.refresh(doc)

        n_chunks = index_document(
            session,
            doc
        )

        return {
            "id": doc.id,
            "filename": doc.filename,
            "characters": len(text),
            "chunks": n_chunks
        }


# --------------------------------------------------
# DOCUMENT LISTING
# --------------------------------------------------

@app.get("/documents")
def list_documents():

    with Session(engine) as session:

        docs = session.scalars(
            select(Document).order_by(
                Document.id
            )
        ).all()

        return [
            {
                "id": d.id,
                "filename": d.filename,
                "characters": len(d.content or ""),
                "metadata": d.doc_metadata,
                "created_at": d.created_at
            }
            for d in docs
        ]


# --------------------------------------------------
# HYBRID SEARCH
# SEMANTIC + FULL-TEXT + RRF
# --------------------------------------------------

def hybrid_search(
    session: Session,
    q: str,
    k: int = 5
):

    qvec = get_model().encode(
        q,
        normalize_embeddings=True
    ).tolist()

    distance = Chunk.embedding.cosine_distance(
        qvec
    )

    # PostgreSQL full-text search
    search_query = func.plainto_tsquery(
        "english",
        q
    )

    search_vector = func.to_tsvector(
        "english",
        Chunk.content
    )

    lexical_rank = func.ts_rank_cd(
        search_vector,
        search_query
    )

    # 1. Semantic vector search
    vector_rows = session.execute(
        select(
            Chunk,
            Document.filename,
            distance.label("distance")
        )
        .join(
            Document,
            Document.id == Chunk.document_id
        )
        .order_by(distance)
        .limit(k * 3)
    ).all()

    # 2. Keyword-based full-text search
    keyword_rows = session.execute(
        select(
            Chunk,
            Document.filename,
            lexical_rank.label("lexical_score")
        )
        .join(
            Document,
            Document.id == Chunk.document_id
        )
        .where(
            search_vector.op("@@")(
                search_query
            )
        )
        .order_by(
            lexical_rank.desc()
        )
        .limit(k * 3)
    ).all()

    # 3. Reciprocal Rank Fusion
    rrf_scores = {}
    chunk_data = {}

    rrf_constant = 60

    for rank, (chunk, filename, dist) in enumerate(
        vector_rows,
        start=1
    ):

        chunk_id = chunk.id

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

        chunk_data[chunk_id] = {
            "document": filename,
            "chunk_index": chunk.chunk_index,
            "distance": round(float(dist), 4),
            "content": chunk.content
        }

    for rank, (chunk, filename, score) in enumerate(
        keyword_rows,
        start=1
    ):

        chunk_id = chunk.id

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

        if chunk_id not in chunk_data:

            chunk_data[chunk_id] = {
                "document": filename,
                "chunk_index": chunk.chunk_index,
                "distance": None,
                "content": chunk.content
            }

    # 4. Combine rankings
    ranked_ids = sorted(
        rrf_scores,
        key=lambda chunk_id: rrf_scores[chunk_id],
        reverse=True
    )[:k]

    results = []

    for chunk_id in ranked_ids:

        item = chunk_data[chunk_id].copy()

        item["rrf_score"] = round(
            rrf_scores[chunk_id],
            6
        )

        results.append(item)

    return results


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

def rerank_results(
    q: str,
    results: list,
    top_k: int = 5
):

    if not results:
        return []

    reranker = get_reranker()

    # Pair the question with every retrieved chunk
    pairs = [
        (q, result["content"])
        for result in results
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Attach scores to results
    for result, score in zip(
        results,
        scores
    ):

        result["rerank_score"] = round(
            float(score),
            4
        )

    # Sort by Cross-Encoder score
    reranked_results = sorted(
        results,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]


# --------------------------------------------------
# QUERY REWRITING TEST ENDPOINT
# --------------------------------------------------

@app.get("/rewrite-test")
def rewrite_test(q: str):

    rewritten = rewrite_query(q)

    return {
        "original_query": q,
        "rewritten_query": rewritten
    }


# --------------------------------------------------
# RERANKING TEST ENDPOINT
# --------------------------------------------------

@app.get("/rerank-test")
def rerank_test(
    q: str,
    k: int = 5
):

    if k < 1 or k > 50:
        raise HTTPException(
            400,
            "k must be between 1 and 50"
        )

    with Session(engine) as session:

        candidates = hybrid_search(
            session,
            q,
            k * 3
        )

        sources = rerank_results(
            q,
            candidates,
            k
        )

    return sources


# --------------------------------------------------
# HYBRID SEARCH ENDPOINT
# --------------------------------------------------

@app.get("/search")
def search(
    q: str,
    k: int = 5
):

    if k < 1 or k > 50:
        raise HTTPException(
            400,
            "k must be between 1 and 50"
        )

    with Session(engine) as session:

        return hybrid_search(
            session,
            q,
            k
        )


# --------------------------------------------------
# MAIN RAG QUESTION-ANSWERING ENDPOINT
# QUERY REWRITING + HYBRID SEARCH
# + RERANKING + GEMINI
# --------------------------------------------------

@app.get("/ask")
def ask(
    q: str,
    k: int = 4
):

    if k < 1 or k > 50:
        raise HTTPException(
            400,
            "k must be between 1 and 50"
        )

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            500,
            "GEMINI_API_KEY is missing in .env"
        )

    # 1. Rewrite the original question
    rewritten_q = rewrite_query(q)

    # 2. Retrieve candidate chunks using hybrid search
    with Session(engine) as session:

        candidates = hybrid_search(
            session,
            rewritten_q,
            k * 3
        )

        # 3. Rerank retrieved chunks
        sources = rerank_results(
            rewritten_q,
            candidates,
            k
        )

    if not sources:

        return {
            "answer": "No documents have been indexed yet.",
            "original_query": q,
            "rewritten_query": rewritten_q,
            "sources": []
        }

    # 4. Prepare context with source numbering
    context = "\n\n".join(
        f"[{i + 1}] "
        f"({s['document']}, chunk {s['chunk_index']})\n"
        f"{s['content']}"
        for i, s in enumerate(sources)
    )

    # 5. Prepare grounded answer prompt
    prompt = (
        "You are ContextIQ, an enterprise knowledge assistant. "
        "Answer the user's original question using ONLY the "
        "provided context. "
        "Do not use outside knowledge or invent information. "
        "Cite the sources you used like [1] or [2]. "
        "If the context does not contain the answer, say "
        "'I could not find the answer in the uploaded documents.'\n\n"
        f"Context:\n{context}\n\n"
        f"Original question: {q}\n\n"
        "Answer:"
    )

    # 6. Generate answer using Gemini
    try:

        client = genai.Client(
            api_key=api_key
        )

        response = client.models.generate_content(
            model=os.getenv(
                "LLM_MODEL",
                "gemini-2.5-flash"
            ),
            contents=prompt
        )

        answer = response.text

        if not answer:
            raise ValueError(
                "Gemini returned an empty response."
            )

    except Exception as e:

        raise HTTPException(
            502,
            f"LLM call failed: {e}"
        )

    # 7. Return final answer and sources
    return {
        "answer": answer,
        "original_query": q,
        "rewritten_query": rewritten_q,
        "sources": sources
    }


# --------------------------------------------------
# REINDEX SINGLE DOCUMENT
# --------------------------------------------------

@app.post("/reindex/{doc_id}")
def reindex(doc_id: int):

    with Session(engine) as session:

        doc = session.get(
            Document,
            doc_id
        )

        if not doc:
            raise HTTPException(
                404,
                "Document not found"
            )

        return {
            "id": doc.id,
            "chunks": index_document(
                session,
                doc
            )
        }


# --------------------------------------------------
# REINDEX ALL DOCUMENTS
# --------------------------------------------------

@app.post("/reindex-all")
def reindex_all():

    with Session(engine) as session:

        docs = session.scalars(
            select(Document)
        ).all()

        return [
            {
                "id": d.id,
                "chunks": index_document(
                    session,
                    d
                )
            }
            for d in docs
        ]


# --------------------------------------------------
# DELETE DOCUMENT
# --------------------------------------------------

@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int):

    with Session(engine) as session:

        doc = session.get(
            Document,
            doc_id
        )

        if not doc:
            raise HTTPException(
                404,
                "Document not found"
            )

        session.execute(
            delete(Chunk).where(
                Chunk.document_id == doc_id
            )
        )

        session.delete(doc)
        session.commit()

        return {
            "deleted": doc_id
        }
