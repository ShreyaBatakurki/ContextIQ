import pandas as pd
from pathlib import Path
import ast
import operator
import json
import os
import io
import csv
import re
import logging
from typing import TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from sqlalchemy import select, func, delete
from sqlalchemy.orm import Session
from pypdf import PdfReader
from docx import Document as DocxDocument
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai
from langgraph.graph import StateGraph, START, END
from app.database import engine
from app.models import Document, Chunk






load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ContextIQ",
    description="Agentic Enterprise Knowledge Assistant",
    version="2.1.0",
)

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")

_embedding_model = None
_reranker_model = None


# --------------------------------------------------
# SHARED MODEL CLIENTS
# --------------------------------------------------

def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing in .env",
        )

    return genai.Client(api_key=api_key)


def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    return _embedding_model


def get_reranker():
    global _reranker_model

    if _reranker_model is None:
        _reranker_model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    return _reranker_model


# --------------------------------------------------
# TEXT EXTRACTION
# --------------------------------------------------

def extract_text(file_bytes: bytes, filename: str) -> str:
    extension = filename.lower().rsplit(".", 1)[-1]

    if extension == "pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if extension == "docx":
        document = DocxDocument(io.BytesIO(file_bytes))
        return "\n".join(
            paragraph.text for paragraph in document.paragraphs
        )

    if extension == "csv":
        decoded = file_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.reader(io.StringIO(decoded))
        return "\n".join(" | ".join(row) for row in reader)

    if extension in ("txt", "md"):
        return file_bytes.decode("utf-8", errors="replace")

    raise HTTPException(
        status_code=400,
        detail="Unsupported file format",
    )


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def chunk_text(
    text: str,
    size: int = 500,
    overlap: int = 100,
) -> list[str]:
    if size <= overlap:
        raise ValueError("Chunk size must be greater than overlap.")

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0
    step = size - overlap

    while start < len(words):
        chunk = " ".join(words[start:start + size])

        if chunk.strip():
            chunks.append(chunk)

        start += step

    return chunks


# --------------------------------------------------
# DOCUMENT INDEXING
# --------------------------------------------------

def index_document(session: Session, doc: Document):
    session.execute(
        delete(Chunk).where(Chunk.document_id == doc.id)
    )

    text_chunks = chunk_text(doc.content or "")

    if not text_chunks:
        session.commit()
        return

    model = get_embedding_model()
    embeddings = model.encode(
        text_chunks,
        normalize_embeddings=True,
    )

    for index, content in enumerate(text_chunks):
        session.add(
            Chunk(
                document_id=doc.id,
                chunk_index=index,
                content=content,
                embedding=embeddings[index].tolist(),
            )
        )

    session.commit()


    # --------------------------------------------------
# QUERY EMBEDDING
# --------------------------------------------------

def embed_query(query: str) -> list[float]:
    model = get_embedding_model()
    embedding = model.encode(
        query,
        normalize_embeddings=True,
    )
    return embedding.tolist()


# --------------------------------------------------
# QUERY REWRITING
# --------------------------------------------------

def rewrite_query(q: str) -> str:
    try:
        client = get_gemini_client()

        prompt = (
            "You are a query rewriting assistant for an enterprise RAG "
            "system. Rewrite the user's question into a clear, specific "
            "search query that improves document retrieval. Preserve the "
            "original meaning. Do not answer the question or introduce "
            "unsupported facts. Return only the rewritten query.\n\n"
            f"Original question: {q}"
        )

        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )

        rewritten = (response.text or "").strip()
        return rewritten if rewritten else q

    except Exception as error:
        logger.warning("Query rewriting failed: %s", error)
        return q


# --------------------------------------------------
# QUERY DECOMPOSITION
# --------------------------------------------------

def decompose_query(q: str) -> list[str]:
    try:
        client = get_gemini_client()

        prompt = (
            "You are a query decomposition assistant for an enterprise "
            "RAG system. Break complex questions into 2 to 4 independent "
            "search queries. For a simple question, return one query. "
            "Preserve the original meaning. Do not answer the question. "
            "Return one search query per line without numbering.\n\n"
            f"User question: {q}"
        )

        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )

        lines = (response.text or "").strip().splitlines()
        queries = []

        for line in lines:
            cleaned = re.sub(
                r"^\s*(?:[-*]|\d+[.)])\s*",
                "",
                line,
            ).strip()

            if cleaned and cleaned.lower() not in {
                item.lower() for item in queries
            }:
                queries.append(cleaned)

        return queries[:4] if queries else [q]

    except Exception as error:
        logger.warning("Query decomposition failed: %s", error)
        return [q]


# --------------------------------------------------
# HYBRID SEARCH
# --------------------------------------------------

def hybrid_search(
    session: Session,
    q: str,
    k: int = 10,
) -> list[dict]:
    query_embedding = embed_query(q)

    # Semantic vector retrieval
    distance = Chunk.embedding.cosine_distance(query_embedding)

    vector_statement = (
        select(
            Chunk,
            Document.filename,
            distance.label("distance"),
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.embedding.is_not(None))
        .order_by(distance)
        .limit(k)
    )

    vector_results = session.execute(vector_statement).all()

    # PostgreSQL full-text keyword retrieval
    search_query = func.plainto_tsquery("english", q)
    text_vector = func.to_tsvector("english", Chunk.content)
    rank = func.ts_rank_cd(text_vector, search_query)

    keyword_statement = (
        select(
            Chunk,
            Document.filename,
            rank.label("rank"),
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(text_vector.op("@@")(search_query))
        .order_by(rank.desc())
        .limit(k)
    )

    keyword_results = session.execute(keyword_statement).all()

    # Reciprocal Rank Fusion
    fused = {}

    def add_result(rows):
        for position, row in enumerate(rows, start=1):
            chunk = row[0]
            filename = row[1]
            chunk_id = chunk.id

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "id": chunk.id,
                    "document_id": chunk.document_id,
                    "filename": filename,
                    "content": chunk.content,
                    "chunk_index": chunk.chunk_index,
                    "rrf_score": 0.0,
                }

            fused[chunk_id]["rrf_score"] += 1.0 / (60 + position)

    add_result(vector_results)
    add_result(keyword_results)

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )[:k]


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

def rerank_results(
    q: str,
    results: list[dict],
    top_k: int = 5,
) -> list[dict]:
    if not results:
        return []

    reranker = get_reranker()
    pairs = [(q, item["content"]) for item in results]
    scores = reranker.predict(pairs)

    ranked_results = []

    for item, score in zip(results, scores):
        updated = item.copy()
        updated["rerank_score"] = float(score)
        ranked_results.append(updated)

    ranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    return ranked_results[:top_k]


# --------------------------------------------------
# TOOL 1: DOCUMENT SEARCH
# --------------------------------------------------

def document_search_tool(
    queries: list[str],
    k: int = 10,
) -> list[dict]:
    all_candidates = {}

    with Session(engine) as session:
        for query in queries:
            results = hybrid_search(session, query, k=k)

            for item in results:
                chunk_id = item["id"]

                if chunk_id not in all_candidates:
                    all_candidates[chunk_id] = item.copy()
                else:
                    all_candidates[chunk_id]["rrf_score"] += (
                        item["rrf_score"]
                    )

    return sorted(
        all_candidates.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


# --------------------------------------------------
# TOOL 2: SAFE CALCULATOR
# --------------------------------------------------

def safe_calculator(expression: str) -> str:
    if not expression or len(expression) > 100:
        raise ValueError("Expression is empty or too long.")

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def calculate(node):
        if isinstance(node, ast.Constant):
            if (
                isinstance(node.value, bool)
                or not isinstance(node.value, (int, float))
            ):
                raise ValueError("Only numeric values are allowed.")
            return node.value

        if isinstance(node, ast.BinOp):
            operation = allowed_operators.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operator.")

            left = calculate(node.left)
            right = calculate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent is too large.")

            result = operation(left, right)

            if abs(result) > 1e100:
                raise ValueError("Result is too large.")

            return result

        if isinstance(node, ast.UnaryOp):
            operation = allowed_operators.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operator.")

            return operation(calculate(node.operand))

        raise ValueError("Invalid arithmetic expression.")

    try:
        tree = ast.parse(expression, mode="eval")
        result = calculate(tree.body)
        return str(result)

    except (SyntaxError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(f"Calculation failed: {error}") from error


def execute_calculator(state: "AgentState"):
    expression = state["tool_input"]

    try:
        result = safe_calculator(expression)

        return {
            "tool_result": result,
            "context_sufficient": True,
            "sources": [],
        }

    except (ValueError, SyntaxError, OverflowError) as error:
        return {
            "tool_result": f"Calculation error: {error}",
            "context_sufficient": False,
            "sources": [],
        }

def execute_csv_analysis(state: "AgentState"):
    document_id = state["csv_document_id"]
    operation = state["csv_operation"]
    column = state["csv_column"]

    if document_id <= 0:
        return {
            "tool_result": "CSV analysis error: Please provide a valid CSV document ID.",
            "context_sufficient": False,
            "sources": [],
        }

    try:
        with Session(engine) as session:
            doc = session.scalar(
                select(Document).where(Document.id == document_id)
            )

            if doc is None:
                raise ValueError("Document not found.")

            if not doc.filename.lower().endswith(".csv"):
                raise ValueError("The selected document is not a CSV file.")

            result = analyze_dataset(
                content=doc.content or "",
                operation=operation,
                column=column or None,
            )

        return {
            "tool_result": json.dumps(result, indent=2),
            "context_sufficient": True,
            "sources": [],
        }

    except Exception as error:
        logger.warning("CSV analysis failed: %s", error)

        return {
            "tool_result": f"CSV analysis error: {error}",
            "context_sufficient": False,
            "sources": [],
        }

# --------------------------------------------------
# CSV DATASET ANALYSIS HELPER
# --------------------------------------------------

def analyze_dataset(
    content: str,
    operation: str,
    column: str | None = None,
):
    if not content or not content.strip():
        raise ValueError("Dataset is empty.")

    try:
        # CSV files are currently stored in Document.content as
        # pipe-separated rows by extract_text().
        df = pd.read_csv(
            io.StringIO(content),
            sep="|",
            skipinitialspace=True,
        )
    except Exception as error:
        raise ValueError(f"Could not parse CSV data: {error}") from error

    df.columns = df.columns.astype(str).str.strip()

    if df.empty:
        raise ValueError("Dataset contains no records.")

    if operation == "overview":
        return {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "data_types": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isna().sum().astype(int).to_dict(),
        }

    if not column:
        raise ValueError("A column name is required for this operation.")

    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found. Available columns: "
            f"{', '.join(df.columns)}"
        )

    if operation in ("sum", "average", "maximum", "minimum"):
        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if values.empty:
            raise ValueError(
                f"Column '{column}' contains no numeric values."
            )

        if operation == "sum":
            return float(values.sum())

        if operation == "average":
            return float(values.mean())

        if operation == "maximum":
            return float(values.max())

        if operation == "minimum":
            return float(values.min())

    if operation == "count":
        return int(df[column].count())

    raise ValueError("Unsupported analysis operation.")


# --------------------------------------------------
# LANGGRAPH STATE
# --------------------------------------------------

class AgentState(TypedDict):
    question: str
    rewritten_query: str
    sub_queries: list[str]

    candidates: list[dict]
    sources: list[dict]

    context_sufficient: bool
    retry_count: int

    selected_tool: str
    tool_input: str
    tool_result: str

    csv_document_id: int
    csv_operation: str
    csv_column: str

    answer: str


# --------------------------------------------------
# AGENT NODE 1: ANALYZE QUESTION
# --------------------------------------------------

def analyze_question(state: AgentState):
    question = state["question"]
    rewritten = rewrite_query(question)
    sub_queries = decompose_query(rewritten)

    logger.info(
        "Generated %s retrieval queries",
        len(sub_queries),
    )

    return {
        "rewritten_query": rewritten,
        "sub_queries": sub_queries,
    }


# --------------------------------------------------
# AGENT NODE 2: SELECT TOOL
# --------------------------------------------------

def select_tool(state: AgentState):
    question = state["question"]

    # 1. Detect explicit arithmetic expressions.
    tokens = re.findall(
        r"\d+(?:\.\d+)?|\*\*|//|[()+\-*/%]",
        question,
    )

    operators = {"+", "-", "*", "/", "//", "%", "**"}

    if any(token in operators for token in tokens):
        expression = " ".join(tokens)

        return {
            "selected_tool": "calculator",
            "tool_input": expression,
        }

    # 2. Ask Gemini to select the appropriate tool.
    prompt = f"""
You are a tool-selection agent.

Available tools:

1. document_search:
   Use for questions requiring information from uploaded documents.

2. calculator:
   Use for mathematical calculations and arithmetic.
   Extract only the mathematical expression.

3. csv_analysis:
   Use when the user wants to analyze an uploaded CSV dataset.
   Supported operations: overview, sum, average, maximum, minimum, count.
   Extract the document ID, operation, and column name.

User question: {question}

Return ONLY valid JSON.

For document search:
{{"tool": "document_search", "input": "search query"}}

For calculator:
{{"tool": "calculator", "input": "100 + 50"}}

For CSV analysis:
{{"tool": "csv_analysis", "document_id": 10, "operation": "sum", "column": "Sales"}}

If the document ID is not specified, use 0.

If the column is not specified, use an empty string.

Never select calculator for questions about document facts.
Never select CSV analysis for ordinary document-search questions.
If uncertain, select document_search.
"""

    try:
        client = get_gemini_client()

        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )

        raw_response = (response.text or "").strip()

        raw_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_response,
            flags=re.IGNORECASE,
        )

        selection = json.loads(raw_response)

        selected_tool = selection.get("tool")

        # 3. Validate CSV tool selection.
        if selected_tool == "csv_analysis":
            operation = selection.get("operation", "").lower()

            allowed_operations = {
                "overview",
                "sum",
                "average",
                "maximum",
                "minimum",
                "count",
            }

            if operation not in allowed_operations:
                raise ValueError("Invalid CSV operation.")

            document_id = int(selection.get("document_id", 0))
            column = selection.get("column", "")

            return {
                "selected_tool": "csv_analysis",
                "tool_input": json.dumps(selection),
                "csv_document_id": document_id,
                "csv_operation": operation,
                "csv_column": str(column),
            }

        # 4. Validate existing tools.
        tool_input = selection.get("input", "")

        if selected_tool not in ("document_search", "calculator"):
            raise ValueError("Invalid tool selection.")

        if not isinstance(tool_input, str) or not tool_input.strip():
            raise ValueError("Invalid tool input.")

        return {
            "selected_tool": selected_tool,
            "tool_input": tool_input,
        }

    except Exception as error:
        logger.warning("Tool selection failed: %s", error)

        return {
            "selected_tool": "document_search",
            "tool_input": question,
        }


# --------------------------------------------------
# AGENT NODE 3: RETRIEVE DOCUMENTS
# --------------------------------------------------

def retrieve_documents(state: AgentState):
    candidates = document_search_tool(
        queries=state["sub_queries"],
        k=10,
    )

    return {
        "candidates": candidates,
        "selected_tool": "document_search",
        "tool_input": str(state["sub_queries"]),
        "tool_result": f"Retrieved {len(candidates)} document chunks.",
    }


# --------------------------------------------------
# AGENT NODE 4: RERANK DOCUMENTS
# --------------------------------------------------

def rerank_documents(state: AgentState):
    sources = rerank_results(
        state["question"],
        state["candidates"],
        top_k=5,
    )

    return {"sources": sources}


# --------------------------------------------------
# AGENT NODE 5: EVALUATE RETRIEVED CONTEXT
# --------------------------------------------------

def evaluate_context(state: AgentState):
    sources = state["sources"]

    if not sources:
        return {"context_sufficient": False}

    context = "\n\n".join(
        item["content"] for item in sources
    )

    try:
        client = get_gemini_client()

        prompt = f"""
You are evaluating retrieved evidence for a RAG system.

Question:
{state["question"]}

Retrieved context:
{context}

Determine whether the context contains enough relevant
information to answer the question.

Return only YES or NO.
"""

        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )

        result = (response.text or "").strip().upper()
        sufficient = result.startswith("YES")

    except Exception as error:
        logger.warning("Context evaluation failed: %s", error)
        sufficient = bool(sources)

    return {"context_sufficient": sufficient}


# --------------------------------------------------
# AGENT NODE 6: REFINE QUERY AND RETRY
# --------------------------------------------------

def refine_query(state: AgentState):
    question = state["question"]
    current_queries = state["sub_queries"]

    refined = [
        f"Relevant evidence and details about: {query}"
        for query in current_queries
    ]

    if question not in refined:
        refined.append(question)

    return {
        "sub_queries": refined[:4],
        "retry_count": state["retry_count"] + 1,
    }


# --------------------------------------------------
# AGENT NODE 7: GENERATE ANSWER
# --------------------------------------------------

def generate_answer(state: AgentState):
    # Calculator result does not require an LLM response.
    if state["selected_tool"] == "calculator":
        result = state["tool_result"]

        if result.startswith("Calculation error:"):
            return {"answer": result}
        
        return {"answer": f"The result is {result}."}

    sources = state["sources"]

    if state["selected_tool"] == "csv_analysis":
        result = state["tool_result"]

        if result.startswith("CSV analysis error:"):
            return {"answer": result}

        return {"answer": f"CSV analysis result:\n{result}"}
    
    if not sources:
        return {
            "answer": (
                "I could not find sufficient information "
                "in the uploaded documents."
            )
        }

    context_parts = []

    for index, source in enumerate(sources, start=1):
        context_parts.append(
            f"[{index}] Document: {source['filename']}\n"
            f"Content: {source['content']}"
        )

    context = "\n\n".join(context_parts)
    client = get_gemini_client()

    prompt = f"""
You are ContextIQ, an enterprise knowledge assistant.

Answer the user's question using ONLY the supplied context.

User question:
{state["question"]}

Retrieved context:
{context}

Instructions:
1. Do not invent facts.
2. If the context does not contain the answer, say so.
3. Cite supporting sources using [1], [2], etc.
4. Use multiple citations when necessary.
5. Do not cite sources that do not support the claim.
6. Provide a clear, structured answer.

Answer:
"""

    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )

        answer = (
            response.text or "Unable to generate an answer."
        ).strip()

    except Exception as error:
        logger.exception("Answer generation failed")

        raise HTTPException(
            status_code=502,
            detail=f"LLM generation failed: {str(error)}",
        ) from error

    return {"answer": answer}


# --------------------------------------------------
# LANGGRAPH ROUTING
# --------------------------------------------------

def route_to_tool(state: AgentState):
    if state["selected_tool"] == "calculator":
        return "calculator"

    if state["selected_tool"] == "csv_analysis":
        return "csv_analysis"

    return "document_search"


def route_after_evaluation(state: AgentState):
    if state["context_sufficient"]:
        return "generate"

    if state["retry_count"] < 1:
        return "refine"

    return "generate"


# --------------------------------------------------
# BUILD LANGGRAPH WORKFLOW
# --------------------------------------------------

def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("analyze", analyze_question)
    graph.add_node("select_tool", select_tool)
    graph.add_node("retrieve", retrieve_documents)
    graph.add_node("rerank", rerank_documents)
    graph.add_node("evaluate", evaluate_context)
    graph.add_node("refine", refine_query)
    graph.add_node("generate", generate_answer)
    graph.add_node("calculate", execute_calculator)
    graph.add_node("csv_analysis", execute_csv_analysis)

    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "select_tool")

    graph.add_conditional_edges(
        "select_tool",
        route_to_tool,
        {
            "document_search": "retrieve",
            "calculator": "calculate",
            "csv_analysis": "csv_analysis",
        }
)

    graph.add_edge("calculate", "generate")
    graph.add_edge("csv_analysis", "generate")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "evaluate")

    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {
            "generate": "generate",
            "refine": "refine",
        },
    )

    graph.add_edge("refine", "retrieve")
    graph.add_edge("generate", END)

    return graph.compile()


agent = build_agent()


# --------------------------------------------------
# BASIC ENDPOINTS
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to ContextIQ",
        "version": "2.1.0",
        "architecture": "Agentic RAG with LangGraph",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


# --------------------------------------------------
# UPLOAD DOCUMENT
# --------------------------------------------------

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or ""
    extension = filename.lower().rsplit(".", 1)[-1]

    supported_formats = ("pdf", "docx", "csv", "txt", "md")

    if extension not in supported_formats:
        raise HTTPException(
            status_code=400,
            detail="Supported formats: PDF, DOCX, CSV, TXT, MD",
        )

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    content = extract_text(file_bytes, filename)

    if not content.strip():
        raise HTTPException(
            status_code=400,
            detail="No readable text found in the document.",
        )

    with Session(engine) as session:
        doc = Document(
            filename=filename,
            content=content,
            doc_metadata={"file_type": extension},
        )

        session.add(doc)
        session.commit()
        session.refresh(doc)

        index_document(session, doc)

        return {
            "message": "Document uploaded and indexed successfully",
            "document_id": doc.id,
            "filename": doc.filename,
        }
    

    # --------------------------------------------------
# LIST DOCUMENTS
# --------------------------------------------------

@app.get("/documents")
def list_documents():
    with Session(engine) as session:
        documents = session.scalars(
            select(Document).order_by(Document.created_at.desc())
        ).all()

        return [
            {
                "id": doc.id,
                "filename": doc.filename,
                "created_at": doc.created_at,
            }
            for doc in documents
        ]


# --------------------------------------------------
# CSV DATA ANALYSIS ENDPOINT
# --------------------------------------------------

@app.get("/analyze-csv/{doc_id}")
def analyze_csv(
    doc_id: int,
    operation: str = "overview",
    column: str | None = None,
):
    allowed_operations = {
        "overview",
        "sum",
        "average",
        "maximum",
        "minimum",
        "count",
    }

    if operation not in allowed_operations:
        raise HTTPException(
            status_code=400,
            detail=f"Operation must be one of: {', '.join(sorted(allowed_operations))}",
        )

    with Session(engine) as session:
        doc = session.get(Document, doc_id)

        if doc is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        file_type = (doc.doc_metadata or {}).get("file_type")

        if file_type != "csv":
            raise HTTPException(
                status_code=400,
                detail="The selected document is not a CSV file.",
            )

        try:
            result = analyze_dataset(
                content=doc.content or "",
                operation=operation,
                column=column,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "operation": operation,
            "column": column,
            "result": result,
        }


# --------------------------------------------------
# BASIC HYBRID SEARCH ENDPOINT
# --------------------------------------------------

@app.get("/search")
def search_documents(q: str, k: int = 5):
    if k < 1 or k > 50:
        raise HTTPException(
            status_code=400,
            detail="k must be between 1 and 50",
        )

    with Session(engine) as session:
        results = hybrid_search(session, q, k)

    return {"query": q, "results": results}


# --------------------------------------------------
# QUERY REWRITING TEST
# --------------------------------------------------

@app.get("/rewrite-test")
def rewrite_test(q: str):
    return {
        "original_query": q,
        "rewritten_query": rewrite_query(q),
    }


# --------------------------------------------------
# QUERY DECOMPOSITION TEST
# --------------------------------------------------

@app.get("/decompose-test")
def decompose_test(q: str):
    rewritten = rewrite_query(q)

    return {
        "original_query": q,
        "rewritten_query": rewritten,
        "sub_queries": decompose_query(rewritten),
    }


# --------------------------------------------------
# RERANKING TEST
# --------------------------------------------------

@app.get("/rerank-test")
def rerank_test(q: str, k: int = 5):
    if k < 1 or k > 50:
        raise HTTPException(
            status_code=400,
            detail="k must be between 1 and 50",
        )

    with Session(engine) as session:
        candidates = hybrid_search(session, q, k * 3)

    sources = rerank_results(q, candidates, k)

    return {"query": q, "sources": sources}


# --------------------------------------------------
# AGENTIC ASK ENDPOINT
# --------------------------------------------------

@app.get("/ask")
def ask(q: str, k: int = 5):
    if k < 1 or k > 20:
        raise HTTPException(
            status_code=400,
            detail="k must be between 1 and 20",
        )

    try:
        result = agent.invoke(
            {
                "question": q,
                "rewritten_query": "",
                "sub_queries": [],
                "candidates": [],
                "sources": [],
                "context_sufficient": False,
                "retry_count": 0,
                "selected_tool": "",
                "tool_input": "",
                "tool_result": "",
                "answer": "",
                "csv_document_id": 0,
                "csv_operation": "",
                "csv_column": "",
            }
        )

        sources = result["sources"][:k]

        return {
            "original_query": result["question"],
            "rewritten_query": result["rewritten_query"],
            "sub_queries": result["sub_queries"],
            "retry_count": result["retry_count"],
            "context_sufficient": result["context_sufficient"],
            "selected_tool": result["selected_tool"],
            "tool_input": result["tool_input"],
            "tool_result": result["tool_result"],
            "answer": result["answer"],
            "sources": sources,
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Agent workflow failed")

        raise HTTPException(
            status_code=500,
            detail=f"Agent workflow failed: {str(error)}",
        ) from error
    

    # --------------------------------------------------
# REINDEX ONE DOCUMENT
# --------------------------------------------------

@app.post("/reindex/{doc_id}")
def reindex_document(doc_id: int):
    with Session(engine) as session:
        doc = session.get(Document, doc_id)

        if doc is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found",
            )

        index_document(session, doc)

    return {
        "message": "Document reindexed successfully",
        "document_id": doc_id,
    }


# --------------------------------------------------
# REINDEX ALL DOCUMENTS
# --------------------------------------------------

@app.post("/reindex-all")
def reindex_all():
    with Session(engine) as session:
        documents = session.scalars(select(Document)).all()

        count = 0

        for doc in documents:
            index_document(session, doc)
            count += 1

    return {
        "message": "All documents reindexed successfully",
        "documents_reindexed": count,
    }


# --------------------------------------------------
# DELETE DOCUMENT
# --------------------------------------------------

@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int):
    with Session(engine) as session:
        doc = session.get(Document, doc_id)

        if doc is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found",
            )

        session.delete(doc)
        session.commit()

    return {
        "message": "Document deleted successfully",
        "document_id": doc_id,
    }



