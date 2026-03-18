# backend/graph.py
from __future__ import annotations

import logging
import os
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict

from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ============================================================
# Model Initialization
# ============================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
    api_key=OPENAI_API_KEY or None,
)

# ============================================================
# Vector Store (RAG Setup)
# ============================================================

EMBEDDINGS_MODEL = OpenAIEmbeddings(api_key=OPENAI_API_KEY)

VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "./chroma_db")

vectorstore = Chroma(
    persist_directory=VECTOR_DB_DIR,
    embedding_function=EMBEDDINGS_MODEL,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ============================================================
# State Definition
# ============================================================

VALID_INTENTS = {"billing", "technical", "account", "general"}


class ChatState(TypedDict, total=False):
    message: str
    intent: Optional[str]
    context: Optional[str]
    response: Optional[str]


# ============================================================
# Helper: Extract text safely from LLM result
# ============================================================

def _extract_text_from_result(res: Any) -> str:
    if res is None:
        return ""

    if hasattr(res, "content"):
        return (res.content or "").strip()

    if hasattr(res, "text"):
        return (res.text or "").strip()

    try:
        d = res.dict()
        if isinstance(d, dict):
            return (d.get("content") or d.get("text") or "").strip()
    except Exception:
        pass

    return str(res).strip()


async def _llm_ainvoke_safe(prompt: str) -> str:
    if hasattr(llm, "ainvoke"):
        try:
            res = await llm.ainvoke(prompt)
            return _extract_text_from_result(res)
        except Exception:
            logger.exception("ainvoke failed")

    if hasattr(llm, "apredict"):
        try:
            res = await llm.apredict(prompt)
            if isinstance(res, str):
                return res.strip()
            return _extract_text_from_result(res)
        except Exception:
            logger.exception("apredict failed")

    if hasattr(llm, "invoke"):
        try:
            res = llm.invoke(prompt)
            return _extract_text_from_result(res)
        except Exception:
            logger.exception("invoke failed")

    return ""


# ============================================================
# Node 1: Intent Classification
# ============================================================

async def intent_node(state: ChatState) -> Dict[str, str]:
    message = state.get("message", "").strip()
    if not message:
        raise ValueError("Empty message received in intent_node")

    prompt = (
        "You are an intent classifier for a SaaS support system.\n"
        "Classify the user message into exactly one of:\n"
        "billing, technical, account, general.\n\n"
        "Return ONLY the single word category.\n\n"
        f"User message:\n{message}\n\nCategory:"
    )

    raw = await _llm_ainvoke_safe(prompt)
    intent = raw.lower().strip()

    if intent not in VALID_INTENTS:
        intent = "general"

    logger.info("Intent classified: %s", intent)
    return {"intent": intent}


# ============================================================
# Node 2: Retrieval (RAG)
# ============================================================

async def retrieve_node(state: ChatState) -> Dict[str, str]:
    message = state.get("message", "").strip()
    if not message:
        return {"context": ""}

    try:
        # Use invoke() — get_relevant_documents() is deprecated in newer LangChain
        docs = retriever.invoke(message)
        context_chunks: List[str] = [doc.page_content for doc in docs]
        context = "\n\n".join(context_chunks)
        logger.info("Retrieved %d context documents", len(context_chunks))
        return {"context": context}
    except Exception:
        logger.exception("Retrieval failed")
        return {"context": ""}


# ============================================================
# Node 3: Response Generation (Grounded)
# ============================================================

async def response_node(state: ChatState) -> Dict[str, str]:
    message = state.get("message", "").strip()
    intent = state.get("intent", "general")
    context = state.get("context", "")

    prompt = (
        "You are a professional SaaS support assistant.\n\n"
        "Use ONLY the provided product documentation to answer.\n"
        "If the documentation does not contain the answer, say:\n"
        "'I couldn't find this in our documentation. Let me connect you with support.'\n\n"
        "============================\n"
        "Product Documentation:\n"
        f"{context}\n"
        "============================\n\n"
        f"User intent: {intent}\n"
        f"User message: {message}\n\n"
        "Provide a concise, accurate, actionable answer."
    )

    raw = await _llm_ainvoke_safe(prompt)
    response = raw.strip()

    logger.info("Response generated (len=%d)", len(response))
    return {"response": response}


# ============================================================
# Node 4: Safety Layer
# ============================================================

def safety_node(state: ChatState) -> Dict[str, str]:
    response = state.get("response", "")

    restricted_keywords = ["medical advice", "legal advice"]

    if any(keyword in response.lower() for keyword in restricted_keywords):
        return {
            "response": (
                "I'm unable to provide medical or legal advice. "
                "Please consult a qualified professional."
            )
        }

    return {"response": response}


# ============================================================
# Build LangGraph Workflow
# ============================================================

graph = StateGraph(ChatState)

graph.add_node("intent", intent_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("response", response_node)
graph.add_node("safety", safety_node)

graph.set_entry_point("intent")

graph.add_edge("intent", "retrieve")
graph.add_edge("retrieve", "response")
graph.add_edge("response", "safety")

graph.set_finish_point("safety")

app_graph = graph.compile()
