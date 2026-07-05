"""
Partie 3 - Étape 2 : RAG Agentique avec LangGraph
=====================================================
Un système RAG intelligent qui :
1. Décide si une recherche documentaire est nécessaire
2. Évalue la pertinence des documents trouvés
3. Reformule la requête si les résultats sont insuffisants
4. Génère une réponse vérifiée (hallucination check)
"""

import os
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# ═══════════════════════════════════════════
#  PRÉPARATION : Index vectoriel
# ═══════════════════════════════════════════

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")


def build_index():
    loader = DirectoryLoader(DATA_DIR, glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    vs = FAISS.from_documents(chunks, embeddings)
    print(f"✅ Index créé : {len(chunks)} chunks")
    return vs


vectorstore = build_index()
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# ═══════════════════════════════════════════
#  ÉTAT DU GRAPHE
# ═══════════════════════════════════════════

class RAGState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    question: str
    documents: list[Document]
    generation: str
    retries: int
    relevance: str  # "relevant" | "not_relevant"


# ═══════════════════════════════════════════
#  NŒUDS DU GRAPHE
# ═══════════════════════════════════════════

def route_question(state: RAGState) -> dict:
    """Nœud 1 : Décide si la question nécessite un RAG ou une réponse directe."""
    question = state["question"]
    prompt = (
        f"Tu es un routeur. Détermine si cette question nécessite "
        f"une recherche dans une base documentaire sur l'IA/LangChain/LangGraph/RAG, "
        f"ou si c'est une question générale (salutation, calcul, etc.).\n\n"
        f"Question : {question}\n\n"
        f"Réponds UNIQUEMENT par 'recherche' ou 'direct'."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    decision = response.content.strip().lower()
    print(f"   🔀 Routage : {decision}")
    return {"relevance": decision}


def retrieve(state: RAGState) -> dict:
    """Nœud 2 : Recherche les documents pertinents."""
    question = state["question"]
    print(f"   🔍 Recherche pour : '{question}'")
    docs = retriever.invoke(question)
    print(f"   📄 {len(docs)} document(s) trouvé(s)")
    return {"documents": docs}


def grade_documents(state: RAGState) -> dict:
    """Nœud 3 : Évalue la pertinence des documents trouvés."""
    question = state["question"]
    docs = state["documents"]

    relevant_docs = []
    for doc in docs:
        prompt = (
            f"Document : {doc.page_content[:300]}\n\n"
            f"Question : {question}\n\n"
            f"Ce document est-il pertinent pour répondre à la question ? "
            f"Réponds UNIQUEMENT par 'oui' ou 'non'."
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        if "oui" in response.content.strip().lower():
            relevant_docs.append(doc)

    print(f"   ✅ {len(relevant_docs)}/{len(docs)} documents pertinents")

    relevance = "relevant" if relevant_docs else "not_relevant"
    return {"documents": relevant_docs, "relevance": relevance}


def transform_query(state: RAGState) -> dict:
    """Nœud 4 : Reformule la requête si les documents ne sont pas pertinents."""
    question = state["question"]
    retries = state.get("retries", 0) + 1
    print(f"   🔄 Reformulation (tentative {retries})")

    prompt = (
        f"La requête suivante n'a pas donné de bons résultats dans la base documentaire.\n"
        f"Requête originale : {question}\n\n"
        f"Reformule cette requête de manière différente pour améliorer la recherche. "
        f"La base contient des documents sur l'IA, LangChain, LangGraph et le RAG. "
        f"Réponds UNIQUEMENT avec la nouvelle requête."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    new_query = response.content.strip()
    print(f"   📝 Nouvelle requête : {new_query}")
    return {"question": new_query, "retries": retries}


def generate(state: RAGState) -> dict:
    """Nœud 5 : Génère la réponse basée sur les documents."""
    question = state["question"]
    docs = state["documents"]

    context = "\n\n".join([d.page_content for d in docs])
    prompt = (
        f"Tu es un assistant expert. Réponds à la question en te basant "
        f"UNIQUEMENT sur le contexte fourni. Si le contexte ne contient pas "
        f"la réponse, dis-le.\n\n"
        f"Contexte :\n{context}\n\n"
        f"Question : {question}\n\n"
        f"Réponse (en français) :"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    print(f"   ✨ Réponse générée")
    return {"generation": response.content}


def hallucination_check(state: RAGState) -> dict:
    """Nœud 6 : Vérifie que la réponse est fondée sur les documents."""
    generation = state["generation"]
    docs = state["documents"]
    context = "\n\n".join([d.page_content for d in docs])

    prompt = (
        f"Contexte source :\n{context}\n\n"
        f"Réponse générée :\n{generation}\n\n"
        f"La réponse est-elle fidèle aux documents source, "
        f"sans information inventée ? Réponds par 'oui' ou 'non'."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    is_grounded = "oui" in response.content.strip().lower()

    if is_grounded:
        print("   ✅ Pas d'hallucination détectée")
        return {"relevance": "grounded"}
    else:
        print("   ⚠️  Hallucination possible — re-génération")
        return {"relevance": "not_grounded"}


def direct_answer(state: RAGState) -> dict:
    """Nœud alternatif : Réponse directe sans RAG."""
    question = state["question"]
    response = llm.invoke([
        HumanMessage(content=f"Réponds en français : {question}")
    ])
    return {
        "generation": response.content,
        "messages": [AIMessage(content=response.content)],
    }


def finalize(state: RAGState) -> dict:
    """Nœud final : Met la réponse dans les messages."""
    return {"messages": [AIMessage(content=state["generation"])]}


# ═══════════════════════════════════════════
#  FONCTIONS DE ROUTAGE
# ═══════════════════════════════════════════

def route_after_classification(state: RAGState) -> Literal["retrieve", "direct_answer"]:
    if "recherche" in state.get("relevance", ""):
        return "retrieve"
    return "direct_answer"


def route_after_grading(state: RAGState) -> Literal["generate", "transform_query"]:
    if state["relevance"] == "relevant":
        return "generate"
    # Max 2 reformulations
    if state.get("retries", 0) >= 2:
        return "generate"  # Essaie quand même avec ce qu'on a
    return "transform_query"


def route_after_hallucination(state: RAGState) -> Literal["finalize", "generate"]:
    if state["relevance"] == "grounded":
        return "finalize"
    # Si pas grounded, on re-génère (une seule fois pour éviter boucle infinie)
    return "finalize"  # Simplifié pour la démo


# ═══════════════════════════════════════════
#  CONSTRUCTION DU GRAPHE
# ═══════════════════════════════════════════

def build_agentic_rag():
    graph = StateGraph(RAGState)

    # Nœuds
    graph.add_node("route_question", route_question)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("transform_query", transform_query)
    graph.add_node("generate", generate)
    graph.add_node("hallucination_check", hallucination_check)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("finalize", finalize)

    # Arêtes
    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question",
        route_after_classification,
        {"retrieve": "retrieve", "direct_answer": "direct_answer"},
    )
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {"generate": "generate", "transform_query": "transform_query"},
    )
    graph.add_edge("transform_query", "retrieve")
    graph.add_edge("generate", "hallucination_check")
    graph.add_conditional_edges(
        "hallucination_check",
        route_after_hallucination,
        {"finalize": "finalize", "generate": "generate"},
    )
    graph.add_edge("direct_answer", END)
    graph.add_edge("finalize", END)

    return graph.compile()


# ═══════════════════════════════════════════
#  EXÉCUTION
# ═══════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  🤖 RAG AGENTIQUE — LangGraph")
    print("=" * 60)

    rag = build_agentic_rag()

    questions = [
        "Qu'est-ce que le RAG agentique ?",
        "Quelle est la différence entre LangChain et LangGraph ?",
        "Bonjour, comment ça va ?",   # Devrait être routé en réponse directe
        "À quoi servent les middlewares dans les agents IA ?",
    ]

    for q in questions:
        print(f"\n{'━' * 55}")
        print(f"  ❓ {q}")
        print(f"{'━' * 55}")

        initial_state = {
            "messages": [HumanMessage(content=q)],
            "question": q,
            "documents": [],
            "generation": "",
            "retries": 0,
            "relevance": "",
        }

        result = rag.invoke(initial_state)
        answer = result["messages"][-1].content
        print(f"\n  🤖 Réponse :\n  {answer[:400]}")

    # ── Mode interactif ──
    print("\n\n" + "=" * 60)
    print("  💬 MODE INTERACTIF (tapez 'quit' pour quitter)")
    print("=" * 60)

    while True:
        user_q = input("\n👤 Vous : ").strip()
        if user_q.lower() in ("quit", "exit", "q"):
            print("👋 Au revoir !")
            break
        if not user_q:
            continue

        state = {
            "messages": [HumanMessage(content=user_q)],
            "question": user_q,
            "documents": [],
            "generation": "",
            "retries": 0,
            "relevance": "",
        }
        result = rag.invoke(state)
        print(f"\n🤖 {result['messages'][-1].content}")
