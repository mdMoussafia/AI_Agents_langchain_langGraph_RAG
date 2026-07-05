"""
Partie 3 - Étape 1 : Bases de LangGraph
==========================================
LangGraph modélise les agents comme des graphes d'état.
Chaque nœud est une fonction, les arêtes définissent le flux.
"""

import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ═══════════════════════════════════════════
#  DÉMO 1 : Graphe simple (chatbot basique)
# ═══════════════════════════════════════════

class ChatState(TypedDict):
    """État du graphe : liste de messages avec réduction automatique."""
    messages: Annotated[list[BaseMessage], add_messages]


def chatbot_node(state: ChatState) -> dict:
    """Nœud chatbot : appelle le LLM avec les messages."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def build_simple_chatbot():
    """Construit un graphe chatbot simple à un seul nœud."""
    graph = StateGraph(ChatState)

    # Ajouter le nœud
    graph.add_node("chatbot", chatbot_node)

    # Définir le flux : START → chatbot → END
    graph.add_edge(START, "chatbot")
    graph.add_edge("chatbot", END)

    return graph.compile()


# ═══════════════════════════════════════════
#  DÉMO 2 : Graphe avec branchement conditionnel
# ═══════════════════════════════════════════

class RouterState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    category: str


def classifier_node(state: RouterState) -> dict:
    """Classe la question en catégorie."""
    last_msg = state["messages"][-1].content
    classify_prompt = (
        f"Classe cette question dans UNE seule catégorie parmi : "
        f"'technique', 'general', 'hors_sujet'. "
        f"Réponds UNIQUEMENT par le mot de la catégorie.\n\n"
        f"Question : {last_msg}"
    )
    response = llm.invoke([HumanMessage(content=classify_prompt)])
    category = response.content.strip().lower()
    print(f"   🏷️  Catégorie détectée : {category}")
    return {"category": category}


def technical_node(state: RouterState) -> dict:
    """Répond aux questions techniques."""
    prompt = (
        "Tu es un expert technique en IA. "
        "Réponds de manière détaillée et technique en français."
    )
    messages = [HumanMessage(content=prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def general_node(state: RouterState) -> dict:
    """Répond aux questions générales."""
    prompt = "Tu es un assistant amical. Réponds simplement en français."
    messages = [HumanMessage(content=prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def fallback_node(state: RouterState) -> dict:
    """Répond quand la question est hors sujet."""
    return {
        "messages": [
            AIMessage(content="Désolé, cette question est hors de mon domaine. "
                              "Je peux vous aider avec des questions techniques ou générales.")
        ]
    }


def route_by_category(state: RouterState) -> str:
    """Fonction de routage conditionnel."""
    cat = state.get("category", "general")
    if "technique" in cat:
        return "technical"
    elif "hors" in cat:
        return "fallback"
    return "general"


def build_router_graph():
    """Construit un graphe avec routage conditionnel."""
    graph = StateGraph(RouterState)

    # Nœuds
    graph.add_node("classifier", classifier_node)
    graph.add_node("technical", technical_node)
    graph.add_node("general", general_node)
    graph.add_node("fallback", fallback_node)

    # Flux
    graph.add_edge(START, "classifier")
    graph.add_conditional_edges(
        "classifier",
        route_by_category,
        {"technical": "technical", "general": "general", "fallback": "fallback"},
    )
    graph.add_edge("technical", END)
    graph.add_edge("general", END)
    graph.add_edge("fallback", END)

    return graph.compile()


# ═══════════════════════════════════════════
#  DÉMO 3 : Graphe avec boucle (agent réflexif)
# ═══════════════════════════════════════════

class ReflectState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    draft: str
    iteration: int


def generate_node(state: ReflectState) -> dict:
    """Génère une première réponse."""
    last_msg = state["messages"][-1].content
    response = llm.invoke([
        HumanMessage(content=f"Écris un court paragraphe sur : {last_msg}")
    ])
    return {"draft": response.content, "iteration": state.get("iteration", 0) + 1}


def critique_node(state: ReflectState) -> dict:
    """Critique et améliore le brouillon."""
    critique_prompt = (
        f"Voici un brouillon :\n\n{state['draft']}\n\n"
        f"Améliore ce texte : corrige les erreurs, enrichis le contenu, "
        f"rends-le plus clair. Retourne UNIQUEMENT le texte amélioré."
    )
    response = llm.invoke([HumanMessage(content=critique_prompt)])
    return {"draft": response.content, "iteration": state["iteration"] + 1}


def should_continue(state: ReflectState) -> str:
    """Décide si on continue à itérer (max 2 itérations)."""
    if state["iteration"] >= 3:
        return "finalize"
    return "critique"


def finalize_node(state: ReflectState) -> dict:
    """Finalise la réponse."""
    return {"messages": [AIMessage(content=state["draft"])]}


def build_reflective_graph():
    """Construit un graphe avec une boucle de réflexion."""
    graph = StateGraph(ReflectState)

    graph.add_node("generate", generate_node)
    graph.add_node("critique", critique_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "generate")
    graph.add_conditional_edges(
        "generate",
        should_continue,
        {"critique": "critique", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "critique",
        should_continue,
        {"critique": "critique", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)

    return graph.compile()


# ═══════════════════════════════════════════
#  EXÉCUTION DES DÉMOS
# ═══════════════════════════════════════════

if __name__ == "__main__":
    # ── Démo 1 : Chatbot simple ──
    print("=" * 60)
    print("  DÉMO 1 : Chatbot LangGraph simple")
    print("=" * 60)

    chatbot = build_simple_chatbot()
    result = chatbot.invoke({"messages": [HumanMessage(content="Qu'est-ce que LangGraph ?")]})
    print(f"\n🤖 {result['messages'][-1].content}")

    # ── Démo 2 : Routeur ──
    print("\n\n" + "=" * 60)
    print("  DÉMO 2 : Routage conditionnel")
    print("=" * 60)

    router = build_router_graph()
    tests = [
        "Comment fonctionne le transformer attention mechanism ?",
        "Raconte-moi une blague.",
        "Quelle est la recette du couscous ?",
    ]
    for q in tests:
        print(f"\n{'─' * 40}")
        print(f"❓ {q}")
        result = router.invoke({
            "messages": [HumanMessage(content=q)],
            "category": "",
        })
        print(f"🤖 {result['messages'][-1].content[:200]}...")

    # ── Démo 3 : Agent réflexif ──
    print("\n\n" + "=" * 60)
    print("  DÉMO 3 : Agent réflexif avec boucle")
    print("=" * 60)

    reflector = build_reflective_graph()
    result = reflector.invoke({
        "messages": [HumanMessage(content="les agents IA autonomes")],
        "draft": "",
        "iteration": 0,
    })
    print(f"\n📝 Texte final (après réflexion) :")
    print(f"   {result['messages'][-1].content}")
