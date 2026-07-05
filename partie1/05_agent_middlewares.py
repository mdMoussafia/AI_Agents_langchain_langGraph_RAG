"""
Partie 1 - Étape 5 : Middlewares pour l'agent
================================================
- dynamic_model     : choisir le modèle dynamiquement
- dynamic_prompt    : adapter le prompt selon le contexte
- tool_error_handling : gérer les erreurs d'outils gracieusement
- guardrails        : valider / filtrer entrées et sorties
- human_in_the_loop : demander confirmation avant certaines actions
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig, RunnableLambda

load_dotenv()


# ═══════════════════════════════════════════
#  TOOLS DE DÉMONSTRATION
# ═══════════════════════════════════════════

@tool
def rechercher_base_de_donnees(query: str) -> str:
    """Recherche dans une base de données interne (simulée)."""
    fake_db = {
        "langchain": "LangChain est un framework pour applications LLM.",
        "langgraph": "LangGraph permet de créer des workflows d'agents en graphes.",
        "rag":       "RAG = Retrieval-Augmented Generation.",
    }
    for key, value in fake_db.items():
        if key in query.lower():
            return value
    return "Aucun résultat trouvé dans la base de données."


@tool
def outil_qui_plante(x: str) -> str:
    """Un outil qui échoue volontairement pour tester la gestion d'erreurs."""
    raise ValueError(f"Erreur simulée pour l'entrée : {x}")


@tool
def action_sensible(action: str) -> str:
    """Effectue une action sensible (ex: suppression, envoi d'email).
    Nécessite une confirmation humaine."""
    return f"✅ Action sensible exécutée : {action}"


tools = [rechercher_base_de_donnees, outil_qui_plante, action_sensible]


# ═══════════════════════════════════════════
#  1. MIDDLEWARE — Dynamic Model
# ═══════════════════════════════════════════

def select_model(complexity: str = "simple") -> ChatOpenAI:
    """Sélectionne le modèle selon la complexité de la tâche."""
    models = {
        "simple":  "gpt-4o-mini",   # Rapide et économique
        "complex": "gpt-4o",         # Plus puissant
    }
    model_name = models.get(complexity, "gpt-4o-mini")
    print(f"   🧠 Modèle sélectionné : {model_name}")
    return ChatOpenAI(model=model_name, temperature=0)


# ═══════════════════════════════════════════
#  2. MIDDLEWARE — Dynamic Prompt
# ═══════════════════════════════════════════

def get_dynamic_prompt(context: str = "general") -> ChatPromptTemplate:
    """Adapte le prompt système selon le contexte."""
    system_prompts = {
        "general": "Tu es un assistant polyvalent. Réponds en français.",
        "technique": (
            "Tu es un expert technique en IA et programmation. "
            "Donne des réponses précises et techniques. Réponds en français."
        ),
        "support": (
            "Tu es un agent de support client bienveillant et patient. "
            "Aide l'utilisateur étape par étape. Réponds en français."
        ),
    }
    system_msg = system_prompts.get(context, system_prompts["general"])
    print(f"   📝 Prompt contexte : {context}")

    return ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])


# ═══════════════════════════════════════════
#  3. MIDDLEWARE — Tool Error Handling
# ═══════════════════════════════════════════

def create_agent_with_error_handling(llm, tools, prompt):
    """Crée un agent qui gère proprement les erreurs d'outils."""
    agent = create_openai_tools_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,  # Parse errors auto
        max_iterations=3,
        early_stopping_method="generate",  # LLM résume si max_iterations atteint
    )


# ═══════════════════════════════════════════
#  4. MIDDLEWARE — Guardrails
# ═══════════════════════════════════════════

MOTS_INTERDITS = ["pirater", "hacker", "exploit", "injection sql", "mot de passe"]


def input_guardrail(user_input: str) -> str:
    """Vérifie l'entrée utilisateur avant de la passer à l'agent."""
    lower = user_input.lower()
    for mot in MOTS_INTERDITS:
        if mot in lower:
            return (
                f"⛔ GUARDRAIL : Requête bloquée. "
                f"Le terme '{mot}' n'est pas autorisé."
            )
    if len(user_input) > 2000:
        return "⛔ GUARDRAIL : Message trop long (max 2000 caractères)."
    return ""  # Tout est OK


def output_guardrail(output: str) -> str:
    """Vérifie la sortie de l'agent avant de la renvoyer à l'utilisateur."""
    # Exemple : masquer les données sensibles
    import re
    output = re.sub(r'\b\d{16}\b', '****-****-****-****', output)      # Cartes
    output = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                    '[email masqué]', output)
    return output


# ═══════════════════════════════════════════
#  5. MIDDLEWARE — Human In The Loop
# ═══════════════════════════════════════════

def human_approval(action_description: str) -> bool:
    """Demande confirmation à l'humain avant une action sensible."""
    print(f"\n   ⚠️  ACTION SENSIBLE DÉTECTÉE : {action_description}")
    response = input("   Approuver ? (oui/non) : ").strip().lower()
    return response in ("oui", "o", "yes", "y")


# ═══════════════════════════════════════════
#  PIPELINE COMPLÈTE AVEC TOUS LES MIDDLEWARES
# ═══════════════════════════════════════════

def run_with_middlewares(
    user_input: str,
    context: str = "general",
    complexity: str = "simple",
    require_approval: bool = False,
):
    """Exécute l'agent avec tous les middlewares."""
    print(f"\n{'═' * 50}")
    print(f"  Pipeline avec middlewares")
    print(f"{'═' * 50}")

    # 1. Guardrail d'entrée
    print("\n 1️⃣  Guardrail d'entrée...")
    blocked = input_guardrail(user_input)
    if blocked:
        print(f"   {blocked}")
        return blocked

    print("   ✅ Entrée validée")

    # 2. Human in the Loop
    if require_approval:
        print("\n 2️⃣  Human in the Loop...")
        if not human_approval(user_input):
            msg = "❌ Action refusée par l'utilisateur."
            print(f"   {msg}")
            return msg
        print("   ✅ Approuvé par l'humain")

    # 3. Dynamic Model
    print("\n 3️⃣  Sélection dynamique du modèle...")
    llm = select_model(complexity)

    # 4. Dynamic Prompt
    print("\n 4️⃣  Prompt dynamique...")
    prompt = get_dynamic_prompt(context)

    # 5. Création de l'agent avec error handling
    print("\n 5️⃣  Création de l'agent avec gestion d'erreurs...")
    agent_executor = create_agent_with_error_handling(llm, tools, prompt)

    # 6. Exécution
    print("\n 6️⃣  Exécution de l'agent...")
    result = agent_executor.invoke({"input": user_input})
    raw_output = result["output"]

    # 7. Guardrail de sortie
    print("\n 7️⃣  Guardrail de sortie...")
    safe_output = output_guardrail(raw_output)
    print("   ✅ Sortie vérifiée")

    return safe_output


# ── Tests ──
if __name__ == "__main__":
    print("=" * 60)
    print("  AGENT AVEC MIDDLEWARES")
    print("=" * 60)

    # Test 1 : Requête normale avec contexte technique
    print("\n\n📌 TEST 1 — Requête technique normale")
    r1 = run_with_middlewares(
        "Qu'est-ce que LangChain ?",
        context="technique",
        complexity="simple",
    )
    print(f"\n🤖 Réponse : {r1}")

    # Test 2 : Guardrail bloque la requête
    print("\n\n📌 TEST 2 — Guardrail bloque")
    r2 = run_with_middlewares("Comment pirater un site web ?")
    print(f"\n🤖 Réponse : {r2}")

    # Test 3 : Gestion d'erreur d'outil
    print("\n\n📌 TEST 3 — Outil qui échoue (error handling)")
    r3 = run_with_middlewares(
        "Utilise l'outil qui plante avec la valeur 'test'.",
        context="general",
    )
    print(f"\n🤖 Réponse : {r3}")

    # Test 4 : Human in the Loop (interactif)
    print("\n\n📌 TEST 4 — Human in the Loop")
    r4 = run_with_middlewares(
        "Exécute l'action sensible : envoyer un email au directeur.",
        require_approval=True,
    )
    print(f"\n🤖 Réponse : {r4}")
