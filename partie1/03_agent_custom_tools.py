"""
Partie 1 - Étape 3 : Agent avec des Tools custom
===================================================
Les Tools sont des fonctions que l'agent peut appeler
pour interagir avec le monde extérieur.
"""

import os
import math
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ═══════════════════════════════════════════
#  DÉFINITION DES TOOLS CUSTOM
# ═══════════════════════════════════════════

@tool
def calculer(expression: str) -> str:
    """Évalue une expression mathématique Python.
    Exemples : '2 + 3', 'math.sqrt(16)', '10 ** 2', 'math.pi * 5**2'
    """
    try:
        # Contexte sûr limité à math
        allowed = {"math": math, "abs": abs, "round": round, "min": min, "max": max}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Résultat : {result}"
    except Exception as e:
        return f"Erreur de calcul : {e}"


@tool
def date_actuelle() -> str:
    """Retourne la date et l'heure actuelles."""
    now = datetime.now()
    return now.strftime("Nous sommes le %d/%m/%Y, il est %H:%M:%S")


@tool
def convertir_temperature(valeur: float, de_unite: str) -> str:
    """Convertit une température entre Celsius et Fahrenheit.
    de_unite doit être 'C' (Celsius vers Fahrenheit) ou 'F' (Fahrenheit vers Celsius).
    """
    if de_unite.upper() == "C":
        result = valeur * 9 / 5 + 32
        return f"{valeur}°C = {result:.1f}°F"
    elif de_unite.upper() == "F":
        result = (valeur - 32) * 5 / 9
        return f"{valeur}°F = {result:.1f}°C"
    else:
        return "Unité non reconnue. Utilisez 'C' ou 'F'."


@tool
def chercher_mot(texte: str, mot: str) -> str:
    """Recherche un mot dans un texte et compte ses occurrences."""
    count = texte.lower().count(mot.lower())
    if count > 0:
        return f"Le mot '{mot}' apparaît {count} fois dans le texte."
    return f"Le mot '{mot}' n'a pas été trouvé dans le texte."


# ── Liste des tools ──
tools = [calculer, date_actuelle, convertir_temperature, chercher_mot]

# ── Prompt ──
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es un assistant doté d'outils. Utilise-les quand c'est pertinent. "
     "Réponds toujours en français."),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# ── Agent ──
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
)

# ── Test ──
if __name__ == "__main__":
    print("=" * 60)
    print("  AGENT AVEC TOOLS CUSTOM")
    print("=" * 60)

    tests = [
        "Quelle est la date et l'heure actuelles ?",
        "Calcule la racine carrée de 256 puis multiplie le résultat par pi.",
        "Convertis 37.5 degrés Celsius en Fahrenheit.",
        "Combien de fois le mot 'agent' apparaît dans le texte : "
        "'Un agent IA est un agent autonome. L'agent utilise des tools.'",
    ]

    for q in tests:
        print(f"\n{'─' * 50}")
        print(f"❓ {q}")
        result = agent_executor.invoke({"input": q})
        print(f"✅ {result['output']}")
