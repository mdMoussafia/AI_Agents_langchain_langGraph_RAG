"""
Partie 1 - Étape 4 : Agent avec Tools prédéfinis
===================================================
Utilisation de DuckDuckGo, Tavily et PythonREPLTool
fournis par LangChain Community.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ── Tools prédéfinis ──
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_experimental.tools import PythonREPLTool

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ═══════════════════════════════════════════
#  1. DuckDuckGo Search
# ═══════════════════════════════════════════
# Recherche web gratuite, sans clé API
ddg_wrapper = DuckDuckGoSearchAPIWrapper(max_results=3)
ddg_tool = DuckDuckGoSearchRun(api_wrapper=ddg_wrapper)
ddg_tool.name = "duckduckgo_search"
ddg_tool.description = (
    "Recherche sur internet via DuckDuckGo. "
    "Utile pour trouver des informations actuelles sur n'importe quel sujet."
)


# ═══════════════════════════════════════════
#  2. Tavily Search (nécessite TAVILY_API_KEY)
# ═══════════════════════════════════════════
tavily_tool = None
try:
    from langchain_community.tools.tavily_search import TavilySearchResults
    tavily_tool = TavilySearchResults(max_results=3)
    tavily_tool.name = "tavily_search"
    tavily_tool.description = (
        "Recherche avancée via Tavily. Fournit des résultats structurés "
        "avec résumés. Utile pour des recherches approfondies."
    )
    print("✅ Tavily configuré avec succès")
except Exception as e:
    print(f"⚠️  Tavily non disponible ({e}). Continuons sans.")


# ═══════════════════════════════════════════
#  3. PythonREPLTool
# ═══════════════════════════════════════════
# ⚠️  Exécute du vrai code Python — attention en production !
python_repl = PythonREPLTool()
python_repl.name = "python_repl"
python_repl.description = (
    "Interpréteur Python. Permet d'exécuter du code Python arbitraire. "
    "Utile pour les calculs complexes, la manipulation de données, "
    "ou la génération de graphiques. L'entrée doit être du code Python valide. "
    "Pour afficher un résultat, utilise print(...)."
)


# ── Assembler les tools ──
tools = [ddg_tool, python_repl]
if tavily_tool:
    tools.append(tavily_tool)

print(f"\n🔧 Tools disponibles : {[t.name for t in tools]}")


# ── Prompt ──
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es un assistant puissant avec accès à des outils de recherche web "
     "et un interpréteur Python. "
     "Utilise DuckDuckGo ou Tavily pour les recherches internet. "
     "Utilise Python REPL pour les calculs ou le code. "
     "Réponds en français."),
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
    max_iterations=5,
)

# ── Test ──
if __name__ == "__main__":
    print("=" * 60)
    print("  AGENT AVEC TOOLS PRÉDÉFINIS")
    print("=" * 60)

    # Test DuckDuckGo
    print("\n🦆 Test DuckDuckGo :")
    r1 = agent_executor.invoke({
        "input": "Cherche sur internet les dernières nouveautés de LangChain en 2024."
    })
    print(f"✅ {r1['output'][:300]}...")

    # Test PythonREPL
    print("\n🐍 Test Python REPL :")
    r2 = agent_executor.invoke({
        "input": "Utilise Python pour calculer les 10 premiers nombres de Fibonacci "
                 "et affiche-les sous forme de liste."
    })
    print(f"✅ {r2['output']}")

    # Test combiné
    print("\n🔀 Test combiné :")
    r3 = agent_executor.invoke({
        "input": "Cherche la population du Maroc et de la France, "
                 "puis utilise Python pour calculer le ratio population France / Maroc."
    })
    print(f"✅ {r3['output']}")
