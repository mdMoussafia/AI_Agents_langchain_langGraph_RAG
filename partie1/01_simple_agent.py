"""
Partie 1 - Étape 1 : Créer un agent simple avec LangChain
==========================================================
Un agent utilise un LLM pour décider quelles actions entreprendre.
Il observe le résultat de chaque action et décide de la suite.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ── Charger les variables d'environnement ──
load_dotenv()

# ── Initialiser le LLM ──
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ── Définir le prompt de l'agent ──
prompt = ChatPromptTemplate.from_messages([
    ("system", "Tu es un assistant intelligent et serviable. Réponds en français."),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# ── Créer l'agent (sans tools pour l'instant) ──
# Un agent sans tools se comporte comme un simple chatbot
agent = create_openai_tools_agent(llm, tools=[], prompt=prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=[],
    verbose=True,           # Affiche le raisonnement de l'agent
    handle_parsing_errors=True,
)

# ── Tester l'agent ──
if __name__ == "__main__":
    print("=" * 60)
    print("  AGENT SIMPLE - LangChain")
    print("=" * 60)

    questions = [
        "Qu'est-ce qu'un agent IA ?",
        "Donne-moi 3 avantages de LangChain.",
    ]

    for q in questions:
        print(f"\n{'─' * 40}")
        print(f"Question : {q}")
        print(f"{'─' * 40}")
        result = agent_executor.invoke({"input": q})
        print(f"\nRéponse : {result['output']}")
