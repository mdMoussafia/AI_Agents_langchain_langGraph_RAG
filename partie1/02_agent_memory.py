"""
Partie 1 - Étape 2 : Agent avec Mémoire
=========================================
La mémoire permet à l'agent de se souvenir du contexte
de la conversation au fil des échanges.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

# ── LLM ──
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ── Prompt avec un placeholder pour l'historique ──
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es un assistant IA avec de la mémoire. "
     "Tu te souviens de tout ce que l'utilisateur t'a dit. "
     "Réponds en français."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# ── Agent ──
agent = create_openai_tools_agent(llm, tools=[], prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=[], verbose=True)

# ── Stockage des sessions de mémoire ──
store = {}


def get_session_history(session_id: str):
    """Retourne l'historique de la session, en crée un si nécessaire."""
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


# ── Agent avec mémoire persistante par session ──
agent_with_memory = RunnableWithMessageHistory(
    agent_executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

# ── Test ──
if __name__ == "__main__":
    print("=" * 60)
    print("  AGENT AVEC MÉMOIRE")
    print("=" * 60)

    config = {"configurable": {"session_id": "session-demo"}}

    # Tour 1 : l'agent apprend le nom
    r1 = agent_with_memory.invoke(
        {"input": "Bonjour, je m'appelle Youssef et je suis ingénieur IA."},
        config=config,
    )
    print(f"\n🤖 {r1['output']}")

    # Tour 2 : l'agent doit se souvenir
    r2 = agent_with_memory.invoke(
        {"input": "Comment je m'appelle et quel est mon métier ?"},
        config=config,
    )
    print(f"\n🤖 {r2['output']}")

    # Tour 3 : question de suivi
    r3 = agent_with_memory.invoke(
        {"input": "Quels outils me recommandes-tu pour mon travail ?"},
        config=config,
    )
    print(f"\n🤖 {r3['output']}")

    print("\n📝 Historique stocké :")
    for msg in store["session-demo"].messages:
        role = "👤" if msg.type == "human" else "🤖"
        print(f"  {role} {msg.content[:80]}...")
