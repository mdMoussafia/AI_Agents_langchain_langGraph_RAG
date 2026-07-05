"""
Partie 2 : Chatbot basé sur un RAG Agentique
===============================================
Combine :
- Chargement et indexation de documents
- Recherche sémantique (retrieval)
- Génération augmentée (generation)
- Logique agentique (l'agent décide quand chercher)
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# ═══════════════════════════════════════════
#  ÉTAPE 1 : Charger et indexer les documents
# ═══════════════════════════════════════════

def build_vectorstore(data_dir: str = "data") -> FAISS:
    """Charge les documents, les découpe et crée un index vectoriel."""

    print("📄 Chargement des documents...")
    loader = DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    print(f"   {len(documents)} document(s) chargé(s)")

    # Découpage en chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"   {len(chunks)} chunk(s) créé(s)")

    # Création de l'index vectoriel FAISS
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("   ✅ Index FAISS créé")

    return vectorstore


# Construire le vectorstore au démarrage
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data")
vectorstore = build_vectorstore(DATA_DIR)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


# ═══════════════════════════════════════════
#  ÉTAPE 2 : Créer les tools RAG
# ═══════════════════════════════════════════

@tool
def rechercher_documents(query: str) -> str:
    """Recherche dans la base de connaissances documentaire.
    Utilise cette fonction quand l'utilisateur pose une question
    sur l'IA, LangChain, LangGraph, le RAG ou les agents.
    """
    docs = retriever.invoke(query)
    if not docs:
        return "Aucun document pertinent trouvé."

    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "inconnu")
        results.append(f"[Doc {i} - {source}]\n{doc.page_content}")

    return "\n\n".join(results)


@tool
def lister_sujets_disponibles() -> str:
    """Liste les sujets couverts par la base de connaissances.
    Utilise cette fonction pour savoir de quoi la base documentaire parle.
    """
    all_docs = vectorstore.similarity_search("", k=20)
    topics = set()
    for doc in all_docs:
        # Extraire les mots-clés simples
        for word in doc.page_content.split():
            if len(word) > 6 and word[0].isupper():
                topics.add(word.strip(".,;:()"))
    return f"Sujets disponibles : {', '.join(sorted(topics)[:15])}"


tools = [rechercher_documents, lister_sujets_disponibles]


# ═══════════════════════════════════════════
#  ÉTAPE 3 : Agent RAG avec mémoire
# ═══════════════════════════════════════════

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es un assistant expert qui répond aux questions en se basant sur "
     "une base de connaissances documentaire. "
     "\n\nRègles :"
     "\n- Utilise TOUJOURS l'outil 'rechercher_documents' avant de répondre "
     "à une question factuelle."
     "\n- Si tu ne trouves pas l'information, dis-le clairement."
     "\n- Cite les sources quand c'est possible."
     "\n- Tu peux utiliser 'lister_sujets_disponibles' si l'utilisateur "
     "demande ce que tu connais."
     "\n- Réponds en français."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    max_iterations=5,
)

# Mémoire par session
store = {}


def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


rag_agent = RunnableWithMessageHistory(
    agent_executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)


# ═══════════════════════════════════════════
#  ÉTAPE 4 : Boucle de chat interactive
# ═══════════════════════════════════════════

def chat():
    """Lance une boucle de chat interactive."""
    print("=" * 60)
    print("  🤖 CHATBOT RAG AGENTIQUE")
    print("  Posez vos questions sur la base de connaissances.")
    print("  Tapez 'quit' pour quitter.")
    print("=" * 60)

    config = {"configurable": {"session_id": "rag-session-1"}}

    while True:
        user_input = input("\n👤 Vous : ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("\n👋 Au revoir !")
            break
        if not user_input:
            continue

        result = rag_agent.invoke({"input": user_input}, config=config)
        print(f"\n🤖 Assistant : {result['output']}")


# ── Exécution ──
if __name__ == "__main__":
    # Mode démo automatique
    print("=" * 60)
    print("  🤖 CHATBOT RAG — DÉMO AUTOMATIQUE")
    print("=" * 60)

    config = {"configurable": {"session_id": "demo"}}

    demo_questions = [
        "Quels sujets sont couverts dans ta base de connaissances ?",
        "Qu'est-ce que le RAG ?",
        "Quelle est la différence entre LangChain et LangGraph ?",
        "Qu'est-ce qu'un agent RAG agentique ?",
    ]

    for q in demo_questions:
        print(f"\n{'─' * 50}")
        print(f"👤 {q}")
        result = rag_agent.invoke({"input": q}, config=config)
        print(f"🤖 {result['output']}")

    print("\n\n💬 Lancement du mode interactif...")
    chat()
