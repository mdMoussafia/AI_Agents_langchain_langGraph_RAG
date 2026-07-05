# TP Agents IA — LangChain & LangGraph

## Structure du projet

```
langchain-agents-tp/
├── .env                          # Clés API (ne pas committer)
├── requirements.txt
│
├── partie1/                      # Agents LangChain
│   ├── 01_simple_agent.py        # Agent basique
│   ├── 02_agent_memory.py        # Agent avec mémoire
│   ├── 03_agent_custom_tools.py  # Agent avec tools custom
│   ├── 04_agent_predefined_tools.py  # DuckDuckGo, Tavily, PythonREPL
│   └── 05_agent_middlewares.py   # Middlewares avancés
│
├── partie2/                      # RAG Agentique
│   └── 01_rag_chatbot.py         # Chatbot RAG complet
│
├── partie3/                      # LangGraph
│   ├── 01_langgraph_basics.py    # Bases de LangGraph
│   └── 02_agentic_rag_langgraph.py  # RAG agentique LangGraph
│
└── data/                         # Documents pour le RAG
    └── sample.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

1. Copiez votre clé OpenAI dans `.env`
2. (Optionnel) Ajoutez une clé Tavily pour les recherches avancées

## Exécution

```bash
# Partie 1
python partie1/01_simple_agent.py

# Partie 2
python partie2/01_rag_chatbot.py

# Partie 3
python partie3/02_agentic_rag_langgraph.py
```
