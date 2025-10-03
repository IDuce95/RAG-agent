# RAG Agent

Chatbot z pamięcią wykorzystujący RAG do odpowiadania na pytania o LangChain.

## Architektura

Projekt składa się z trzech kontenerów Docker:

- **API (FastAPI)** - asynchroniczny backend z LangGraph workflow
- **Frontend (Streamlit)** - interfejs użytkownika
- **Qdrant** - rozproszona baza wektorowa

## Wykorzystane narzędzia

- **FastAPI** - asynchroniczny framework API
- **LangChain** - framework do budowy aplikacji LLM
- **LangGraph** - tworzenie agentów jako grafy stanów
- **OpenAI GPT-4o-mini** - model językowy
- **FAISS** - lokalna baza wektorowa
- **Qdrant** - rozproszona baza wektorowa
- **Streamlit** - interfejs użytkownika
- **uv** - zarządzanie pakietami Python
- **Jupyter** - rysowanie grafu
- **Docker** - konteneryzacja

## Uruchomienie

```bash
# Uruchom wszystkie serwisy
docker compose up --build

# Dostęp:
# - Streamlit UI: http://localhost:8501
# - FastAPI: http://localhost:8000
# - Qdrant: http://localhost:6333
```
