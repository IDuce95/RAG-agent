# RAG Agent

Chatbot z pamięcią wykorzystujący RAG do odpowiadania na pytania o LangChain.

## Architektura

Projekt składa się z następujących kontenerów Docker:

- **API (FastAPI)** - asynchroniczny backend z LangGraph workflow
- **Frontend (Streamlit)** - interfejs użytkownika
- **Qdrant** - rozproszona baza wektorowa
- **Redis** - semantic cache dla zapytań
- **Kafka** - event streaming dla komunikatów czatu i analityki
- **Zookeeper** - koordynacja klastra Kafka

## Wykorzystane narzędzia

- **FastAPI** - asynchroniczny framework API
- **LangChain** - framework do budowy aplikacji LLM
- **LangGraph** - tworzenie agentów jako grafy stanów
- **OpenAI GPT-4o-mini** - model językowy
- **FAISS** - lokalna baza wektorowa
- **Qdrant** - rozproszona baza wektorowa
- **Redis** - semantic cache z wyszukiwaniem podobieństwa
- **Kafka** - event streaming i message broker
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
# - Redis: http://localhost:6379
# - Kafka: localhost:9093 (zewnętrzne), kafka:9092 (wewnętrzne)
```

## Kafka Event Streaming

System publikuje następujące eventy do Kafka:

- **chat-messages** - Wszystkie wiadomości użytkowników
- **chat-responses** - Odpowiedzi AI wraz z informacją czy użyto RAG
- **rag-queries** - Zapytania do bazy wiedzy wraz z liczbą znalezionych dokumentów

### Uruchomienie Kafka Consumer

```bash
# Uruchom consumer jako osobny serwis (opcjonalnie)
docker compose run --rm api uv run python -m app.kafka_consumer
```
