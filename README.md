
# ♟️ ChessCoach AI – Intelligent Chess Opening Assistant

**ChessCoach AI** is an AI-powered chess opening learning assistant designed to help players understand opening theory, explore variations, evaluate positions, and access educational resources.

This project is developed as part of the **OpenClassrooms AI Engineer training program**, in response to a Proof of Concept (POC) assignment.

## 🎯 Project Objectives

The objective is to build an intelligent assistant combining chess-specific tools and AI technologies to provide reliable, contextual, and educational explanations.

The application aims to:

- Identify chess openings from a board position.
- Retrieve opening theory and statistical information.
- Evaluate positions using Stockfish.
- Retrieve relevant chess knowledge using Retrieval-Augmented Generation (RAG).
- Find educational video resources.
- Explain chess concepts through a conversational AI agent.

## 🏗️ Architecture

| Component | Technology |
|:---|:---|
| Frontend | Angular, ngx-chessboard |
| Backend API | Python 3.12, FastAPI |
| AI orchestration | LangGraph |
| Chess engine | Stockfish, python-chess |
| Opening database | Lichess Opening Explorer |
| Vector database | Milvus |
| Document database | MongoDB |
| Video resources | YouTube Data API |
| Containerization | Docker Compose |
| Development environment | uv |

## 📁 Project Structure

```text
.
├── backend/          # FastAPI application and AI services
├── frontend/         # Angular application
├── mcp-server/       # Planned MCP server for video resources
├── data/             # Data documentation
├── docs/             # Architecture and feasibility studies
├── infrastructure/   # Database configuration
├── scripts/          # Utility scripts
├── docker-compose.yml
├── .env.example
└── README.md
```

## 🚀 Getting Started

### Prerequisites

Make sure you have the following tools installed:

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- [Docker](https://www.docker.com/)
- Docker Compose

### Backend Setup

Clone the repository and navigate to the backend directory:

```bash
cd backend
```

Install the project dependencies:

```bash
uv sync
```

Start the FastAPI application:

```bash
uv run uvicorn chesscoach_api.main:app \
  --app-dir src \
  --host 0.0.0.0 \
  --port 8000
```

The API documentation is available at:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Health Check

To verify that the backend is running correctly:

```bash
curl http://localhost:8000/api/v1/healthcheck
```

## ⚙️ Configuration

Copy the example environment file:

```bash
cp .env.example .env
```

Adjust the configuration variables according to your local environment.

**Security:** Never commit credentials, API keys, or personal secrets to the Git repository.

## 📊 Development Status

**Current milestone: Initial Backend Foundation**

- [x] Git repository initialized
- [x] Python environment configured with uv
- [x] FastAPI application initialized
- [x] Basic API endpoints implemented
- [x] Local API startup verified
- [x] Docker deployment (FastAPI container successfully built and tested)
- [ ] Chess analysis integration
- [ ] LangGraph agent
- [ ] RAG pipeline with Milvus
- [ ] MongoDB persistence
- [ ] Angular frontend
- [ ] YouTube integration
- [ ] MCP video search prototype

## 🗺️ Roadmap

The project will progressively evolve through the following stages:

1. **Backend Foundation:** Establish the API and development environment.
2. **Chess Intelligence:** Integrate Stockfish and Lichess Opening Explorer.
3. **AI Agent:** Implement conversational orchestration with LangGraph.
4. **Knowledge Retrieval:** Build the RAG pipeline using Milvus.
5. **Data Persistence:** Integrate MongoDB.
6. **Frontend Development:** Build the Angular user interface.
7. **Educational Resources:** Integrate YouTube search and MCP capabilities.
8. **Deployment:** Containerize and deploy the complete application.

## 📜 License

To be determined.

