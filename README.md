# ♟️ ChessCoach AI

**ChessCoach AI** est une application web d'entraînement aux échecs intégrant l'intelligence artificielle. Elle accompagne les joueurs dans leur progression grâce à l'analyse de positions, aux explications pédagogiques, à la recherche documentaire (RAG) et à des recommandations de vidéos.

Le projet associe un moteur d'analyse échiquéenne, un agent IA conversationnel et une interface Angular dans une architecture conteneurisée.

---

## 📋 Sommaire

- [🎯 Présentation](#-présentation)
- [✨ Fonctionnalités](#-fonctionnalités)
  - [Analyse échiquéenne](#analyse-échiquéenne)
  - [Agent pédagogique IA](#agent-pédagogique-ia)
  - [Recherche documentaire RAG](#recherche-documentaire-rag)
  - [Historique des analyses](#historique-des-analyses)
  - [Vidéos pédagogiques](#vidéos-pédagogiques)
- [🏗️ Architecture technique](#️-architecture-technique)
  - [Schéma général](#schéma-général)
- [🧰 Prérequis](#-prérequis)
  - [Modèles Ollama](#modèles-ollama)
- [🚀 Installation](#-installation)
- [⚙️ Configuration](#️-configuration)
- [🐳 Démarrage](#-démarrage)
- [🖥️ Utilisation](#️-utilisation)
  - [Parcours utilisateur](#parcours-utilisateur)
- [🔌 API](#-api)
  - [Endpoints principaux](#endpoints-principaux)
- [🧠 Architecture RAG](#-architecture-rag)
  - [Documents sources](#documents-sources)
  - [Pipeline documentaire](#pipeline-documentaire)
  - [Ingestion des documents](#ingestion-des-documents)
- [💾 Persistance des données](#-persistance-des-données)
- [🧪 Tests](#-tests)
- [📁 Structure du projet](#-structure-du-projet)
- [🔐 Sécurité](#-sécurité)
- [🔭 Améliorations possibles](#-améliorations-possibles)
- [🎓 Contexte du projet](#-contexte-du-projet)

---

## 🎯 Présentation

ChessCoach AI a pour objectif de transformer une analyse échiquéenne en véritable expérience d'apprentissage.

L'application permet au joueur de :

- visualiser une position sur un échiquier interactif ;
- analyser une position et obtenir des recommandations ;
- comprendre les idées stratégiques et tactiques ;
- bénéficier d'explications générées par un agent IA ;
- consulter des ressources pédagogiques issues d'une base documentaire ;
- retrouver son historique d'analyses ;
- découvrir des vidéos YouTube adaptées aux ouvertures étudiées.

L'approche privilégie la compréhension des positions plutôt que la simple indication du meilleur coup.

## ✨ Fonctionnalités

### Analyse échiquéenne

- Échiquier interactif.
- Gestion des coups légaux.
- Navigation dans une partie.
- Annulation et redémarrage d'une séquence.
- Analyse des positions.
- Recommandations de coups et idées stratégiques.

### Agent pédagogique IA

L'agent IA fournit des explications contextualisées à partir de la position analysée.

Il peut notamment proposer :

- une explication de la situation ;
- les idées principales de la position ;
- des recommandations ;
- des pistes de progression ;
- des ressources pédagogiques complémentaires.

### Recherche documentaire RAG

Une architecture RAG (*Retrieval-Augmented Generation*) permet d'enrichir les réponses de l'agent avec des documents spécialisés sur les ouvertures.

Le système comprend :

- le découpage des documents en fragments ;
- la génération d'embeddings ;
- l'indexation vectorielle ;
- la recherche de passages pertinents ;
- l'intégration du contexte documentaire dans le processus pédagogique.

### Historique des analyses

Les analyses sont enregistrées dans MongoDB.

L'historique permet de retrouver les positions précédemment étudiées et les résultats associés.

### Vidéos pédagogiques

L'application intègre un service de recherche de vidéos YouTube afin de proposer des ressources complémentaires sur les ouvertures et les thèmes étudiés.

Une clé YouTube Data API v3 peut être configurée pour activer cette fonctionnalité.

---

## 🏗️ Architecture technique

Le projet repose sur une architecture composée de plusieurs services.

| Composant | Technologie | Rôle |
|---|---|---|
| Frontend | Angular, TypeScript, SCSS | Interface utilisateur |
| Backend | Python, FastAPI | API REST |
| Agent IA | LangGraph | Orchestration des analyses pédagogiques |
| LLM | Ollama, Qwen3 | Génération des explications |
| Embeddings | Qwen3 Embedding | Vectorisation documentaire |
| Base vectorielle | Milvus | Recherche sémantique |
| Base documentaire | MongoDB | Historique des analyses |
| Stockage objet | MinIO | Stockage utilisé par Milvus |
| Coordination | etcd | Métadonnées et coordination Milvus |
| Vidéos | YouTube Data API v3 | Recherche de ressources vidéo |
| Conteneurisation | Docker Compose | Déploiement des services |

### Schéma général

```text
                    UTILISATEUR
                         |
                         v
                FRONTEND ANGULAR
                   Port 8080
                         |
                         v
                  API FASTAPI
                   Port 8000
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
      ANALYSE         AGENT IA       HISTORIQUE
    ÉCHIQUÉENNE       LANGGRAPH       MONGODB
          |              |
          |              v
          |            OLLAMA
          |              |
          |              v
          |         QWEN3 / LLM
          |              |
          |              v
          |          EMBEDDINGS
          |              |
          |              v
          |            MILVUS
          |              |
          |              v
          |         DOCUMENTS RAG
          |
          v
      RECOMMANDATIONS
          |
          v
      VIDÉOS YOUTUBE
```

---

## 🧰 Prérequis

Pour exécuter le projet :

- Git.
- Docker Engine.
- Docker Compose v2.
- Ollama installé sur l'hôte.
- Python 3.12 pour le développement backend.
- Node.js et npm pour le développement frontend.
- Une machine disposant de ressources suffisantes pour exécuter les modèles IA.

### Modèles Ollama

Les modèles utilisés par défaut sont :

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

Vérifier leur disponibilité :

```bash
ollama list
```

Ollama doit être accessible depuis le conteneur backend.

La configuration actuelle du serveur utilise :

```text
http://172.19.0.1:11434
```

Cette adresse correspond à l'environnement Docker du serveur de développement. Elle doit être adaptée si le projet est déployé sur une autre machine.

---

## 🚀 Installation

Cloner le dépôt :

```bash
git clone <URL_DU_DEPOT_GITHUB>
cd vk_oc_projet13_chesscoach-ai
```

Créer le fichier de configuration local :

```bash
cp .env.example .env
```

Modifier ensuite le fichier `.env` avec les paramètres adaptés à l'environnement.

Ne jamais publier ce fichier sur GitHub.

---

## ⚙️ Configuration

Exemple de configuration :

```ini
APP_ENV=development
LOG_LEVEL=info

API_PORT=8000

OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
OLLAMA_TIMEOUT=120

YOUTUBE_API_KEY=
YOUTUBE_MAX_RESULTS=5
YOUTUBE_CACHE_TTL=3600

MINIO_ROOT_USER=your_minio_username
MINIO_ROOT_PASSWORD=replace_with_a_strong_password
```

Les variables réellement utilisées par Docker Compose doivent être cohérentes avec la configuration du serveur.

**Important :** les identifiants MinIO doivent être définis dans `.env`. Ils ne doivent jamais être publiés dans le dépôt.

---

## 🐳 Démarrage

Depuis la racine du projet :

```bash
docker compose up -d --build
```

Vérifier les conteneurs :

```bash
docker compose ps
```

Consulter les journaux :

```bash
docker compose logs -f backend
```

Pour les journaux du frontend :

```bash
docker compose logs -f frontend
```

Pour arrêter les conteneurs sans supprimer les données :

```bash
docker compose stop
```

Pour relancer les services :

```bash
docker compose up -d
```

Ne pas utiliser `docker compose down -v` sur un environnement contenant des données à conserver.

---

## 🖥️ Utilisation

Une fois les services démarrés :

| Service | Adresse |
|---|---|
| Application web | [http://localhost:8080](http://localhost:8080) |
| API backend | [http://localhost:8000](http://localhost:8000) |
| Documentation Swagger | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Documentation ReDoc | [http://localhost:8000/redoc](http://localhost:8000/redoc) |

Depuis une autre machine du réseau, remplacer `localhost` par l'adresse IP du serveur, si les ports sont accessibles.

### Parcours utilisateur

1. Ouvrir l'application ChessCoach AI.
2. Jouer une séquence de coups sur l'échiquier.
3. Demander l'analyse de la position.
4. Consulter les explications de l'agent pédagogique.
5. Explorer les recommandations et les ressources vidéo.
6. Retrouver les analyses précédentes dans l'historique.

---

## 🔌 API

Le backend expose une API REST avec FastAPI.

La documentation interactive est disponible à :

```text
http://localhost:8000/docs
```

### Endpoints principaux

| Endpoint | Fonction |
|---|---|
| `/api/v1/healthcheck` | Vérification de l'état de l'API |
| `/api/v1/agent/history` | Consultation de l'historique |
| `/api/v1/videos/{opening}` | Recherche de vidéos par ouverture |

Exemple de consultation de l'historique :

```bash
curl "http://localhost:8000/api/v1/agent/history?limit=10"
```

Exemple de recherche vidéo :

```bash
curl "http://localhost:8000/api/v1/videos/Sicilian%20Defense"
```

Les autres routes d'analyse et de recherche vectorielle sont consultables dans Swagger.

---

## 🧠 Architecture RAG

Le système RAG permet à l'agent pédagogique de s'appuyer sur une base documentaire spécialisée.

### Documents sources

Les documents pédagogiques sont stockés dans :

```text
backend/data/openings/
```

Ils couvrent notamment :

- Sicilienne ;
- Italienne ;
- Gambit dame refusé ;
- Nimzo-Indienne ;
- Espagnole ;
- Pirc ;
- Anglaise ;
- Française ;
- Caro-Kann ;
- Scandinave.

### Pipeline documentaire

```text
DOCUMENTS MARKDOWN
        |
        v
    CHUNKING
        |
        v
    EMBEDDINGS
        |
        v
      MILVUS
        |
        v
 RECHERCHE SÉMANTIQUE
        |
        v
 CONTEXTE POUR L'AGENT
        |
        v
 EXPLICATION PÉDAGOGIQUE
```

### Ingestion des documents

Le script d'ingestion est disponible ici :

```text
backend/scripts/ingest_openings.py
```

Il permet de préparer et d'indexer les documents pédagogiques dans la base vectorielle.

L'exécution doit être effectuée dans un environnement où les dépendances Python, Ollama et Milvus sont accessibles.

---

## 💾 Persistance des données

La persistance est assurée par des volumes montés depuis l'hôte.

| Service | Répertoire de stockage dans le projet serveur |
|---|---|
| MongoDB | `/mnt/data/vk_oc_projet13_chesscoach-ai/mongodb` |
| etcd | `/mnt/data/vk_oc_projet13_chesscoach-ai/etcd` |
| MinIO | `/mnt/data/vk_oc_projet13_chesscoach-ai/minio` |
| Milvus | `/mnt/data/vk_oc_projet13_chesscoach-ai/milvus` |

Ces répertoires contiennent les données persistantes des services.

Ils ne doivent pas être intégrés au dépôt GitHub.

Sur une nouvelle installation, adapter les chemins de volumes dans `docker-compose.yml` en fonction du système hôte.

Il est recommandé de réaliser régulièrement des sauvegardes des bases de données et des index.

---

## 🧪 Tests

Les tests backend utilisent pytest.

Depuis la racine du dépôt :

```bash
backend/.venv/bin/python -m pytest backend/tests -q
```

Pour exécuter les principaux tests de l'agent, de l'analyse et du service vidéo :

```bash
backend/.venv/bin/python -m pytest \
  backend/tests/test_analyzer.py \
  backend/tests/test_agent_graph.py \
  backend/tests/test_youtube_service.py -q
```

Les tests couvrent notamment :

- l'analyse échiquéenne ;
- le graphe de l'agent ;
- les explications pédagogiques ;
- le fournisseur Ollama ;
- l'historique MongoDB ;
- le découpage documentaire ;
- les embeddings ;
- la recherche vectorielle ;
- le service vidéo.

Pour installer les dépendances backend dans un environnement de développement, se référer à `backend/pyproject.toml` et `backend/uv.lock`.

---

## 📁 Structure du projet

```text
vk_oc_projet13_chesscoach-ai/
│
├── backend/
│   ├── src/
│   │   └── chesscoach_api/
│   │       ├── agent/
│   │       │   ├── educational_node.py
│   │       │   ├── graph.py
│   │       │   ├── prompts.py
│   │       │   └── state.py
│   │       │
│   │       ├── api/
│   │       │   └── routes/
│   │       │
│   │       ├── core/
│   │       ├── rag/
│   │       ├── schemas/
│   │       ├── services/
│   │       └── main.py
│   │
│   ├── data/
│   │   └── openings/
│   │
│   ├── scripts/
│   │   └── ingest_openings.py
│   │
│   ├── tests/
│   ├── Dockerfile
│   ├── pyproject.toml
│   └── uv.lock
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   └── app/
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── angular.json
│   └── package.json
│
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## 🔐 Sécurité

Quelques règles importantes :

- Ne jamais versionner `.env`.
- Ne jamais publier de clés API.
- Ne pas intégrer les mots de passe MongoDB, MinIO ou autres services dans le code.
- Utiliser des mots de passe forts en production.
- Limiter l'exposition réseau des services internes.
- Sauvegarder régulièrement les données persistantes.
- Ne pas supprimer les volumes Docker contenant des données utiles.

Le fichier `.env.example` fournit uniquement des valeurs d'exemple.

---

## 🔭 Améliorations possibles

Plusieurs évolutions peuvent être envisagées :

- enrichissement de la base documentaire échiquéenne ;
- amélioration des explications tactiques et stratégiques ;
- personnalisation du parcours d'apprentissage ;
- suivi de la progression du joueur ;
- ajout de nouvelles ouvertures et variantes ;
- amélioration de la pertinence des recommandations vidéo ;
- mise en place d'une suite de tests frontend ;
- automatisation de l'intégration et du déploiement continus.

---

## 🎓 Contexte du projet

Projet réalisé dans le cadre du parcours **OpenClassrooms – Développeur en Intelligence Artificielle**.

L'objectif est de concevoir une application intégrant plusieurs briques d'intelligence artificielle dans un produit fonctionnel :

- orchestration d'agents IA ;
- génération de réponses avec un LLM ;
- recherche augmentée par récupération documentaire (RAG) ;
- embeddings et base vectorielle ;
- API backend ;
- interface web ;
- persistance des données ;
- déploiement conteneurisé.

---

**ChessCoach AI — Comprendre le jeu, progresser à chaque coup.**
