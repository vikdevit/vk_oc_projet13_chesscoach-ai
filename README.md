# ♟️ ChessCoach AI

**ChessCoach AI** est une application web d'entraînement aux échecs intégrant l'intelligence artificielle. Elle accompagne les joueurs dans leur progression grâce à l'analyse de positions, aux explications pédagogiques, à la recherche documentaire (RAG) et à des recommandations de vidéos.

Le projet associe un moteur d'analyse échiquéenne, un agent IA conversationnel et une interface Angular dans une architecture conteneurisée.

---

## 📋 Sommaire

- Présentation
- Fonctionnalités
- Architecture technique
- Prérequis
- Installation
- Configuration
- Démarrage
- Utilisation
- API
- Architecture RAG
- Persistance des données
- Tests
- Structure du projet
- Sécurité
- Améliorations possibles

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

### Recherche documentaire (RAG)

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

| Composant         | Technologie               | Rôle                                    |
| ----------------- | ------------------------- | --------------------------------------- |
| Frontend          | Angular, TypeScript, SCSS | Interface utilisateur                   |
| Backend           | Python, FastAPI           | API REST                                |
| Agent IA          | LangGraph                 | Orchestration des analyses pédagogiques |
| LLM               | Ollama, Qwen3             | Génération des explications             |
| Embeddings        | Qwen3 Embedding           | Vectorisation documentaire              |
| Base vectorielle  | Milvus                    | Recherche sémantique                    |
| Base documentaire | MongoDB                   | Historique des analyses                 |
| Stockage objet    | MinIO                     | Stockage utilisé par Milvus             |
| Coordination      | etcd                      | Métadonnées et coordination Milvus      |
| Vidéos            | YouTube Data API v3       | Recherche de ressources vidéo           |
| Conteneurisation  | Docker Compose            | Déploiement des services                |

### Schéma général

```yaml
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
