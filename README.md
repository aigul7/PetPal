# PetPal: a multimodal shopping assistant for cats and dogs

Final Project II for the Generative AI Principles course (Multimodal Conversational AI for E-commerce).
I worked on this project alone.

PetPal can look at a photo of your pet or of a product, search a catalog of 5,918 Amazon pet products, read customer reviews, answer safety questions, and plan a full starter kit for a new pet. Every answer is checked by a second model before you see it, and nothing is added to the cart without your approval.

## What is inside

| Part | Notebook | What it does |
|---|---|---|
| 1 | `01_PetPal_Data_Preparation.ipynb` | Loads and cleans Oxford-IIIT Pet (37 breeds) and the Amazon Reviews 2023 Pet Supplies catalog and reviews |
| 2 | `02_PetPal_Embeddings_and_Search.ipynb` | CLIP vs SigLIP 2 embeddings, FAISS search, Recall@1/5/10, UMAP |
| 3 | `03_PetPal_Breed_Classifier_LoRA.ipynb` | Zero-shot breed recognition and LoRA fine-tuning of SigLIP 2, calibration |
| 3b | `03b_PetPal_Vision_Baselines.ipynb` | SVM and ResNet-50 baselines, DeepLabV3 segmentation, CycleGAN robustness test, quantization |
| 4 | `04_PetPal_ReAct_Agent.ipynb` | ReAct agent in LangGraph: 9 tools, Zilliz hybrid search, router, memory, human-in-the-loop, fact checker |
| 4b | `04b_PetPal_Deep_Agent.ipynb` | Deep Agent: planner, parallel sub-agents with `Send`, budget optimizer, critic (reflection), approval |
| 5 | `05_PetPal_Evaluation.ipynb` | Plain RAG vs agent: automatic checks, LLM-as-judge with 3 judges, my own blind scores |
| 6 | `06_PetPal_App_and_Dashboard.ipynb` | Starts the app: FastAPI + React shop, Streamlit chat and Streamlit results dashboard |

Code used by the notebooks and the app:

```
code/
├── petpal_core.py          # the agent (Part 4) as a module: models, tools, graph
└── app/
    ├── server.py           # FastAPI backend (runs agent turns as background jobs)
    ├── deep_agent.py       # the Deep Agent (Part 4b) as a module
    ├── static/index.html   # React shop: catalog, chat, cart, kit builder
    ├── streamlit_chat.py   # Streamlit chat with photo upload
    └── dashboard.py        # Streamlit dashboard with the evaluation results
```

## Main results

- **Retrieval:** SigLIP 2 beats CLIP: text → image Recall@10 0.84 vs 0.46. Hybrid search (dense + BM25) finds the right brand in 97.5% of brand queries (72.5% with dense only).
- **Breeds:** zero-shot CLIP 88.5%, SigLIP 2 95.2%, SigLIP 2 + LoRA 95.6% (only 1.3% of the weights trained). LoRA was the most robust model on CycleGAN-styled photos.
- **Agent vs plain RAG:** overall score 4.78 vs 3.65 (mean of 3 LLM judges); my blind scores 4.2 vs 1.9.
- **Hallucinations:** 10% without the fact checker, 1% with it.
- **Safety:** 100% of medical questions sent to a vet, 100% of safety answers with a source link.

## How to run

1. Put the data and models in a Google Drive folder `PetPal` (Part 1 creates it).
2. Put `code/petpal_core.py` and a zip of the `app` folder (`petpal_app.zip`) in `PetPal/code` on Drive.
3. Add these keys to Colab Secrets: `GROQ_API_KEY`, `GEMINI_API_KEY`, `ZILLIZ_URI`, `ZILLIZ_TOKEN`, `SERPER_API_KEY`. Part 5 also uses `OPENAI_API_KEY` and `OPENROUTER_API_KEY` for the judges.
4. Run the notebooks in order on a Colab T4 GPU. Notebook 6 gives public links to the shop, the Streamlit chat and the dashboard.

No API keys, data or model weights are stored in this repository.

## Models and services

SigLIP 2 and CLIP (Hugging Face), gpt-oss-120b / gpt-oss-20b on Groq (agent and router), Gemini flash-lite (vision and fact checker), Zilliz Cloud (vector database), Serper (web search), LangGraph, FastAPI, React, Streamlit.

## Data sources

- Oxford-IIIT Pet Dataset, Parkhi et al., 2012
- Amazon Reviews 2023, McAuley Lab, UCSD (Hou et al., 2024)
