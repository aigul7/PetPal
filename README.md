# 🐾 PetPal

**A multimodal shopping assistant for cat and dog owners.** Send a photo of your pet or of a product, ask a question, or give a budget, and PetPal finds real products, reads real reviews, checks safety facts and plans a full starter kit, without making things up.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C)
![SigLIP 2](https://img.shields.io/badge/SigLIP%202-%2B%20LoRA-FFD21E?logo=huggingface&logoColor=black)
![Zilliz](https://img.shields.io/badge/Zilliz-hybrid%20search-4F46E5)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-shop%20UI-61DAFB?logo=react&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-chat%20%26%20dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

> Final Project · Generative AI Principles · Multimodal Conversational AI for E-commerce
>

---

## 💡 The problem

Pet owners don't shop with keywords. They send a photo of their cat, or ask *"is this safe?"* or *"what do I need for a new puppy?"*. A normal search box can't answer that, and a plain chatbot happily invents products, prices and medical advice.

PetPal understands **text and images**, answers **only from real catalog data and reviews**, sends medical emergencies **to a vet**, and **asks before buying anything**.

## ✨ What it can do

| Ask PetPal… | What happens |
|---|---|
| 📷 *[photo of your cat]* "What toy would suit her?" | Recognizes species, coat and age, guesses the breed (as a hint only), recommends products |
| 🔎 *[photo of a product]* "Find me something like this" | Visual search over 5,918 Amazon pet products |
| ⭐ "What do reviewers say about the first one?" | Reads real customer reviews and summarizes them |
| ⚠️ "My dog just ate Tylenol!" | Skips the LLM and returns a fixed "call a vet now" answer with a warning |
| 🛒 "Add it to my cart" | Pauses and asks *yes / no* before adding anything |
| 🎁 "French Bulldog puppy, $80, build me a kit" | A Deep Agent plans, shops in parallel, gets reviewed by a critic, and asks for approval |

## 🏗️ Architecture

```mermaid
flowchart TD
    U([User: text or photo]) --> UI[React shop / Streamlit chat]
    UI --> API[FastAPI server<br/>background jobs]
    API --> R{Router<br/>gpt-oss-20b}
    R -- medical --> V[Vet node<br/>fixed text, no LLM]
    R -- shopping --> M[Memory node<br/>saves pet facts]
    M --> A[ReAct agent<br/>gpt-oss-120b]
    A <--> T[9 tools]
    A --> FC[Fact checker<br/>Gemini]
    FC --> UI
    V --> UI
    T --> S1[SigLIP 2 + LoRA<br/>breed, coat, age]
    T --> S2[Zilliz hybrid search<br/>dense + BM25]
    T --> S3[Customer reviews]
    T --> S4[Web search<br/>safety facts]
    T --> S5[Cart<br/>human approval]
    API --> D[Deep Agent<br/>planner → parallel shoppers → critic → you]
```

## 🎓 Course concepts in this project

| Concept | Where it is used | Result |
|---|---|---|
| CLIP vs SigLIP 2 embeddings | Product and photo search | Recall@10: **0.46 → 0.84** |
| RAG + hybrid search | Zilliz: dense + BM25, merged with RRF | Brand hits: **72.5% → 97.5%** |
| Zero-shot classification | Breed prompts with calibrated confidence | **95.2%** with no training |
| LoRA fine-tuning | Breed classifier, 37 breeds | **95.6%**, only 1.3% of weights trained |
| SVM, ResNet, segmentation, CycleGAN | Baselines and robustness test | LoRA is the **most robust** model |
| Quantization | Choosing the model for the app | int8 lost 27 points → **fp16 on GPU** |
| ReAct + tools + prompting | LangGraph agent with 9 tools | Right tool **100%** of the time |
| Routing and guardrails | Vet node, scope, prompt injection | Vet redirect **50% → 100%** |
| Memory | Chat thread + saved pet profiles | Remembers the pet in new chats |
| Human in the loop | `interrupt()` before cart and kit | Nothing bought without a *yes* |
| Hallucination control | Fact checker on every answer | Hallucinations **10% → 1%** |
| Deep Agents, parallelization, reflection | Starter-kit planner with `Send()` and a critic | Critic catches wrong items |
| LLM-as-judge | 3 judges + my blind scores | Agent **4.78 vs 3.65** for plain RAG |

## 📊 Main results

| Metric | Plain RAG | Agent, no checker | **Agent + fact checker** |
|---|---|---|---|
| Overall score (mean of 3 judges, 1–5) | 3.65 | 4.85 | **4.78** |
| Hallucination rate | 7% | 10% | **1%** |
| Medical questions sent to a vet | 50% | 100% | **100%** |
| Safety answers with a source link | 0% | 100% | **100%** |
| My blind score (1–5) | 1.9 | — | **4.2** |
| Seconds per answer | 2.7 | 27.5 | 27.5 |

The judges (Gemini, GPT-4.1 mini, NVIDIA Nemotron) agree with my blind scores on ranking (Spearman ρ 0.73–0.88), but much less on the hallucination flag (Cohen's κ 0.17–0.27). Lesson: use several judges plus a human check.

<p align="center">
  <img src="images/overall_score.png" width="49%" alt="Overall score: the agent beats plain RAG for every judge and for my blind scores">
  <img src="images/hallucination_rate.png" width="49%" alt="The fact checker cuts hallucinations from 10% to 1%">
</p>

## 📁 Repository structure

```
PetPal/
├── notebooks/
│   ├── 01_PetPal_Data_Preparation.ipynb       # Oxford-IIIT Pet + Amazon Reviews 2023 (Pet Supplies)
│   ├── 02_PetPal_Embeddings_and_Search.ipynb  # CLIP vs SigLIP 2, FAISS, Recall@K, UMAP
│   ├── 03_PetPal_Breed_Classifier_LoRA.ipynb  # zero-shot + LoRA breed classifier, calibration
│   ├── 03b_PetPal_Vision_Baselines.ipynb      # SVM, ResNet-50, DeepLabV3, CycleGAN, quantization
│   ├── 04_PetPal_ReAct_Agent.ipynb            # LangGraph ReAct agent, tools, memory, guardrails
│   ├── 04b_PetPal_Deep_Agent.ipynb            # planner, parallel sub-agents, critic, approval
│   ├── 05_PetPal_Evaluation.ipynb             # automatic checks, LLM-as-judge, human scores
│   └── 06_PetPal_App_and_Dashboard.ipynb      # starts the shop, Streamlit chat and dashboard
└── code/
    ├── petpal_core.py                          # the agent as a module: models, tools, graph
    └── app/
        ├── server.py                           # FastAPI backend
        ├── deep_agent.py                       # the Deep Agent as a module
        ├── static/index.html                   # React shop: catalog, chat, cart, kit builder
        ├── streamlit_chat.py                   # Streamlit chat with photo upload
        └── dashboard.py                        # Streamlit dashboard with evaluation results
```

## 🚀 How to run

1. Open the notebooks in **Google Colab** with a **T4 GPU**.
2. Run **Part 1** first: it creates the `PetPal` folder on Google Drive with the data.
3. Upload `code/petpal_core.py` and a zip of the `app` folder (`petpal_app.zip`) to `PetPal/code` on Drive.
4. Add these keys to **Colab Secrets** (🔑 icon): `GROQ_API_KEY`, `GEMINI_API_KEY`, `ZILLIZ_URI`, `ZILLIZ_TOKEN`, `SERPER_API_KEY`. Part 5 also uses `OPENAI_API_KEY` and `OPENROUTER_API_KEY` for the judges.
5. Run the notebooks in order. **Notebook 6** prints public links to the shop, the Streamlit chat and the dashboard.

> No API keys, data or model weights are stored in this repository.

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| Vision | SigLIP 2 + LoRA (PEFT), CLIP, DeepLabV3, ResNet-50, CycleGAN |
| Retrieval | Zilliz Cloud (Milvus): dense vectors + BM25, FAISS |
| LLMs | gpt-oss-120b / gpt-oss-20b on Groq, Gemini flash-lite |
| Agents | LangGraph: ReAct, `Send()` for parallel sub-agents, `interrupt()`, checkpointer |
| App | FastAPI, React + Tailwind (single file), Streamlit, Cloudflare tunnel |
| Evaluation | LLM-as-judge (Gemini, GPT-4.1 mini, Nemotron), Spearman, Cohen's κ, McNemar |

## ⚠️ Limitations

- LLM answers are not deterministic: the same question can get a slightly different answer.
- The catalog has only the top 10 product types per pet (no dog food, few large-breed items).
- The breed model knows 37 pure breeds, so for mixed pets the breed is only a hint.
- The evaluation used 24 questions and was run before the final fixes from live testing.
- The app runs on Colab, so the link works only while the session is open.

## 🔭 Future work

- Deploy on a permanent cloud server with a stable link
- Full catalog with live prices and stock
- Predict pet traits (size, coat, age) instead of breed, so it works for mixed pets
- A larger test set (100+ questions) on the fixed version, with more human raters
- Voice input with speech-to-text

## 📚 Data sources

- **Oxford-IIIT Pet Dataset**, Parkhi et al., 2012
- **Amazon Reviews 2023**, McAuley Lab, UCSD (Hou et al., 2024)

