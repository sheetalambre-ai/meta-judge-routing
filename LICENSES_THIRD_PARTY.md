# Third-Party Models & Datasets Licenses

All models, datasets, and libraries used in this repository are openly available and ethically sourced. Non-commercial datasets are used strictly for academic evaluation and are clearly flagged below.

## Models

| Model ID | Role | License | Commercial Use |
| :--- | :--- | :--- | :--- |
| `MoritzLaurer/deberta-v3-base-mnli-fever-anli` | Tier-1 NLI SLM Judge | MIT | Yes |
| `lytang/MiniCheck-DeBERTa-v3-Large` | Tier-2 Grounded Fact-Check Judge | MIT | Yes |
| `Qwen/Qwen2.5-1.5B-Instruct` | Tier-2 Generative SLM Judge | Apache-2.0 | Yes |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Optional Generative SLM Judge | Apache-2.0 | Yes |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-family relevance feature | Apache-2.0 | Yes |
| `BAAI/bge-small-en-v1.5` | Cross-family bi-encoder feature | MIT | Yes |
| `sentence-transformers/all-MiniLM-L6-v2` | RAG Retriever | Apache-2.0 | Yes |
| `google/flan-t5-base` | RAG Generator | Apache-2.0 | Yes |

## Datasets

| Dataset ID | Task | License | Notes |
| :--- | :--- | :--- | :--- |
| `pminervini/HaluEval` | Hallucination detection (QA, Summarization, Dialogue) | Apache-2.0 | Permissive; paired faithful/hallucinated items grouped to prevent leakage |
| `wandb/RAGTruth-processed` | Real LLM RAG hallucination benchmark | MIT | Permissive; human-annotated |
| `PatronusAI/HaluBench` | Multi-source OOD hallucination evaluation | CC-BY-NC-4.0 | Academic / non-commercial evaluation only |
| `hotpot_qa` (`fullwiki`) | Multi-hop QA RAG correctness | CC-BY-SA-4.0 | Share-alike attribution |
| `squad_v2` | Extractive / unanswerable QA RAG correctness | CC-BY-SA-4.0 | Share-alike attribution |
| `BeIR/scifact` | Scientific claim verification (optional OOD) | CC-BY-NC-2.0 | Academic / non-commercial evaluation only |

## Code Dependencies

See `requirements.txt` and `pyproject.toml`. All dependencies (`torch`, `transformers`, `datasets`, `sentence-transformers`, `scikit-learn`, `lightgbm`, `scipy`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `pytest`) use permissive open-source licenses (BSD/MIT/Apache-2.0).
