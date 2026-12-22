# Name That LLM - Kaggle Competition

Multi-class classification to identify which of 18 frontier LLMs generated a given text.

## Competition Info

| Item | Details |
|------|---------|
| Task | 18-class LLM text classification |
| Metric | Balanced Accuracy |
| Prize | $50,000 |
| Deadline | 2027-01-13 |
| Competition | [Kaggle Link](https://www.kaggle.com/competitions/name-that-llm) |

## Original Baseline Experiments

| Method | Local CV | Public LB | File |
|--------|----------|-----------|------|
| TF-IDF + LR | 29.97% | - | `baselines/tfidf_baseline_cv0.30.py` |
| RoBERTa-large | 33.35% | **0.343** | `baselines/roberta_submission_lb0.343.ipynb` |

## Public Solution Reproduction (December 2026)

Separate from the original baselines above, I reran three independently authored public inference solutions with their exact versions and released artifacts.

| Public solution | Author BA | My rerun BA |
|---|---:|---:|
| Two-stage LoRA + SVM | 0.592 | 0.592 |
| Qwen LoRA + spectral ensemble | 0.661 | 0.661 |
| GLM likelihood + GPT variant scoring | 0.734 | 0.733 |

[Read the technical reproduction report](./reproduction/) for original authors, pinned versions, official submission IDs, methodology and limitations. [Read the companion AI workflow case study](https://github.com/HaileyLiData/learning-ai-in-public/tree/main/lauren-tan/case-study-name-that-llm) for the pstack-inspired agent workflow and reflection.

## Project Structure

```
├── README.md
├── analysis/
│   ├── 01_eda_data_exploration.py
│   └── 02_brand_confusion_analysis.py
└── baselines/
    ├── tfidf_baseline_cv0.30.py
    └── roberta_submission_lb0.343.ipynb
```

## Models (18 classes)

| Vendor | Models |
|--------|--------|
| Anthropic | claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5 |
| Google | gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash |
| OpenAI | gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra |
| ZAI | glm-5.3, glm-5.3-flash |
| Moonshot | kimi-k3 |
| Qwen | qwen3.8-max |

## Key Findings

- Must use `GroupKFold` by `prompt_id` (test prompts differ from train)
- Semicolon usage is a strong feature: Moonshot >> OpenAI >> others
- Same-vendor models are hard to distinguish (e.g., gpt-5.6-luna/sol/terra)
