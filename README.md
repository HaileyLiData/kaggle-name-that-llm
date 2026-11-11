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

## Submissions

| Method | Local CV | Public LB | File |
|--------|----------|-----------|------|
| TF-IDF + LR | 29.97% | - | `baselines/tfidf_baseline_cv0.30.py` |
| RoBERTa-large | 33.35% | **0.343** | `baselines/roberta_submission_lb0.343.ipynb` |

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
