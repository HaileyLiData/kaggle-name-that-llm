# Name That LLM: public-solution reproduction study

**Hailey Li · December 15–17, 2026**

[Competition](https://www.kaggle.com/competitions/name-that-llm) · [AI workflow case study](https://github.com/HaileyLiData/learning-ai-in-public/tree/main/lauren-tan/case-study-name-that-llm) · [LinkedIn write-up](https://www.linkedin.com/feed/update/urn:li:activity:7539456350830067713/)

## Objective and scope

The task is to identify which of 18 large language models generated a passage. The metric is balanced accuracy (mean recall across classes). This study compares three independently authored public inference pipelines through exact-version reruns on Kaggle.

My original baseline experiments remain in [baselines/](../baselines/); they are separate from this reproduction study. TF-IDF + logistic regression achieved 29.97% local cross-validation balanced accuracy, and RoBERTa-large achieved 33.35% local cross-validation and 0.343 public Kaggle score. These are not controlled ablations of the public solutions below.

## Official results and provenance

| Method | Author / exact version | Author public BA | My public BA | My submission ID |
|---|---|---:|---:|---:|
| Two-stage LoRA + SVM | [Nishant Dahal · V2](https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool?scriptVersionId=359887828) | 0.592 | 0.592 | 59942643 |
| Qwen LoRA + spectral ensemble | [Vladislav Lavrentev · V20](https://www.kaggle.com/code/lightningv08/0-724-glm-pb115-sibling-odds-qwen3-8-27b?scriptVersionId=363322095) | 0.661 | 0.661 | 59943614 |
| GLM likelihood + GPT variant scoring | [Saner Turhaner · V1](https://www.kaggle.com/code/sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm?scriptVersionId=381059189) | 0.734 | 0.733 | 59985717 |

A and B match at displayed precision. C differs by 0.001; the cause was not established. All three reruns reached a scored, completed state. The [results CSV](results.csv) records the original and reproduction submission IDs, version IDs, and public scores.

## What the three methods do

**A · Two-stage LoRA + SVM.** The author uses released Qwen LoRA checkpoints associated with public-pool and competition adaptation stages, alongside SVM classification and distribution-balancing post-processing. The study reran the released inference pipeline.

**B · Qwen LoRA + spectral ensemble.** The exact V20 solution combines multiple model components, including Qwen 27B LoRA and spectral features. Its historical dependencies were pinned. A path-only compatibility update was required for the environment; source comparison after reversing the path mapping retained the original inference cell contents.

**C · GLM likelihood + GPT sibling scoring.** The pipeline combines base-model signals with GLM model likelihood comparisons, group-level joint inference, and a Qwen 4B LoRA component for distinguishing closely related GPT variants. The original inference source was pinned to the historical V1 rather than the latest notebook.

These descriptions summarize the authors' approaches; they are not claims of original algorithm development or retraining their checkpoints.

## Reproduction protocol

1. Identify an author's actual scored notebook version, not merely its title or latest revision.
2. Pin released weights and reference assets; audit dependencies and required GPU resources.
3. Keep the original inference choices intact. Review any necessary environment-only adjustment.
4. Treat visible preview rows and partial runs as preflight, not full hidden-set evaluation.
5. Submit the exact-method rerun through Kaggle; record the official submission status and public balanced accuracy.
6. Independently review evidence. Report deviations and blocked attempts rather than silently substituting models.

An earlier intended 0.600 solution was blocked by an unavailable dependency. I explicitly selected the separate 0.592 solution instead. Initial smaller-model demonstrations were rejected and are not included in the final results.

## How to reproduce

Open the exact Kaggle notebook links above. Follow each original author's notebook instructions, dependency versions, access conditions and the competition rules. Use Kaggle's official scoring environment; pin historical versions when making a copy. This repository records the study and provenance, not a self-contained redistribution of the source notebooks. It intentionally omits competition datasets, author weights, external artifacts, credentials and predictions.

The observed submit-to-score times were approximately 26 minutes (A), 7–7.5 hours (B), and 8–8.5 hours (C), including queue and scoring delays. Parallel agent preparation does not establish concurrent GPU execution or a speedup; no controlled timing comparison was performed.

## Credits

The original authors are Nishant Dahal, Vladislav Lavrentev and Saner Turhaner. Their exact notebook links are in the table above. This is a replication and learning study; the original methods and released models remain attributable to their respective authors. See the [companion case study](https://github.com/HaileyLiData/learning-ai-in-public/tree/main/lauren-tan/case-study-name-that-llm) for the pstack-inspired orchestration process and reflection.
