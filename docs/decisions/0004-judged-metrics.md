# 0004: Judged metric semantics

- All judged metrics (faithfulness, answer_relevance, context_relevance, context_recall,
  groundedness, consistency) share one convention: the judge scores 0-10 where HIGH is good.
  For `consistency`, 10 means no contradiction.
- The judge reply parser accepts JSON, fenced JSON, JSON inside prose, and "Score: N" lines, with
  one retry.
- Default thresholds: 0.8 for RAG/hallucination metrics, 0.7 for llm_judge, 0.8 for
  embedding_similarity.
