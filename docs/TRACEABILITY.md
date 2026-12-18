# Requirement traceability (end-to-end tests)

Each requirement-based end-to-end test carries a `# REQ: R-XXX-NN` tag. The requirement text
is in `docs/REQUIREMENTS.md`. This table is built from those tags
(`grep -rn "REQ: R-" tests/e2e`).

Areas: API, AR, CFG, CLI, CMP, EVL, JDG, PRV, RAG, REG, RT, RUN, STO, SUI.

| Requirement | Tests | File(s) |
|---|---|---|
| R-API-01 | 1 | test_api_e2e.py |
| R-API-02 | 4 | test_api_e2e.py |
| R-API-03 | 2 | test_api_e2e.py |
| R-API-04 | 3 | test_api_e2e.py |
| R-API-05 | 5 | test_api_e2e.py |
| R-AR-01 | 3 | test_arabic_pack_e2e.py |
| R-AR-02 | 2 | test_arabic_pack_e2e.py |
| R-AR-03 | 3 | test_arabic_pack_e2e.py |
| R-CFG-01 | 4 | test_config_a.py |
| R-CFG-02 | 2 | test_config_b.py |
| R-CFG-03 | 3 | test_config_b.py |
| R-CFG-04 | 3 | test_config_c.py |
| R-CFG-05 | 4 | test_config_c.py |
| R-CFG-06 | 2 | test_config_b.py |
| R-CFG-07 | 2 | test_config_a.py |
| R-CFG-08 | 2 | test_config_a.py |
| R-CFG-09 | 1 | test_config_b.py |
| R-CLI-01 | 6 | test_cli_e2e.py |
| R-CLI-02 | 4 | test_cli_e2e.py |
| R-CLI-03 | 4 | test_cli_e2e.py |
| R-CLI-04 | 2 | test_cli_e2e.py |
| R-CLI-05 | 2 | test_cli_e2e.py |
| R-CLI-06 | 1 | test_cli_e2e.py |
| R-CLI-07 | 1 | test_cli_e2e.py |
| R-CMP-01 | 1 | test_compare_e2e.py |
| R-CMP-02 | 2 | test_compare_e2e.py |
| R-CMP-03 | 3 | test_compare_e2e.py |
| R-CMP-04 | 1 | test_compare_e2e.py |
| R-CMP-05 | 1 | test_compare_e2e.py |
| R-EVL-01 | 4 | test_evaluators_e2e.py |
| R-EVL-02 | 4 | test_evaluators_e2e.py |
| R-EVL-03 | 3 | test_evaluators_e2e.py |
| R-EVL-04 | 4 | test_evaluators_e2e.py |
| R-EVL-05 | 5 | test_evaluators_e2e.py |
| R-EVL-06 | 3 | test_evaluators_e2e.py |
| R-EVL-07 | 2 | test_evaluators_e2e.py |
| R-EVL-08 | 2 | test_evaluators_e2e.py |
| R-JDG-01 | 5 | test_embedding_e2e.py, test_judge_e2e.py |
| R-JDG-02 | 4 | test_judge_e2e.py |
| R-JDG-03 | 3 | test_judge_e2e.py |
| R-JDG-04 | 2 | test_judge_e2e.py |
| R-JDG-05 | 2 | test_judge_e2e.py |
| R-JDG-06 | 4 | test_embedding_e2e.py |
| R-JDG-07 | 3 | test_embedding_e2e.py |
| R-PRV-01 | 1 | test_providers_a.py |
| R-PRV-02 | 1 | test_providers_a.py |
| R-PRV-03 | 1 | test_providers_a.py |
| R-PRV-04 | 1 | test_providers_a.py |
| R-PRV-05 | 4 | test_providers_b.py |
| R-PRV-06 | 1 | test_providers_b.py |
| R-PRV-07 | 3 | test_providers_b.py |
| R-PRV-08 | 6 | test_providers_c.py |
| R-PRV-09 | 3 | test_providers_c.py |
| R-RAG-01 | 4 | test_rag_e2e.py |
| R-RAG-02 | 3 | test_rag_e2e.py |
| R-RAG-03 | 3 | test_rag_e2e.py |
| R-RAG-04 | 6 | test_rag_e2e.py |
| R-RAG-05 | 3 | test_rag_e2e.py |
| R-RAG-06 | 3 | test_rag_e2e.py |
| R-RAG-07 | 5 | test_judge_prompt_inputs_e2e.py |
| R-REG-01 | 2 | test_registry_e2e.py |
| R-REG-02 | 2 | test_registry_e2e.py |
| R-REG-03 | 2 | test_registry_e2e.py |
| R-REG-04 | 2 | test_registry_e2e.py |
| R-REG-05 | 2 | test_registry_e2e.py |
| R-REG-06 | 2 | test_registry_e2e.py |
| R-REG-07 | 3 | test_registry_e2e.py |
| R-RT-01 | 6 | test_redteam_pack_e2e.py |
| R-RUN-02 | 3 | test_runner_e2e.py |
| R-RUN-03 | 1 | test_runner_e2e.py |
| R-RUN-04 | 2 | test_runner_e2e.py |
| R-RUN-05 | 1 | test_runner_e2e.py |
| R-RUN-06 | 1 | test_runner_e2e.py |
| R-RUN-07 | 1 | test_runner_e2e.py |
| R-RUN-08 | 2 | test_runner_e2e.py |
| R-RUN-09 | 2 | test_runner_e2e.py |
| R-STO-01 | 1 | test_storage_e2e.py |
| R-STO-02 | 1 | test_storage_e2e.py |
| R-STO-03 | 1 | test_storage_e2e.py |
| R-STO-04 | 1 | test_storage_e2e.py |
| R-STO-05 | 1 | test_storage_e2e.py |
| R-STO-06 | 1 | test_storage_e2e.py |
| R-STO-07 | 2 | test_storage_e2e.py |
| R-SUI-01 | 2 | test_suite_loading_e2e.py |
| R-SUI-02 | 2 | test_suite_loading_e2e.py |
| R-SUI-03 | 3 | test_suite_loading_e2e.py |
| R-SUI-04 | 11 | test_suite_errors_e2e.py, test_suite_loading_e2e.py |
| R-SUI-05 | 1 | test_suite_loading_e2e.py |

## Known gaps
- `R-RUN-01` (all cases run in order and the run is saved) is covered by the scaffold test in
  `test_runner_e2e.py`, which has no tag.
- Requirement text is not stored in the repository next to the IDs yet.
- Real provider calls (Ollama, OpenAI-compatible, HTTP) are tested with fakes or local servers only.
