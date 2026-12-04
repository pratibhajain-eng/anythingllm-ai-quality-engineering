## LLM-as-a-Judge Evaluation

Implemented a reusable, reference-based LLM evaluation mechanism using the Google Gemini SDK, zero-shot prompting, schema-based structured outputs and Pydantic validation.

### Models

- Application under test: Gemini 2.5 Flash through AnythingLLM.
- Evaluation judge: Gemini 3.5 Flash-Lite through direct API integration.

### Execution Results

| Test Suite | Result |
|---|---|
| Existing framework unit tests | 31/31 passed |
| Controlled judge validation | 6/6 passed |
| Live LLM-based answer evaluation | 3/3 passed |

### Key Finding: Contextual Reasoning

For TC-RAG-002, the deterministic evaluator returned NOT_EVALUATED because its rule-based extractor could not establish the implicit carry-forward decision.

The LLM judge returned PASS, correctly interpreting the answer in the context of the original question and identifying the maximum allowance of 8 days.

### Architectural Benefits

- Reusable evaluation prompts.
- Data-driven evaluation using the existing golden dataset.
- No policy-specific regex extraction required for the LLM judge.
- Structured, machine-readable evaluation results.
- Comparison of multiple evaluation techniques against identical generated responses.

### Known Limitations

- The judge currently evaluates answer correctness, not citation accuracy or evidence faithfulness.
- Six controlled examples are insufficient to establish general judge reliability.
- LLM evaluation introduces additional API costs, latency and potential nondeterminism.
- Judge calibration, bias testing and repeated evaluation remain future improvements.