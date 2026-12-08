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

## Test Execution and Reporting

### Install Additional Dependencies

```bash
python -m pip install google-genai pytest-html Jinja2
```

### Execute Unit Tests

```bash
make unit
```

Generates `reports/unit_test_report.html`.

Unit tests use mocked dependencies and do not require live LLM API calls.

### Execute AI Evaluation Tests

```bash
make evaluation
```

Generates `reports/ai_evaluation_report.html`.

Each golden question is submitted to AnythingLLM once. The same generated response is evaluated using both deterministic and LLM-based evaluation mechanisms.

### View Reports

```bash
open reports/unit_test_report.html
open reports/ai_evaluation_report.html
```

### Custom AI Evaluation Report

The Jinja2-based HTML report provides:

- Execution summary and test categorization.
- Search and status filters.
- Expected facts, forbidden claims and actual generated responses.
- Retrieved documents and source content.
- Deterministic claim, citation and evidence validation.
- LLM judge verdicts and explanations.
- Side-by-side evaluator comparison.
- Execution duration, logs and failure tracebacks.
- Partial evaluation result preservation when the LLM judge fails.

### Provider Reliability

The Gemini client implements:

- Provider error classification.
- A maximum of three attempts for retryable server errors.
- Exponential backoff.
- Retry logging.
- Custom provider exceptions.

Genuine answer quality failures are not retried.

### Baseline Execution Results — December 8, 2026

| Test Suite | Result |
|---|---|
| Framework unit tests | 41/41 passed |
| Controlled LLM judge validation | 6/6 passed |
| Live combined evaluation | 3/3 passed |

| Evaluation Category | Deterministic | LLM Judge |
|---|---|---|
| Factual retrieval | PASS | PASS |
| Boundary reasoning | NOT_EVALUATED | PASS |
| Abstention | PASS | PASS |

### Known Limitations

- The current golden dataset contains only three questions.
- LLM judge reliability requires further calibration.
- The current judge evaluates answer correctness, not retrieval quality or faithfulness.
- Inconclusive deterministic checks are permitted by the provisional quality gate.
- Reporting currently supports sequential execution.
- Generated reports may contain application data and should be reviewed before external sharing.
- Live evaluation consumes provider API quota.