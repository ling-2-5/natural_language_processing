# NLP Assignment 2 - Task 1

Zero-shot, Few-shot, Chain-of-Thought, and Self-Verification Agent experiments
for Task 1 (Chinese Pharmacist Qualification Examination) using the DeepSeek
chat API via `langchain-deepseek`.

The remaining assignment methods (Self-consistency, RAG, ToT, ART) are
intentionally not implemented yet.

## Project structure

```text
NLP_Assignment_2/
├── data/
│   └── raw/
│       └── 1.exam.json
├── prompts/
│   ├── zero_shot.txt
│   ├── few_shot.txt
│   ├── cot.txt
│   ├── agent_solver.txt
│   ├── agent_verifier.txt
│   └── agent_revision.txt
├── results/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── llm_client.py
│   ├── prompting.py
│   ├── evaluation.py
│   ├── experiment.py
│   ├── audit.py
│   └── agent.py
├── tests/
│   ├── __init__.py
│   ├── test_offline.py
│   ├── test_few_shot_cot.py
│   ├── test_audit.py
│   └── test_agent.py
├── main.py
├── run_experiment.py
├── audit_results.py
├── run_agent.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Dataset

- Source: `https://NLP-course-cuhksz.github.io/Assignments/Assignment1/task1/data/1.exam.json`
- Saved unchanged at `data/raw/1.exam.json`.
- 100 multiple-choice questions.
- Fields: `question`, `option`, `analysis`, `answer`, `question_type`, `source`.
- `answer` is used only for evaluation. `analysis` and `answer` are never sent
  to the model.
- Fixed split:
  - Questions 1-5 are Few-shot demonstration examples only.
  - Questions 6-100 form the common 95-question evaluation set for all methods.
  - Evaluation IDs retain their original 1-based dataset positions.

## Setup

1. Create and activate a virtual environment (optional but recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Configure the API key:

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` and replace `your_api_key_here` with your real DeepSeek API key.
   `src/config.py` loads the project-root `.env` by absolute path, so it works
   regardless of the current working directory. Never commit `.env`.

## Run experiments

Each method evaluates the same questions 6-100 and writes separate output files:

```powershell
python run_experiment.py --method zero_shot
python run_experiment.py --method few_shot
python run_experiment.py --method cot
```

Expected output files:

- `results/zero_shot_results.csv`, `results/zero_shot_metadata.json`
- `results/few_shot_results.csv`, `results/few_shot_metadata.json`
- `results/cot_results.csv`, `results/cot_metadata.json`

For development, `--limit 3` runs only the first three evaluation questions.
The default is all 95 evaluation questions.

The CSV contains:

`question_id`, `question_type`, `question`, `ground_truth`, `raw_response`,
`predicted_answer`, `is_correct`, `response_time`

`response_time` is measured with `time.perf_counter()` and reported in seconds.
API failures are stored in `raw_response` as `[API ERROR] ...`, marked incorrect,
and counted in the metadata. Empty responses are also preserved and counted.

`main.py` remains the earlier small Zero-shot baseline script; use
`run_experiment.py` for the common 5/95 experiment.

## Few-shot and Chain-of-Thought

- **Few-shot** uses questions 1-5 as demonstrations. Each example includes the
  question type, question text, non-empty options, and correct answer. Official
  analysis is excluded. The actual evaluation question is clearly separated and
  never includes its ground-truth answer.
- **Chain-of-Thought** asks the model to analyze the question and options before
  deciding, then finish with `Final Answer: <letters>`, e.g. `Final Answer: B`
  or `Final Answer: BCDE`. The full raw response is preserved in the CSV.

## Self-Verification Agent

The Agent uses two roles with the same model settings:

1. **Solver** produces an initial answer and concise explanation.
2. **Independent verifier** checks option validity, single/multiple-choice rules,
   explanation support, omissions, and contradictions. It returns
   `Decision: ACCEPT` or `Decision: REVISE` with feedback.

If the verifier says `REVISE`, its feedback is passed into one solver revision.
The Agent makes at most two Solver calls and one Verifier call per question.
Questions 21, 26, and 66 are marked `invalid_input` without any LLM calls
because they have no non-empty options.

```powershell
python run_agent.py
python run_agent.py --limit 3
```

Outputs:

- `results/agent_results.csv`
- `results/agent_metadata.json`

Ground-truth answers and official analysis are never included in Agent prompts
or handed to the verifier.

## Experiment settings

| Setting | Value |
| --- | --- |
| Model | `deepseek-chat` |
| Temperature | `0` |
| Top-p | `1.0` |
| Max tokens | `1024` |

These values come from `.env` and are recorded in the metadata JSON for every
method, along with the evaluation question count, accuracy, and timestamp. If
the API rejects the model name or a parameter, the exact error is reported; no
model or setting is changed automatically.

## Change the number of evaluation questions

For development only, pass `--limit`:

```powershell
python run_experiment.py --method few_shot --limit 3
```

The default runs all 95 evaluation questions.

## Answer extraction

`src/evaluation.py` supports both single-choice and multiple-choice answers.
It handles:

- A bare single answer, with optional whitespace or trailing punctuation.
- Multiple answers such as `BCDE`, `B, C, D, E`, `B、C、D、E`, and
  `答案是 B、C、D、E`. Order and separators are normalized.
- Answers with explanations, e.g. `答案是B`, `answer is C`, `选项：D`.
- Chain-of-Thought final answers in the form `Final Answer: BCDE` or
  `最终答案：D`.
- Invalid or ambiguous responses, which return an empty string and are counted
  as incorrect.

Answers are compared after normalizing to a sorted, unique uppercase letter
string, so `B, C, D, E` matches ground truth `BCDE`.

## Tests

Run the offline tests:

```powershell
python -m unittest discover -s tests -v
```

## Notes

- The model is created once and reused for all questions.
- API errors raise a clear error instead of silently switching providers/models.
- No real API key is stored in source code, logs, or documentation.
- `Brotli>=1.1.0` is required to avoid an `httpx2` decompression incompatibility
  with older Brotli versions when the API returns brotli-compressed responses.

