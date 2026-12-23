# Question ID / JSON Index Mapping Audit

This audit was re-derived directly from the current source code and `data/raw/1.exam.json`.
It does not rely on the earlier mapping report.

## 1. Numbering rules

### Dataset loading

`src/data_loader.py:10-29` loads the JSON array as a Python list and returns it unchanged.
No question IDs are assigned at load time.

### Main 1-based experiment ID generation

`src/experiment.py:33-34`:

```python
DEMONSTRATION_COUNT = 5
EVALUATION_START_ID = DEMONSTRATION_COUNT + 1
```

`src/experiment.py:84-106`:

```python
demonstrations = list(dataset[:DEMONSTRATION_COUNT])
evaluation = [
    (question_id, question)
    for question_id, question in enumerate(
        dataset[DEMONSTRATION_COUNT:], start=EVALUATION_START_ID
    )
]
```

Therefore:

```text
experiment question_id = JSON 0-based array index + 1
experiment question_id = JSON 1-based array position
JSON 0-based array index = experiment question_id - 1
```

### Few-shot split

- JSON indices `0–4` (positions `1–5`) are Few-shot demonstrations only.
- Evaluation starts at `dataset[5]`, which becomes experiment question ID `6`.
- Evaluation continues through `dataset[99]`, which becomes experiment question ID `100`.
- No evaluation question uses a demonstration index.

### Other relevant code

- `src/agent.py:337-359` uses the same `split_dataset()` function, so the Agent shares the exact same ID mapping.
- `src/audit.py:14` hardcodes `EXCLUDED_QUESTION_IDS = (21, 26, 66)`. These are experiment question IDs, not JSON indices.
- `main.py:38-46` is the older small baseline: it takes `dataset[:num_questions]` and assigns IDs with `enumerate(..., start=1)`, so its IDs are also 1-based.
- `run_experiment.py:46-51` delegates to `src.experiment.run_experiment()`.
- `run_agent.py:40-44` delegates to `src.agent.run_agent_experiment()`.
- `tests/test_agent.py:25-26` explicitly confirms the conversion:

```python
def _question(question_id: int) -> dict:
    dataset = load_dataset(DATA_PATH)
    return dataset[question_id - 1]
```

### CSV verification

The current experiment CSVs were cross-checked against the JSON array:

- Zero-shot, Few-shot, CoT, and Agent CSVs all contain exactly IDs `6–100`.
- Zero-shot row ID `21` has the same `question` text as JSON index `20`.
- Zero-shot row ID `26` has the same `question` text as JSON index `25`.
- Zero-shot row ID `66` has the same `question` text as JSON index `65`.
- Zero-shot row ID `27` has the same `question` text as JSON index `26`.
- Agent ground truth for IDs `21`, `26`, and `66` matches dataset answers at indices `20`, `25`, and `65`.

## 2. Detailed mapping for invalid experiment IDs

| Experiment ID | JSON 0-based index | JSON 1-based position | question_type | answer |
|---:|---:|---:|---|---|
| 21 | 20 | 21 | 最佳选择题 | A |
| 26 | 25 | 26 | 配伍选择题 | C |
| 66 | 65 | 66 | 配伍选择题 | D |

### Experiment ID 21 — JSON index 20

Question:

```text
14. ⽤烯丙基、环丙基甲基或环丁基甲基对吗啡及其类似物的叔胺部分进⾏修饰后，由阿⽚受体激动剂转为拮抗剂，属于阿⽚受体拮抗剂的是（）。
```

Options:

```text
A = ""
B = ""
C = ""
D = ""
E = ""
```

Answer: `A`  
Question type: `最佳选择题`

### Experiment ID 26 — JSON index 25

Question:

```text
83. 结构中引⼊甲磺酰基，通过氢键作⽤增⼤了与酶的结合能⼒，使药效增强的药物是（）。
```

Options:

```text
A = ""
B = ""
C = ""
D = ""
E = ""
```

Answer: `C`  
Question type: `配伍选择题`

### Experiment ID 66 — JSON index 65

Question:

```text
81. 在体外⽆活性，需要在体内⽔解开环发挥活性的药物是（）。
```

Options:

```text
A = ""
B = ""
C = ""
D = ""
E = ""
```

Answer: `D`  
Question type: `配伍选择题`

All three are genuinely missing every option value, so their `invalid_input` status is correct in experiment-ID space.

## 3. Screenshot record: `1.exam.json > {} 26`

VS Code breadcrumbs for arrays use the 0-based JSON array index. Therefore `{} 26` means:

```text
JSON 0-based array index = 26
Experiment question ID = 26 + 1 = 27
JSON 1-based position = 27
```

The corresponding record is experiment ID **27**:

```text
题干：头孢呋⾟钠是⼀种半合成⼴谱抗⽣素，在⽔溶液中易降解，化学结构式如下。其药动学特征可⽤⼀室模型描述，半衰期约为1.1h，给药24h内，90%以上药物以原形从尿中排出。对肝肾功能正常的患者，临床上治疗肺炎时，每⽇三次，每次静脉注射剂量为0.5g。
104. 头孢呋⾟钠的结构属于（）。
```

Options:

```text
A. ⼤环内酯类
B. 四环素类
C. 氨基糖苷类
D. 喹诺酮类
E. β-内酰胺类
```

Answer: `E`  
Question type: `综合分析选择题`

This record is **not** the previously invalid experiment question ID 26.

| Item | JSON index | Experiment ID | Question | Options |
|---|---:|---:|---|---|
| Screenshot record | 26 | **27** | `104. 头孢呋⾟钠的结构属于（）。` | A–E non-empty |
| Previously invalid question | 25 | **26** | `83. 结构中引⼊甲磺酰基...` | All empty |

## 4. Off-by-one conclusion

- There is **no off-by-one error in the experiment code**.
- The code consistently uses 1-based experiment question IDs equal to `JSON index + 1`.
- The three invalid IDs `21`, `26`, and `66` are correct experiment IDs.
- Their JSON indices are `20`, `25`, and `65`.
- If the screenshot's `{} 26` is compared directly against experiment question ID `26`, that is the source of an apparent off-by-one confusion: JSON index `26` corresponds to experiment ID `27`, not ID `26`.

## 5. Do the invalid_input findings need to be relocated?

No.

The previous invalid-input findings were made in experiment-ID space:

```text
experiment IDs 21, 26, 66
JSON indices  20, 25, 65
```

Those records genuinely have no non-empty options. Therefore the invalid-input status itself is correct.

However, any narrative that claims “JSON index 26 is invalid” would be wrong: JSON index `26` is experiment ID `27`, a valid question with non-empty options. The invalid question is JSON index `25` / experiment ID `26`.
