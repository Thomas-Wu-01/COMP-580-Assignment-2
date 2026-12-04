# MinHash for Efficient Agent Trajectories

## Experimental scope

We evaluated `gemini-3.5-flash-lite` with seed 580 under four configurations: baseline, task-level reuse, content-level reuse, and both mechanisms combined. The selected datasets were `tickets`, `bugs`, `docs`, `citations`, `hosts`, `configs`, `code`, and `logs`. The fixed prompt, tools, model, task order, and execution budgets were held constant. The agent could see only staged public task data; hidden labels were never staged or used. Every reported correctness result is the original verifier's PASS/FAIL verdict.

The experiment produced 86 completed evaluations (74 PASS, 12 FAIL). The primary comparison uses the 18 tasks from `tickets`, `configs`, `bugs`, `citations`, `hosts`, and `code` that completed in all four configurations. This intersection avoids comparing different task populations. `docs` completed baseline and task-only runs (five tasks each), and `logs` completed baseline and task-only runs (two tasks each). **Only 6 of the 8 selected datasets therefore have four-way results**: the content and combined configurations for `docs` and `logs` are missing, and no four-way claim uses either dataset. The final scope is 86 rather than the planned 100 evaluations because the Gemini free-tier daily request quota (500 requests) was exhausted. When this report was finalized, the provider was still refusing requests: the last run, on 2026-12-04, ended with HTTP 429 for that daily quota. The missing runs were not attempted, and nothing was estimated or imputed for them. The offline threshold analysis below covers all ten datasets because it needs no model calls.

## Methodology

### MinHash and LSH

Text is NFKC-normalized, case-folded, tokenized into Unicode alphanumeric words, and represented as a set of consecutive three-word shingles. Each signature contains exactly 128 coordinates. Shingles and the 128 universal-hash coefficients are derived deterministically with SHA-256; coordinates use the field `2^61-1`. LSH uses 64 bands of two rows. MinHash retrieves candidates; it does not decide equivalence by itself.

### Task-level reuse

Each dataset has a public-field, answer-critical identity gate after LSH retrieval. For example, tickets require normalized product, error code, platform, and an order-sensitive story fingerprint to match; citations normalize all five graded bibliographic fields; corpus tasks require scenario, question kind, and target. Conflicting verified answers make a match ambiguous and prevent reuse. Runtime answers enter the index only after the original verifier passes them. The task threshold is 0.90.

### Content-level reuse

Eligible `read_file`, `grep`, and `list_files` outputs of at least 600 characters are indexed within one trajectory at threshold 0.85. Every complete output returned to the model carries an unambiguous reference ID. A later output is replaced only by an exact, reversible line delta against an earlier complete output and only if it saves at least 120 characters. References are invalidated after context compaction; error outputs, write acknowledgements, short outputs, and unsafe/unprofitable candidates fall back to the original result.

### Execution and metrics

The fixed safety budgets were 120 turns, 40 provider requests, 500,000 cumulative input tokens, 180 active seconds, and 900 wall-clock seconds per task. Runs used concurrency 2 and a shared 12 RPM limiter. After a confirmed provider TPM interruption, the runner correction added a shared rolling 200,000-token safety window (80% of the 250,000 TPM tier), atomic request/token reservations, usage reconciliation, and persistent daily accounting. That window governed only the 22 evaluations recorded after the correction: all `code` and `hosts` rows, the `logs` baseline and task rows, and `citations` content. The 64 earlier evaluations ran at 12 RPM with no token window, and the `tickets` and `configs` series also had no local daily ceiling (`--requests-per-day 0`). The limiter only paces requests: it changes quota waiting, not the task budgets, prompts, or reuse decisions. Rate-limit waiting is included in recorded elapsed time but excluded from recorded active time.

What the recorded times include is stated once, under "Timing boundary of the reported times" in Results.

The original repository provenance recorded for the pilot was commit `a7c5076fec5150934565adb228411b19070070d3`; Spartacus was commit `711db625b3513a34c6521010ea64a35635825b5a`. The optimization algorithms remained frozen. Before the rate-limiter correction, the hashes were `minhash.py` `9a583a53bab621f0abd2c1c9bb18328fe9770c4c169b2c7d45524992f816780b`, `policy.py` `bb7c9a0d211a534a41a411085a738bc0a2ee182ff3d6ad65cee07788f8638173`, and `content.py` `9e0af1f90143108e1af64409869bf845acaafe42d80054fc5fa93685041ca294`. Afterwards, `minhash.py` and `content.py` kept those hashes. `policy.py`, which then also contained the experiment runner, became `b04ffab26d34be3d00e41199291f29f6943c1f2908c5f485e4876b16a9ef428c` because its runner and shared limiter changed; its MinHash retrieval and task-reuse policy did not. The 64 evaluations preserved from before the correction (all `tickets`, `configs`, `bugs` and `docs` rows, plus `citations` baseline, task and combined) were recorded with the pre-correction files; the other 22 were recorded with the post-correction files.

After the experiments, the runner, rate limiter and command line moved out of `policy.py` into `assignment2/runner.py`, so `policy.py` now holds only task-level reuse. The moved reuse code is byte-identical (352 lines), the unit tests pass, and the offline analysis outputs are unchanged. `python -m assignment2.policy experiment ...` still works and forwards to `python -m assignment2.runner experiment ...`. The runner then gained the end-to-end timing described in Results; this affects only future runs. Final submitted hashes: `minhash.py` `9a583a53bab621f0abd2c1c9bb18328fe9770c4c169b2c7d45524992f816780b`, `policy.py` `39dc58dba6c0c05c98ae2138fa9b1c507eceb8b9e35f562d1823dd4d0c11572b`, `content.py` `9e0af1f90143108e1af64409869bf845acaafe42d80054fc5fa93685041ca294`, and `runner.py` `2f4470c8d057931a5b0c11ad8cfd3294b2d1f8172d67ac8eeac59da062f3e4b4`.

## Results

### Timing boundary of the reported times

All recorded times in this report use the boundary of the original runs, which is **not a complete end-to-end measurement**:

- **Model-executed task:** the timer started after public task staging and stopped after the verifier. Staging is excluded; the verifier, rate-limit waiting, model calls and content processing are included.
- **Task-reuse hit:** `elapsed_seconds` is only the MinHash lookup. Staging the task and running the verifier on the reused answer were not timed.
- **Reuse miss:** the lookup ran outside the task timer and is reported separately.
- **Index construction:** timed once per dataset/configuration series, outside every task.

Recorded task and combined time savings therefore leave out some real per-task cost: staging for every task, the verifier subprocess for reuse hits, and the lookup for misses. These costs were not measured, so their size is not estimated here. Staging and reuse-verifier durations were not kept for these runs, and the rows are left as recorded rather than corrected after the fact. Index, lookup and content-processing costs are shown together under "Computational overhead versus savings". The runner now times new runs end to end: lookup, staging, execution or reuse, and verification, with staging and verifier time also stored separately and rows marked `timing_scope = end_to_end_v2`. No result in this report uses that newer boundary.

### Four-way matched comparison

The following table is the primary result. Positive efficiency percentages mean a reduction relative to baseline; negative values mean an increase.

| Configuration | Accuracy | Input tokens | Model requests | Tool calls | Recorded active time (s) | Recorded elapsed time (s) | Input improvement | Request improvement | Tool improvement | Active-time improvement | Elapsed improvement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 15/18 (83.3%) | 2,636,118 | 207 | 189 | 986.0 | 2,120.9 | — | — | — | — | — |
| Task | 15/18 (83.3%) | 1,801,830 | 151 | 138 | 483.3 | 1,488.9 | 31.6% | 27.1% | 27.0% | 51.0% | 29.8% |
| Content | 16/18 (88.9%) | 2,658,264 | 222 | 204 | 1,075.8 | 2,245.6 | -0.8% | -7.2% | -7.9% | -9.1% | -5.9% |
| Combined | 16/18 (88.9%) | 1,564,158 | 151 | 138 | 526.8 | 1,344.1 | 40.7% | 27.1% | 27.0% | 46.6% | 36.6% |

![Matched efficiency changes](report/figures/matched_efficiency.svg)

Task and combined each reused five answers in this matched set; all ten reuse events passed verification. Content made 15 compressions and combined made five. The different accuracy totals should not be interpreted as the optimization improving reasoning accuracy: model sampling remained stochastic, and no alternative answer was attempted after a verifier failure.

Eight completed trajectories contained at least one compressed output: seven passed verification and one, `citations/combined` task `T-aeee29`, failed. The exact-delta representation is losslessly reconstructable to the original tool output, as tested offline, but that engineering property is distinct from end-to-end verifier correctness. The failed trajectory does not establish that compression caused the wrong answer, and the seven passing trajectories do not establish that compression always preserves model accuracy.

### Additional pairwise-matched comparison

The broader task-versus-baseline comparison can use all 25 tasks that completed under both configurations, including `docs` and `logs`. Content and combined remain limited to the same 18-task population as the four-way comparison. Each row below therefore has its own explicitly matched baseline population and must not be compared directly with another row.

| Configuration | Matched tasks | Baseline accuracy | Configuration accuracy | Input improvement | Request improvement | Tool improvement | Active-time improvement | Elapsed improvement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Task | 25 | 21/25 (84.0%) | 21/25 (84.0%) | 31.1% | 25.2% | 24.9% | 42.0% | 25.9% |
| Content | 18 | 15/18 (83.3%) | 16/18 (88.9%) | -0.8% | -7.2% | -7.9% | -9.1% | -5.9% |
| Combined | 18 | 15/18 (83.3%) | 16/18 (88.9%) | 40.7% | 27.1% | 27.0% | 46.6% | 36.6% |

The task-only row covers seven more tasks than the content and combined rows: the five `docs` tasks and the two `logs` tasks. It contains seven verified reuse events (the five above plus two in `docs`), all of which passed. Neither `logs` task was reused; task-only executed the model for both, so these two pairs differ only through model sampling. For `T-539792`, baseline passed after 10 model requests, 78,220 input tokens and 28.2 active seconds, while task-only failed after 9 model requests, 63,559 input tokens and 8.4 active seconds. For `T-28a408`, baseline failed after 9 model requests, 10 HTTP attempts (one retry), 8 tool calls, 56,422 input tokens, 224 output tokens, 79.8 active seconds, and 125.1 quota-inclusive seconds, while task-only passed after 10 model/HTTP requests, 9 tool calls, 93,702 input tokens, 293 output tokens, 85.9 active seconds, and 129.1 quota-inclusive seconds. One pair got cheaper and one got more expensive; neither is evidence of reuse savings or overhead.

### Completion and accuracy by dataset

| Dataset | Baseline | Task | Content | Combined | Disclosure |
|---|---:|---:|---:|---:|---|
| tickets | 3/5 | 3/5 | 4/5 | 4/5 | complete |
| configs | 5/5 | 5/5 | 5/5 | 5/5 | complete |
| docs | 5/5 | 5/5 | — | — | content/combined not run |
| bugs | 1/2 | 2/2 | 2/2 | 2/2 | complete |
| citations | 2/2 | 1/2 | 1/2 | 1/2 | complete |
| hosts | 2/2 | 2/2 | 2/2 | 2/2 | complete |
| code | 2/2 | 2/2 | 2/2 | 2/2 | complete |
| logs | 1/2 | 1/2 | — | — | content/combined quota-interrupted; no four-way comparison |

Across all 86 completed evaluations, the model processed 9,376,104 input and 22,252 output tokens, made 866 model requests, 892 HTTP attempts, and 792 tool calls, and passed 74 tasks (86.0%). These totals describe the corpus but are not a causal configuration comparison because task populations differ. Twelve task-reuse events occurred overall and all 12 passed. Content reuse made 20 compressions among 306 eligible calls (6.5%) and estimated 10,812 tool-output tokens avoided.

Measured index construction totaled 2.288 seconds outside per-task elapsed. Recorded task lookup totaled 0.087 seconds; lookup for reuse hits is already the corresponding reuse row's elapsed time, while lookup for misses is outside model-task elapsed. Content-processing totaled 10.833 seconds inside model-task elapsed and is not added again. Completed rows sum to 3,632.9 recorded active seconds, 4,895.2 rate-limit-wait seconds, and 8,528.2 recorded elapsed seconds. These sums double-count concurrency overlap and are not campaign wall time; they also follow the asymmetric reuse timing boundary described above. The persistent daily counter was locked at the 490-attempt safety ceiling after the provider reported its 500-request daily limit exhausted; completed rows contain 892 HTTP attempts accumulated across multiple quota days.

Across preserved admission windows, the runner observed a maximum rolling 12 RPM and 211,432 provider-reported input tokens per 60 seconds. The latter exceeded the 200,000 local estimate budget after provider reconciliation, but remained below the 250,000 provider limit; this exposes estimator error and is discussed as a limitation. Two final `logs` content/combined trajectories ended as infrastructure failures after three model requests and seven HTTP attempts each; they consumed 9,186 input and 58 output tokens in total but are not counted as completed evaluations or accuracy outcomes. Their second tasks were never started.

### Computational overhead versus savings

The table compares the recorded MinHash overhead with what each configuration saved against baseline on the 18 four-way matched tasks. Index build uses the per-series build times preserved in `report/data/index_construction_seconds.json`. Lookup and content processing are the per-task measurements. Savings are baseline minus configuration, so negative values are increases.

| Configuration | Reuses | Index build (s) | Lookup (s) | Content processing (s) | Total overhead (s) | Active time saved (s) | Input tokens saved | Overhead / configuration active time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Task | 5 | 1.221 | 0.038 | 0.000 | 1.259 | 502.7 | 834,288 | 0.26% |
| Content | 0 | 0.000 | 0.000 | 6.597 | 6.597 | -89.8 | -22,146 | 0.61% |
| Combined | 5 | 0.991 | 0.032 | 4.236 | 5.259 | 459.2 | 1,071,960 | 1.00% |

MinHash overhead was at most 1% of each configuration's active time. Index construction, about 1 second per configuration and mostly `tickets` and `bugs`, whose canonical text includes the full body, dominated task-level overhead; per-task lookup averaged about 2 ms. One task reuse saved far more than all the overhead combined. The `configs` task-only series spent 0.029 s on index and lookup and saved 273.8 active seconds and 338,641 input tokens. Content processing cost 6.6 s for 8,035 estimated tool-output tokens avoided. Its aggregate savings in this sample were negative because the sampled trajectories differed, not because of the overhead itself. Per-dataset rows are in `report/data/overhead_vs_savings.csv`.

Full report-ready data are in `report/data/series_summary.csv`, `report/data/four_way_matched_summary.csv`, `report/data/pairwise_matched_summary.csv`, `report/data/overhead_vs_savings.csv`, `report/data/threshold_real_history.csv`, and `report/data/threshold_real_history_summary.csv`.

## Threshold analysis on real history records

This offline analysis uses only the public `env/history.jsonl` records of all ten datasets: 870 records in total. It reads no hidden labels and makes no model calls. Every threshold from 0.50 to 1.00 in steps of 0.05 is tested with two query sets:

- **Duplicates.** Each history record, with its answer fields removed, is posed as a new task in three forms: an exact copy; a reformatted copy (whitespace re-wrapped and headline upper-cased); and a lightly edited copy (one neutral sentence with no identifier, number or status word appended to the free text). The READMEs list these as duplicate kinds. Recall is the share of records whose own verified answer is reused.
- **Real hard negatives (leave-one-out).** Each history record is queried against all other history records. Under the public same-item rules, no history record has a second copy, so a neighbour retrieved with a different verified answer is a genuine look-alike that needs a different answer. One example is the `docs` pair `H-a6b787`/`H-074627`: both are "INC-9056: service incident, Ledger Core", but one is `incident-resolved` and the other `incident-open`, at raw-text MinHash similarity 0.945.

Two methods are compared. The **submitted policy** retrieves with MinHash over canonical answer-critical text and then applies the dataset safety gate. A **MinHash-only** baseline reuses the top raw-text MinHash neighbour at or above the threshold, with no gate. An unsafe reuse is a reused answer that differs from the verified answer.

| Dataset | Records | MinHash-only unsafe reuses at 0.50 / 0.70 / 0.80 / 0.90 | Lowest zero-unsafe MinHash-only threshold | Edited-duplicate recall at that threshold | Policy hard-negative candidates at 0.50 / 0.90 | Policy edited-duplicate recall | Policy unsafe reuses (all thresholds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| tickets | 140 | 25 / 14 / 2 / 0 | 0.85 | 34% | 24 / 0 | 0% | 0 |
| bugs | 120 | 17 / 8 / 6 / 0 | 0.90 | 20% | 16 / 6 | 0% | 0 |
| docs | 110 | 20 / 20 / 20 / 10 | 0.95 | 0% | 350 / 0 | 100% | 0 |
| citations | 140 | 15 / 9 / 8 / 0 | 0.90 | 0% | 76 / 6 | 100% | 0 |
| hosts | 60 | 17 / 2 / 0 / 0 | 0.75 | 70% | 4 / 0 | 100% | 0 |
| configs | 60 | 17 / 10 / 4 / 0 | 0.90 | 0% | 6 / 0 | 100% | 0 |
| code | 60 | 16 / 6 / 2 / 0 | 0.85 | 0% | 6 / 0 | 100% | 0 |
| threads | 60 | 18 / 6 / 2 / 0 | 0.85 | 2% | 22 / 0 | 100% | 0 |
| revisions | 60 | 10 / 4 / 2 / 0 | 0.90 | 0% | 16 / 0 | 100% | 0 |
| logs | 60 | 25 / 6 / 0 / 0 | 0.80 | 45% | 16 / 0 | 100% | 0 |

![Threshold sweep on real public history, per dataset](report/figures/threshold_by_dataset.svg)

Exact and reformatted duplicates were reused at every threshold by both methods, because tokenization ignores case and line wrapping. The thresholds differ in what happens to edited duplicates and to look-alikes:

- **MinHash-only cannot use one threshold everywhere.** The lowest threshold with no unsafe reuse ranges from 0.75 (`hosts`) to 0.95 (`docs`). At 0.90, `docs` still reused a wrong answer for 10 records: the status-flipped twins in its history sit at about 0.9 similarity. At its own safe threshold, half the datasets recovered 0% of edited duplicates; the other five recovered between 2% (`threads`) and 70% (`hosts`). A single edited sentence moves short records, such as citations and corpus questions, further in similarity than long bug reports.
- **The submitted policy made no unsafe reuse at any threshold in any dataset**, even though it retrieved up to 350 hard-negative candidates (`docs`, at 0.50). The threshold therefore changes only how many candidates the gate must check, not correctness. The gate costs recall where it is strict: `tickets` and `bugs` require an identical order-sensitive story, so lightly edited duplicates were never reused (0%). On the other eight datasets, canonical identities ignore free-text edits and recall was 100%.

An earlier synthetic check gave the same picture (`report/data/threshold_sensitivity.csv`). It used the first ten records per dataset, each with one answer-critical field changed: hard-negative candidates fell from 69/100 at 0.50 to 27/100 at 0.90 and 0/100 at 1.00, with no unsafe reuse.

## Discussion questions

### 1. When is task reuse beneficial?

Task reuse is most valuable when public fields define a stable equivalence relation and a verified duplicate exists. `configs` illustrates this: task-only reused four of five answers and reduced input tokens from 411,324 to 72,683 (82.3%), requests from 53 to 12, and tool calls from 48 to 11 while retaining 5/5 accuracy. A reuse bypasses the agent entirely, so it removes model requests and tool calls instead of merely shortening context. It is less useful for unique tickets: no ticket task passed the conservative gate.

### 2. Is high similarity sufficient for safe reuse?

No. In the offline hard-negative test, a ticket shared a 120-token story with a verified record and was retrieved at high similarity, but its platform changed to Linux. Reusing the old resolution would be unsafe. The policy rejected it because platform is answer-critical. The public history has real cases as well. `docs` records `H-a6b787` and `H-074627` describe the same incident, INC-9056 on Ledger Core, and differ mainly in the status sentence: one is `incident-resolved`, the other `incident-open`. Their raw-text MinHash similarity is 0.945, so a threshold-only method at 0.90 reuses the wrong category. The policy rejects the pair because the status class is part of the `docs` identity. More generally, MinHash only proposes candidates; exact normalized identities, order-sensitive story fingerprints, and answer-consistency checks authorize reuse.

### 3. How does the similarity threshold affect performance?

Lowering the threshold finds more lightly edited duplicates but also admits more look-alikes that need a different answer. The real-history sweep shows the trade-off clearly when the threshold is the only safeguard. MinHash-only made 10 to 25 unsafe reuses per dataset at 0.50. The lowest threshold with no unsafe reuse ranged from 0.75 (`hosts`) to 0.95 (`docs`), and edited-duplicate recall at those thresholds ranged from 0% to 70%.

So no single threshold is right for every dataset. At 0.80, `hosts` and `logs` are already safe, yet `docs` still makes 20 unsafe reuses, because its status-flipped twins share about 90% of their shingles. Short records such as citations and corpus questions lose similarity fastest under one added sentence. In several datasets, no threshold gave both full safety and useful edited-duplicate recall.

With the dataset safety gate, the threshold stops deciding correctness. The submitted policy made no unsafe reuse at any threshold in any dataset, and the threshold only controlled how many candidates the gate had to reject, up to 350 for `docs` at 0.50. Recall is then set by the gate rather than the threshold: 100% of edited duplicates in eight datasets, but 0% in `tickets` and `bugs`, whose gate requires an identical story. We kept 0.90 everywhere to avoid tuning on outcomes. Per-dataset thresholds matter mainly for a method without a gate. With the gate, the better lever is a gate that tolerates harmless story edits.

### 4. When is content-level reuse effective?

`code` produced the clearest individual compression examples because adapter files share long scaffolding. In combined/code task `T-1429da`, a 4,255-character `read_file` output matched base `O000004` at 0.875 and became a 1,124-character exact delta, saving an estimated 783 tokens; the task passed. Yet content-only code used more total input than baseline because the sampled agent made 41 rather than 29 requests. Content reuse helps when repeated long outputs occur along otherwise similar trajectories; it helps little for short, unique outputs. For example, a 39-character `list_files` output fell back as `short_output` with essentially zero overhead.

### 5. Which optimization is more valuable?

Task reuse delivered the more reliable standalone gain: on the matched set it preserved 83.3% accuracy while saving 31.6% input tokens, 27.1% requests, 27.0% tool calls, and 51.0% active time. Content-only did not improve aggregate efficiency in this small stochastic sample, although its exact deltas were individually useful. Combined was best overall because safe whole-task reuse dominated cost and content deltas helped the remaining trajectories: 40.7% input-token and 36.6% quota-inclusive elapsed reduction with no observed reuse failure. Prefer task reuse when equivalence can be proved; prefer content reuse for nonduplicate tasks with repetitive long tool output.

### 6. What are the limitations of MinHash for agents?

MinHash measures lexical set overlap, not semantic equivalence, negation, causality, or argument order. Paraphrases can be false negatives, while long shared boilerplate can make hard negatives look close. Short texts have few shingles, so a single harmless edit can move them across any fixed threshold, as the real-history sweep shows. Content references depend on retained context. Overhead was small here: index, lookup and content processing were at most 1% of active time, while one `configs` reuse saved minutes. It can still outweigh savings when duplicates are rare. `tickets` paid the largest index cost (0.67 s) and reused nothing, and the content stage spent 6.6 s to avoid an estimated 8,035 tokens without a net saving in this sample. Model stochasticity can also dominate run-to-run cost. A useful improvement would combine MinHash retrieval with a schema-aware equivalence predicate or learned semantic reranker whose decisions are calibrated on public development data, while retaining deterministic answer-critical gates.

## Limitations and conclusion

The sample is small and unbalanced outside the primary 72-evaluation matched subset. Only 6 of the 8 selected datasets have four-way results. `docs` has no content/combined runs. `logs` has no completed content/combined runs because the first trajectories hit the daily quota and the second trajectories were never started; the quota was still exhausted when this report was finalized. Recorded times exclude staging and reuse-verifier time, as described under "Timing boundary of the reported times". Quota waiting changed between experiment phases, and provider sampling was not perfectly deterministic. Provider input totals cannot isolate the causal savings of a particular compressed tool response, so content events report exact character savings and estimated tokens separately. The rolling TPM estimator also underestimated some requests after reconciliation, reaching 211,432 in one window. The 86 completed rows therefore support the matched claims above, not an eight-dataset four-way population claim.

Within these limits, task reuse was both safe (12/12 verified reuses passed) and materially efficient. Exact content deltas were losslessly reconstructable, but compressed trajectories passed 7/8 verifiers and content-only did not consistently reduce recorded cost. Nothing in the experiment attributes the one `citations/combined` failure to compression. The combined configuration gave the strongest matched efficiency result without an observed unsafe task reuse.

## Reproduction

The implementation was tested with Python 3.13.17; both repositories require Python 3.9 or newer, and Spartacus 0.5.0 has no third-party runtime dependencies. In a fresh parent workspace, clone the submission repository and the exact Spartacus revision, create a virtual environment, and install Spartacus locally:

```powershell
git clone https://github.com/Thomas-Wu-01/COMP-580-Assignment-2.git Assignment2_COMP_580
git clone https://github.com/sahiljoshi515/Spartacus.git Spartacus
git -C Spartacus checkout 711db625b3513a34c6521010ea64a35635825b5a
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -e .\Spartacus
```

Create `.env` in this parent workspace, outside both repositories, with `GEMINI_API_KEY` and `SPARTACUS_MODEL=gemini-3.5-flash-lite`. Never commit or archive that file. Then run the offline validation from the assignment repository:

```powershell
Set-Location .\Assignment2_COMP_580
..\.venv\Scripts\python -m unittest discover -s assignment2/tests -t . -v
..\.venv\Scripts\python report\analyze_results.py
..\.venv\Scripts\python report\render_report.py
```

The four live workloads use separate output directories because their dataset sets, task limits, and configuration sets are intentionally incompatible for `--resume`. Run them sequentially, not concurrently. Each output directory has its own persistent limiter state, while Gemini quotas apply to the account as a whole. The shown 490-attempt ceiling assumes a freshly confirmed 500-request window and preserves ten requests; run at most one independent workload per confirmed reset window unless the account's already-consumed requests are subtracted from that ceiling. Never reset a local counter merely because UTC midnight passed. The 12 RPM and 200,000 TPM safeguards remain shared by the two workers within each workload.

The offline dry-run planner validated these commands as four independent plans containing exactly 40, 32, 10, and 4 evaluations, respectively; dry-run created no output directories and made no provider requests.

First, tickets/configs (40 evaluations):

```powershell
..\.venv\Scripts\python -m assignment2.policy experiment --datasets tickets,configs --configurations baseline,task,content,combined --output ..\experiment_results\reproduce_tickets_configs --pilot-limit 5 --seed 580 --concurrency 2 --requests-per-minute 12 --tokens-per-minute 200000 --requests-per-day 490 --max-turns 120 --max-provider-requests 40 --max-input-tokens 500000 --max-task-seconds 180 --max-overall-task-seconds 900 --content-threshold 0.85 --content-min-chars 600 --content-min-savings 120
```

Second, bugs/citations/hosts/code (32 evaluations):

```powershell
..\.venv\Scripts\python -m assignment2.policy experiment --datasets bugs,citations,hosts,code --configurations baseline,task,content,combined --output ..\experiment_results\reproduce_bugs_citations_hosts_code --pilot-limit 2 --seed 580 --concurrency 2 --requests-per-minute 12 --tokens-per-minute 200000 --requests-per-day 490 --max-turns 120 --max-provider-requests 40 --max-input-tokens 500000 --max-task-seconds 180 --max-overall-task-seconds 900 --content-threshold 0.85 --content-min-chars 600 --content-min-savings 120
```

Third, docs baseline/task (10 evaluations):

```powershell
..\.venv\Scripts\python -m assignment2.policy experiment --datasets docs --configurations baseline,task --output ..\experiment_results\reproduce_docs_baseline_task --pilot-limit 5 --seed 580 --concurrency 2 --requests-per-minute 12 --tokens-per-minute 200000 --requests-per-day 490 --max-turns 120 --max-provider-requests 40 --max-input-tokens 500000 --max-task-seconds 180 --max-overall-task-seconds 900 --content-threshold 0.85 --content-min-chars 600 --content-min-savings 120
```

Fourth, logs baseline/task (4 evaluations):

```powershell
..\.venv\Scripts\python -m assignment2.policy experiment --datasets logs --configurations baseline,task --output ..\experiment_results\reproduce_logs_baseline_task --pilot-limit 2 --seed 580 --concurrency 2 --requests-per-minute 12 --tokens-per-minute 200000 --requests-per-day 490 --max-turns 120 --max-provider-requests 40 --max-input-tokens 500000 --max-task-seconds 180 --max-overall-task-seconds 900 --content-threshold 0.85 --content-min-chars 600 --content-min-savings 120
```

These commands apply the corrected limiter (`--tokens-per-minute 200000 --requests-per-day 490`) to every series. The 64 pre-correction evaluations originally ran without the token window, and `tickets`/`configs` also without a daily ceiling (see Execution and metrics); because the limiter only paces requests, this changes quota waiting and elapsed time, not budgets or reuse logic. Each command may be resumed only with the identical command plus `--resume`. The docs and logs commands reproduce the completed scope, not their missing content/combined configurations. The offline analysis command takes about 20 seconds and regenerates every CSV in `report/data` and both figures. That includes the real-history threshold sweep and the overhead table. It reads only the sanitized preserved checkpoints and public history records and makes no API calls. The commands above call `assignment2.policy`, which forwards to the experiment harness; `python -m assignment2.runner experiment` takes the same arguments.
