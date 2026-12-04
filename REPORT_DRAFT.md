# MinHash for Efficient Agent Trajectories

## Experimental scope

We evaluated `gemini-3.5-flash-lite` with seed 580 under four configurations: baseline, task-level reuse, content-level reuse, and both mechanisms combined. The selected datasets were `tickets`, `bugs`, `docs`, `citations`, `hosts`, `configs`, `code`, and `logs`. The fixed prompt, tools, model, task order, and execution budgets were held constant. The agent could see only staged public task data; hidden labels were never staged or used. Every reported correctness result is the original verifier's PASS/FAIL verdict.

The experiment produced 86 completed evaluations (74 PASS, 12 FAIL). The primary comparison uses the 18 tasks from `tickets`, `configs`, `bugs`, `citations`, `hosts`, and `code` that completed in all four configurations. This intersection avoids comparing different task populations. `docs` completed baseline and task-only runs (five tasks each), and `logs` completed baseline and task-only runs (two tasks each). Thus, `docs` and `logs` content/combined configurations are missing, and no four-way claim uses either dataset. The final scope is 86 rather than the planned 100 evaluations because the Gemini free-tier daily request quota was exhausted.

## Methodology

### MinHash and LSH

Text is NFKC-normalized, case-folded, tokenized into Unicode alphanumeric words, and represented as a set of consecutive three-word shingles. Each signature contains exactly 128 coordinates. Shingles and the 128 universal-hash coefficients are derived deterministically with SHA-256; coordinates use the field `2^61-1`. LSH uses 64 bands of two rows. MinHash retrieves candidates; it does not decide equivalence by itself.

### Task-level reuse

Each dataset has a public-field, answer-critical identity gate after LSH retrieval. For example, tickets require normalized product, error code, platform, and an order-sensitive story fingerprint to match; citations normalize all five graded bibliographic fields; corpus tasks require scenario, question kind, and target. Conflicting verified answers make a match ambiguous and prevent reuse. Runtime answers enter the index only after the original verifier passes them. The task threshold is 0.90.

### Content-level reuse

Eligible `read_file`, `grep`, and `list_files` outputs of at least 600 characters are indexed within one trajectory at threshold 0.85. Every complete output returned to the model carries an unambiguous reference ID. A later output is replaced only by an exact, reversible line delta against an earlier complete output and only if it saves at least 120 characters. References are invalidated after context compaction; error outputs, write acknowledgements, short outputs, and unsafe/unprofitable candidates fall back to the original result.

### Execution and metrics

The fixed safety budgets were 120 turns, 40 provider requests, 500,000 cumulative input tokens, 180 active seconds, and 900 wall-clock seconds per task. Runs used concurrency 2 and a shared 12 RPM limiter. After a confirmed provider TPM interruption, the runner correction added a shared rolling 200,000-token safety window (80% of the 250,000 TPM tier), atomic request/token reservations, usage reconciliation, and persistent daily accounting. Rate-limit waiting is included in recorded elapsed time but excluded from recorded active time.

Timing boundaries require care. For model-executed tasks, the timer starts after public task staging and ends after the verifier, so staging is excluded and verifier execution is included. For a task-reuse hit, `elapsed_seconds` is only the measured lookup; its staging and verifier execution were not timed. Index construction is timed once per dataset/configuration series outside task elapsed. Lookup for a model-executed miss is also outside its task timer, whereas lookup for a reuse hit is the task's recorded elapsed. Content-processing occurs inside model-task elapsed. Therefore index and miss-lookup overhead are reported separately, content-processing is not added again, and the recorded task/combined time savings are not a complete end-to-end wall-clock measurement. Historical staging and reuse-verifier durations were not retained and cannot be reconstructed.

The original repository provenance recorded for the pilot was commit `a7c5076fec5150934565adb228411b19070070d3`; Spartacus was commit `711db625b3513a34c6521010ea64a35635825b5a`. The optimization algorithms remained frozen. Before the rate-limiter correction, the hashes were `minhash.py` `9a583a53bab621f0abd2c1c9bb18328fe9770c4c169b2c7d45524992f816780b`, `policy.py` `bb7c9a0d211a534a41a411085a738bc0a2ee182ff3d6ad65cee07788f8638173`, and `content.py` `9e0af1f90143108e1af64409869bf845acaafe42d80054fc5fa93685041ca294`. Afterwards, `minhash.py` and `content.py` retained those hashes, while `policy.py` became `b04ffab26d34be3d00e41199291f29f6943c1f2908c5f485e4876b16a9ef428c` because its experiment runner and shared limiter changed. Its MinHash retrieval and task-reuse policy were unchanged. The latter three hashes are the final submitted source hashes.

## Results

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

The task-only row contains seven verified reuse events, all of which passed. The two additional completed evaluations were both `logs` task `T-28a408`. Baseline completed normally but failed verification after 9 model requests, 10 HTTP attempts (one retry), 8 tool calls, 56,422 input tokens, 224 output tokens, 79.8 active seconds, and 125.1 quota-inclusive seconds. Task-only also executed the model rather than reusing an answer; it passed after 10 model/HTTP requests, 9 tool calls, 93,702 input tokens, 293 output tokens, 85.9 active seconds, and 129.1 quota-inclusive seconds. This single stochastic pair increased cost, so it should not be interpreted as evidence of reuse overhead.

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

Full report-ready data are in `report/data/series_summary.csv`, `report/data/four_way_matched_summary.csv`, and `report/data/pairwise_matched_summary.csv`.

## Threshold sensitivity

We performed an offline-only sensitivity analysis using the first ten public historical records from each of all ten datasets. For every record, we created (1) a known duplicate by removing answer fields and (2) a synthetic hard negative by changing an answer-critical platform, version, document ID, year, scenario, or target. No hidden labels were read. The frozen policy was not changed.

| Threshold | Duplicate reuse | Hard negatives retrieved as candidates | Unsafe hard-negative reuse |
|---:|---:|---:|---:|
| 0.50 | 100/100 | 69/100 | 0/100 |
| 0.60 | 100/100 | 66/100 | 0/100 |
| 0.70 | 100/100 | 57/100 | 0/100 |
| 0.80 | 100/100 | 33/100 | 0/100 |
| 0.85 | 100/100 | 29/100 | 0/100 |
| 0.90 | 100/100 | 27/100 | 0/100 |
| 0.95 | 100/100 | 5/100 | 0/100 |
| 1.00 | 100/100 | 0/100 | 0/100 |

![Threshold sensitivity](report/figures/threshold_sensitivity.svg)

Canonical duplicates remained at similarity 1.0, so recall did not change in this synthetic set. Lower thresholds admitted more hard negatives to the candidate stage, but the dataset safety gates rejected every one. This analysis is deliberately a development sensitivity check, not a hidden-label evaluation.

## Discussion questions

### 1. When is task reuse beneficial?

Task reuse is most valuable when public fields define a stable equivalence relation and a verified duplicate exists. `configs` illustrates this: task-only reused four of five answers and reduced input tokens from 411,324 to 72,683 (82.3%), requests from 53 to 12, and tool calls from 48 to 11 while retaining 5/5 accuracy. A reuse bypasses the agent entirely, so it removes model requests and tool calls instead of merely shortening context. It is less useful for unique tickets: no ticket task passed the conservative gate.

### 2. Is high similarity sufficient for safe reuse?

No. In the offline hard-negative test, a ticket shared a 120-token story with a verified record and was retrieved at high similarity, but its platform changed to Linux. Reusing the old resolution would be unsafe. The policy rejected it because platform is answer-critical. More generally, MinHash only proposes candidates; exact normalized identities, order-sensitive story fingerprints, and answer-consistency checks authorize reuse.

### 3. How does the similarity threshold affect performance?

Lower thresholds increase candidate recall and comparison work, but also admit more look-alike hard negatives: the synthetic candidate count fell from 69 at 0.50 to 27 at the frozen 0.90 and five at 0.95. Safety gates kept false reuse at zero throughout. A universal threshold is convenient but not theoretically optimal because text length and schema differ; per-dataset development thresholds could improve recall. We retained 0.90 everywhere to avoid outcome-driven tuning.

### 4. When is content-level reuse effective?

`code` produced the clearest individual compression examples because adapter files share long scaffolding. In combined/code task `T-1429da`, a 4,255-character `read_file` output matched base `O000004` at 0.875 and became a 1,124-character exact delta, saving an estimated 783 tokens; the task passed. Yet content-only code used more total input than baseline because the sampled agent made 41 rather than 29 requests. Content reuse helps when repeated long outputs occur along otherwise similar trajectories; it helps little for short, unique outputs. For example, a 39-character `list_files` output fell back as `short_output` with essentially zero overhead.

### 5. Which optimization is more valuable?

Task reuse delivered the more reliable standalone gain: on the matched set it preserved 83.3% accuracy while saving 31.6% input tokens, 27.1% requests, 27.0% tool calls, and 51.0% active time. Content-only did not improve aggregate efficiency in this small stochastic sample, although its exact deltas were individually useful. Combined was best overall because safe whole-task reuse dominated cost and content deltas helped the remaining trajectories: 40.7% input-token and 36.6% quota-inclusive elapsed reduction with no observed reuse failure. Prefer task reuse when equivalence can be proved; prefer content reuse for nonduplicate tasks with repetitive long tool output.

### 6. What are the limitations of MinHash for agents?

MinHash measures lexical set overlap, not semantic equivalence, negation, causality, or argument order. Paraphrases can be false negatives, while long shared boilerplate can make hard negatives look close. Short texts have few shingles, content references depend on retained context, and indexing/diff overhead can exceed savings for small outputs. Model stochasticity can also dominate run-to-run cost. A useful improvement would combine MinHash retrieval with a schema-aware equivalence predicate or learned semantic reranker whose decisions are calibrated on public development data, while retaining deterministic answer-critical gates.

## Limitations and conclusion

The sample is small and unbalanced outside the primary 72-evaluation matched subset. `docs` has no content/combined runs; `logs` has no completed content/combined runs because the first trajectories hit the daily quota and the second trajectories were not started. Quota waiting changed between experiment phases, and provider sampling was not perfectly deterministic. Provider input totals cannot isolate the causal savings of a particular compressed tool response, so content events report exact character savings and estimated tokens separately. The rolling TPM estimator also underestimated some requests after reconciliation, reaching 211,432 in one window. The 86 completed rows therefore support the matched claims above, not an eight-dataset four-way population claim.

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
..\.venv\Scripts\python -m unittest discover -s assignment2/tests -v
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

Each command may be resumed only with the identical command plus `--resume`. The docs and logs commands reproduce the completed scope, not their missing content/combined configurations. The offline analysis command regenerates the submitted CSV tables and both SVG figures from sanitized preserved checkpoints plus public historical records; it makes no API calls.
