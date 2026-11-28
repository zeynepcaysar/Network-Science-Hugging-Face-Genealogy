# RQ2 Growth

Do models gain children because they are already popular (preferential attachment) or because of something about the model itself (fitness)?

Attachment kernel from the dated edges (edge attribute date), fitness, hub turnover.

Load the data through the shared loader, and run every result on all three versions:

```python
from load import load
for version in ["full", "no_swarm", "quant_collapsed"]:
    G = load(version)
```

Save outputs to `results/rq2/`.

## Stages

| Script | What it does | Outputs |
|---|---|---|
| `freeze_official.py` | One-shot: freezes the official/root/mirror list for Qwen, Llama, Mistral and Gemma (already run); `--check` verifies the list, its md5 and the input md5s | `rq2_growth/external/official_list.csv` and `official_list.provenance.json` |
| `build_outside_measures.py` | One-shot freeze of the model-size and outside-measure tables from the out-of-band raw Hub fetch (size from the own safetensors total, then the own gguf total, then the repo-name regex, then the parent's derived size; adapters and quantised copies always inherit, and a fine-tune whose own count is below 10% of its parent's takes the parent's size unless its own name corroborates the count; downloads, likes and the official flags as frozen for the pilot, in one fetch window of at most 3 calendar days; a rule fix rebuilds one table: delete both of its files in a commit that states the reason and rerun the builder, which writes only the missing table after proving the kept one re-derives byte for byte); `--report` regenerates the coverage tables from the frozen tables; `--check` verifies the md5s and re-derives the tables when the raw is present | `rq2_growth/external/model_size.parquet`, `outside_measures.parquet` with their `.provenance.json` sidecars; the `results/rq2/` files listed in its `OUTPUTS` constant (`outside_coverage_*`, `outside_size_regex_*`, `outside_children_check_full`, `numbers_outside`) |
| `pilot_qwen.py` | Qwen pilot: attachment kernel Π(k), first (a, β) with a naive CI, edge-use share | the `results/rq2/` files listed in its `OUTPUTS` constant: `pilot_qwen_pi_k.png`, `pilot_qwen_bins.csv`, `pilot_qwen_params.csv`, `numbers_pilot_qwen.csv`, `pilot_qwen.md` |
| `sim_convergence.py` | Real-profile convergence of the simulator's sub-batch step (D-06): 30 seeds per rule, step f against f / 2 on the `full` arrival profile, halved within the 10 s budget | the `results/rq2/` files listed in its `OUTPUTS` constant: `sim_convergence.csv`, `numbers_sim_convergence.csv`, `sim_convergence_timing.csv` |

The pilot is the exception to the "all three versions" sentence above: it covers Qwen on `full` and `no_swarm` only. `quant_collapsed` and the four matched base models come in Phase 5.

The convergence stage is the second exception: `sim_convergence.py` runs on the `full` arrival profile only, because it calibrates the simulator's sub-batch step (a method setting, not an RQ2 result) and `full` holds the largest monthly burst (2024-09); Phase 8 re-checks the step and may add the `no_swarm` and `quant_collapsed` profiles.

After activating the venv:

```bash
python rq2_growth/freeze_official.py --check
python rq2_growth/build_outside_measures.py --check
python rq2_growth/build_outside_measures.py --report
python rq2_growth/pilot_qwen.py
python rq2_growth/sim_convergence.py
```

`HFG_DATA` and `HFG_RESULTS` point a run at other data and output folders (unset: `data/` and `results/`). `rq2lib/` holds the RQ2 helpers (event table, exposure, classes, kernel).

Later phases read the size and outside-measure tables through `rq2lib.outside` (`read_size_table`, `read_outside_measures`; both check the md5 first) and the pre-registered primary popularity correlate (`downloads_all_time`) from `outside_measures.provenance.json`.

`outside_size_regex_check_full.csv` scores the primary name reading (WR-01 option b, kept in `regex_params`); on a node rescued by the alternative reading (`n_regex_rescued` in the size sidecar) `params` differs from `regex_params` by design.

## Size table rebuilds

| Date (UTC) | Reason | Old md5 | New md5 | Changed rows | Deletion commit |
|---|---|---|---|---|---|
| 2026-11-28 | WR-01 option b (underscore-joined versions such as `llama_3_1_8B` are versions, a lone 0 after an underscore stays a decimal); WR-02 with D-03 as amended on 2026-11-28 (a node whose own name is within 35% of its own safetensors or gguf count keeps that count) | `b39971ede151e201cb96d275ab9c1791` | `adb7dd09522165a91234c0ced3b38c65` | 266 `params` changed (124 in nodes with a family), 80 regex-tier rows, 2,330 `regex_params` changed, 113 nodes exempted from the untyped-adapter rule (`n_untyped_adapter` 7,153 to 7,026; 127 rows moved from `parent:untyped_adapter` to `safetensors`) | `6c91f70` |
| 2026-11-28 | WR-06 scope C rescue rule (user decision 2026-11-28): a regex-tier underscore-decimal name takes the decimal reading only when its parents' agreed size confirms it, and either name reading corroborates an own count (WR-02) | `adb7dd09522165a91234c0ced3b38c65` | `c959cd68bf88583f7700896d3f273bf6` | 12 `params` changed (2 in nodes with a family): 8 regex-tier nodes rescued (`n_regex_rescued` 8), 3 quantised descendants of `BanterBot_1_8b-chat`, 1 node exempted from the untyped-adapter rule (`n_untyped_adapter_exempt` 113 to 114, `n_untyped_adapter` 7,026 to 7,025); `regex_params` unchanged | `7c2f61e` |

`outside_measures.parquet` (`abe9cd9c2763da6b90714ae8cbd5ccf4`) and the raw (`6cfaa4f34ba76fd311ca01abf68fa9d2`) are unchanged by every rebuild and were never refetched (D-02). Counts that are not in the sidecar or the results files (`params` changed, nodes with a family, regex-tier rows, `regex_params` changed) come from a diff of the old and the new parquet, and the old parquet of each row is recoverable from the parent of its deletion commit (`git show 6c91f70^:rq2_growth/external/model_size.parquet` for the first row, `git show 7c2f61e^:rq2_growth/external/model_size.parquet` for the second).

The first row's 127 versus 113 is the equation 127 = 113 + 14: 127 rows moved from `parent:untyped_adapter` to `safetensors`, and 14 of them moved because their single parent's size changed in the same rebuild (children of exempt nodes), so the 10% rule no longer fires on them; only the 113 nodes whose own name corroborates their count are counted as exempt. Measured by reading both tables with the two `git show` commands above and counting, over the rows with `size_source` `parent:untyped_adapter` in the first and `safetensors` in the second, those whose single parent (in the builder's edge list) has a different `params` in the two tables.
