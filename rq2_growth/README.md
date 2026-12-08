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
| `kernel_families.py` | Phase 5 headline kernel, first stage: Π(k) as A_k = (k + a)^β on the degrees up to the truncation, with two-way cluster-bootstrap CIs, the dependence diagnostics and the joint tests that the four matched bases share β and a; four families, pooled, four matched bases (25-month window and lifetime) and the whole network, all parents and community, on all three versions; writes the `params_{version}.csv` hand-off files. Flags: `--versions`, `--groups`, `--reps` (1,000), `--reps-sens` (200), `--max-workers`, `--provisional`, `--official`. About 9 min at `--max-workers 6` | the `results/rq2/` files listed in its `OUTPUTS` constant: `params_{version}.csv`, `kernel_families_bins_{version}.csv`, `kernel_families_diag_{version}.csv`, `kernel_families_tests.csv`, `kernel_families_pi_k.png`, `kernel_families_bases.png`, `numbers_kernel_families.csv`, `kernel_families.md` |
| `kernel_recovery.py` | Recovery check (SC2): does the headline estimator find a planted (a, β) on networks grown under the observed arrivals (M1 and M1′ settings, calibrated tolerances, asserted seeds)? Flags: `--versions`, `--settings`, `--n-calib`, `--assert-seeds`, `--reps`, `--max-workers`, `--provisional`. About 3 min at `--max-workers 12` | its `OUTPUTS` constant: `kernel_recovery.csv`, `kernel_recovery_tolerances.csv`, `numbers_kernel_recovery.csv`, `kernel_recovery.md` |
| `kernel_official.py` | Official-release check (KERN-05): the kernel with and without the frozen official series, and with each official node's launch window (7 and 30 days) removed, plus the official-versus-community tests. Flags: `--versions`, `--groups`, `--reps`, `--reps-sens`, `--max-workers`, `--provisional`, `--official`. About 9 min at `--max-workers 3` | its `OUTPUTS` constant: `kernel_official_{version}.csv`, `kernel_official_tests.csv`, `kernel_official_pi_k.png`, `numbers_kernel_official.csv`, `kernel_official.md` |
| `kernel_age.py` | Age check (KERN-06): Π(k, age) on degree × age bins, Π(k) within age bins, the age profile within degree bins, the within-age-bin β against a null that redistributes each (calendar month, age bin) stratum's hits over the degree cells of that stratum in proportion to exposure, and the rank-1 separability check. Flags: `--versions`, `--groups`, `--reps-sens`, `--n-null`, `--max-workers`, `--provisional`, `--official`. About 3 min at `--max-workers 6` | its `OUTPUTS` constant: `kernel_age_fits_{version}.csv`, `kernel_age_table_{version}.csv`, `kernel_age_pi_k.png`, `numbers_kernel_age.csv`, `kernel_age.md` |
| `kernel_fe.py` | Within-node (fixed-effect) kernel (KERN-07): Poisson model with node and month factors on nodes with at least 10 hits, next to the same estimator on simulated M1 (β = 1, no fitness) and M2 (β = 1, lognormal fitness) networks over 20 seeds. The FE β is a statistic placed within its simulated distributions, not an estimate of a node's own kernel exponent. Flags: `--versions`, `--groups`, `--n-seeds`, `--max-workers`, `--provisional`, `--official`. About 48 min at `--max-workers 16` | its `OUTPUTS` constant: `kernel_fe.csv`, `kernel_fe_sim.csv`, `kernel_fe_beta.png`, `numbers_kernel_fe.csv`, `kernel_fe.md` |
| `kernel_sensitivity.py` | The one robustness table (KERN-08): undated parents, the Aug-Oct 2024 swarm months, one event per uploader-parent-day, merges, v1 dates, placeholder date, all-k, `k_ge_1`, window start 2024-01, start-of-month degree, half-month and quarter normalisation, thin-class cut-offs, each against the headline row of `params_{version}.csv` (run it last: it reads those files). Flags: `--versions`, `--runs`, `--reps-sens`, `--max-workers`, `--provisional`, `--official`. About 6 min at `--max-workers 8` | its `OUTPUTS` constant: `kernel_sensitivity.csv`, `kernel_sensitivity_start_of_month.png`, `kernel_sensitivity_beta.png`, `numbers_kernel_sensitivity.csv`, `kernel_sensitivity.md` |

The pilot is the exception to the "all three versions" sentence above: it covers Qwen on `full` and `no_swarm` only. `quant_collapsed` and the four matched base models came in Phase 5 (the stages below).

The convergence stage is the second exception: `sim_convergence.py` runs on the `full` arrival profile only, because it calibrates the simulator's sub-batch step (a method setting, not an RQ2 result) and `full` holds the largest monthly burst (2024-09); Phase 8 re-checks the step and may add the `no_swarm` and `quant_collapsed` profiles.

After activating the venv:

```bash
python rq2_growth/freeze_official.py --check
python rq2_growth/build_outside_measures.py --check
python rq2_growth/build_outside_measures.py --report
python rq2_growth/pilot_qwen.py
python rq2_growth/sim_convergence.py
python rq2_growth/kernel_families.py --max-workers 6
python rq2_growth/kernel_recovery.py --max-workers 8
python rq2_growth/kernel_official.py --max-workers 3
python rq2_growth/kernel_age.py --max-workers 6
python rq2_growth/kernel_fe.py --max-workers 8
python rq2_growth/kernel_sensitivity.py --max-workers 8
```

`HFG_DATA` and `HFG_RESULTS` point a run at other data and output folders (unset: `data/` and `results/`). `rq2lib/` holds the RQ2 helpers: `events` (event table), `exposure`, `bins` (degree classes), `kernel` (estimators), `bootstrap` (cluster bootstrap and group tests), `agekernel` (age-conditioned kernel and its null), `fekernel` (within-node kernel), `groups` (node masks), `params` (the parameter file and its reader), `official` (frozen official list), `outside` and `sizes` (outside measures), `sim_stats` (simulator statistics), and `figure`, `note` and `numbers` (figures, notes and numbers files).

Later phases read the size and outside-measure tables through `rq2lib.outside` (`read_size_table`, `read_outside_measures`; both check the md5 first) and the pre-registered primary popularity correlate (`downloads_all_time`) from `outside_measures.provenance.json`.

`outside_size_regex_check_full.csv` scores the primary name reading (WR-01 option b, kept in `regex_params`); on a node rescued by the alternative reading (`n_regex_rescued` in the size sidecar) `params` differs from `regex_params` by design.

## Phase 5: the kernel across families, bases and versions

The six `kernel_*` stages cover all three versions (`full`, `no_swarm`, `quant_collapsed`) and, where they fit groups, the four families, the pooled four-family net and the four matched base models (`Llama-3.1-8B`, `Mistral-7B`, `Qwen2.5-7B`, `Gemma-2-9B`). Run them in the order of the table: `kernel_families.py` first, because it writes the `params_{version}.csv` files that `kernel_sensitivity.py` reads as its reference rows; the other stages read only the frozen network, the date supplement and the frozen official list, so they can run in any order after the first. `kernel_recovery.py` reads no official list.

The runtimes above are the committed runs on the 32-core development machine. A run that is not the full default (a subset of versions, groups or runs, fewer replicates or seeds) needs `--provisional`: it marks every row it writes provisional and exits 2 without the flag, so a subset cannot overwrite a canonical table unnoticed. `--max-workers N` sets how many tasks run at a time; each task runs in its own process and holds one whole-network net (about 1 to 2.5 GB at peak), so keep N below the free memory divided by about 2.5 GB. A rerun is byte for byte the same whatever `--max-workers` is.

Every Phase 5 table on the real data carries `edge_use_share` (D-15, SC4): the hits the table's estimate uses over the edges whose parent is in its pool, any date. `kernel_fe_sim.csv` also carries the share of each simulated network, for comparison only. The `kernel_recovery` tables carry none because their rows use no real edge. The `numbers_kernel_*.csv` files quote the shares of the rows they report.

**Bootstrap replicates.** Every replicate is a fit warm-started at the row's point fit (`kernel.fit_prepared`; `kernel.fit_joint` for the joint tests). A replicate fit that fails the projected-gradient test or the profile check is restarted while it improves (from its own point after a gradient failure, from the best a at its beta after a failed profile check); one that still fails is counted in `n_boot_unconverged` and stays in the percentile limits. Known limitation: the profile check compares a fit with the best a at its own beta, so it cannot see a second peak of the profile over log a at another beta, and a replicate can converge on the lower of two peaks. On the `quant_collapsed` Mistral official headline row of `kernel_official` (1,000 replicates), 184 replicate profiles have two peaks, and 16 converged replicates (r = 19, 88, 94, 129, 151, 172, 279, 384, 484, 653, 679, 784, 804, 889, 930, 988) sit on the lower one: 15 at a large a with β on its upper bound 4, one at a = 6.25, β = 0.82, each 0.34 to 4.81 log-likelihood units below the higher peak at a small a (β 0.11 to 0.32). Moving them to the higher peak leaves the row's percentile limits of β where they are (0.042 and 4.0 with the gradient-failure restart; the replicate distribution of β is bimodal) and moves the replicate mean of β by −0.057, so they are left as they are (decision of 2026-12-08). The other rows were not scanned for this. `fekernel.fit_fe` compares its fits with the exact profile over log a on a grid of 8 values of a, so it sees a second peak unless the peak is narrower than the grid spacing.

**Hand-off to Phases 6 to 8.** Read the parameters only through `rq2lib.params.read_params(version)` and `rq2lib.params.primary_row(version)`; they convert every column explicitly and refuse a file with a missing column or without exactly one primary row. `params_{version}.csv` has one row per fitted group, series, window and fit:

- group: `Llama`, `Mistral`, `Qwen`, `Gemma`, `pooled` (the four families, multi-family nodes counted once), `base:<label>` for the four matched bases, `whole` (the whole network);
- series: `all` parents, `community` (official parents removed) or `official`;
- fit: `headline` (the truncated fit A_k = (k + a)^β on the degrees up to `k_trunc`), `all_k` (the all-degree sensitivity row next to every headline row) or `k_ge_1`;
- window: `family` (the family window), `base_25m` (25 calendar months from the earlier seed entry of a matched base) or `lifetime`.

The one primary row per version is pooled, all parents, headline fit, family window; it is the single (a, β) that `load.simulate` takes. Phase 6 fitness reads the per-family rows of the same series; community rows are Phase 8 sensitivity runs. Each table has its own reader, because `read_params` refuses any column it was not told about: `read_params(version)` reads `params_{version}.csv` only; `read_official(version)` reads `kernel_official_{version}.csv` (the same columns plus `run`, `skip_days` and `hits_removed_share`); `read_sensitivity()` reads the robustness rows (KERN-08, D-15) in `kernel_sensitivity.csv` (the same columns plus `run`, `hits_removed`, `hits_removed_share`, `delta_beta` and `reference_n_boot`), which holds all three versions in one file and so takes no version. Another table with extra columns goes through `read_params(version, path, extra=(...))` with the extra names declared in `params.EXTRA_TYPES`; an undeclared column is still refused. `tests/test_kernel_phase_real.py` reads every committed table through the route above and checks the committed outputs across the six stages (versions, base coverage, official-list md5 stamps, the primary row against the robustness reference, the numbers files, the `OUTPUTS` lists and `edge_use_share`).

## Size table rebuilds

| Date (UTC) | Reason | Old md5 | New md5 | Changed rows | Deletion commit |
|---|---|---|---|---|---|
| 2026-11-28 | WR-01 option b (underscore-joined versions such as `llama_3_1_8B` are versions, a lone 0 after an underscore stays a decimal); WR-02 with D-03 as amended on 2026-11-28 (a node whose own name is within 35% of its own safetensors or gguf count keeps that count) | `b39971ede151e201cb96d275ab9c1791` | `adb7dd09522165a91234c0ced3b38c65` | 266 `params` changed (124 in nodes with a family), 80 regex-tier rows, 2,330 `regex_params` changed, 113 nodes exempted from the untyped-adapter rule (`n_untyped_adapter` 7,153 to 7,026; 127 rows moved from `parent:untyped_adapter` to `safetensors`) | `6c91f70` |
| 2026-11-28 | WR-06 scope C rescue rule (user decision 2026-11-28): a regex-tier underscore-decimal name takes the decimal reading only when its parents' agreed size confirms it, and either name reading corroborates an own count (WR-02) | `adb7dd09522165a91234c0ced3b38c65` | `c959cd68bf88583f7700896d3f273bf6` | 12 `params` changed (2 in nodes with a family): 8 regex-tier nodes rescued (`n_regex_rescued` 8), 3 quantised descendants of `BanterBot_1_8b-chat`, 1 node exempted from the untyped-adapter rule (`n_untyped_adapter_exempt` 113 to 114, `n_untyped_adapter` 7,026 to 7,025); `regex_params` unchanged | `7c2f61e` |

`outside_measures.parquet` (`abe9cd9c2763da6b90714ae8cbd5ccf4`) and the raw (`6cfaa4f34ba76fd311ca01abf68fa9d2`) are unchanged by every rebuild and were never refetched (D-02). Counts that are not in the sidecar or the results files (`params` changed, nodes with a family, regex-tier rows, `regex_params` changed) come from a diff of the old and the new parquet, and the old parquet of each row is recoverable from the parent of its deletion commit (`git show 6c91f70^:rq2_growth/external/model_size.parquet` for the first row, `git show 7c2f61e^:rq2_growth/external/model_size.parquet` for the second).

The first row's 127 versus 113 is the equation 127 = 113 + 14: 127 rows moved from `parent:untyped_adapter` to `safetensors`, and 14 of them moved because their single parent's size changed in the same rebuild (children of exempt nodes), so the 10% rule no longer fires on them; only the 113 nodes whose own name corroborates their count are counted as exempt. Measured by reading both tables with the two `git show` commands above and counting, over the rows with `size_source` `parent:untyped_adapter` in the first and `safetensors` in the second, those whose single parent (in the builder's edge list) has a different `params` in the two tables.
