# Sources of checkpoint2.md

Generated with [checkpoint2.md](checkpoint2.md) by `rq2_growth/checkpoint_pack.py`.

## Number sources

Every number of the pack is read from one cell of a committed file. File, row key, column and format of each are listed here in the order of the text.

| n | file | key | column | format | text |
|---|---|---|---|---|---|
| 1 | `fitness_full.csv` | `reading=pooled` | `label` | text | M2 |
| 2 | `fitness_no_swarm.csv` | `reading=pooled` | `label` | text | M2 |
| 3 | `fitness_quant_collapsed.csv` | `reading=pooled` | `label` | text | M2 |
| 4 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 5 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_lo` | `value` | g3 | 0.922 |
| 6 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 7 | `fitness_full.csv` | `reading=pooled` | `phi` | g3 | 0.0416 |
| 8 | `fitness_full.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000689 |
| 9 | `fitness_full.csv` | `reading=pooled` | `gain` | g3 | 0.0777 |
| 10 | `fitness_full.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.0416 |
| 11 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 12 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_lo` | `value` | g3 | 0.919 |
| 13 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 14 | `fitness_no_swarm.csv` | `reading=pooled` | `phi` | g3 | 0.0503 |
| 15 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000379 |
| 16 | `fitness_no_swarm.csv` | `reading=pooled` | `gain` | g3 | 0.0738 |
| 17 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.00481 |
| 18 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta` | `value` | g3 | 1 |
| 19 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_lo` | `value` | g3 | 0.955 |
| 20 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_hi` | `value` | g3 | 1.06 |
| 21 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi` | g3 | 0.0667 |
| 22 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.00331 |
| 23 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain` | g3 | 0.0888 |
| 24 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.0393 |
| 25 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_networks` | `value` | count | 30 |
| 26 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_called` | `value` | count | 28 |
| 27 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_undetermined` | `value` | count | 2 |
| 28 | `fitness_rule.csv` | `version=full threshold=phi` | `value` | g3 | 0.0253 |
| 29 | `fitness_rule.csv` | `version=full threshold=phi` | `lower_edge` | g3 | 0.000765 |
| 30 | `fitness_rule.csv` | `version=full threshold=phi` | `upper_edge` | g3 | 0.179 |
| 31 | `fitness_rule.csv` | `version=full threshold=phi` | `set_by` | text | phi_floor:M2_s0.25 |
| 32 | `fitness_rule.csv` | `version=full threshold=phi` | `separated` | yesno | yes |
| 33 | `fitness_rule.csv` | `version=full threshold=gain` | `value` | g3 | 0.000154 |
| 34 | `fitness_rule.csv` | `version=full threshold=gain` | `lower_edge` | g3 | 6.37e-05 |
| 35 | `fitness_rule.csv` | `version=full threshold=gain` | `upper_edge` | g3 | 0.00486 |
| 36 | `fitness_rule.csv` | `version=full threshold=gain` | `set_by` | text | null_edge |
| 37 | `fitness_rule.csv` | `version=full threshold=gain` | `separated` | yesno | yes |
| 38 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `value` | g3 | 0.493 |
| 39 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `lower_edge` | g3 | -0.00474 |
| 40 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `upper_edge` | g3 | 0.991 |
| 41 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `set_by` | text | midpoint |
| 42 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `separated` | yesno | yes |
| 43 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `value` | g3 | -0.0484 |
| 44 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `lower_edge` | g3 | -0.782 |
| 45 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `upper_edge` | g3 | 0.685 |
| 46 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `set_by` | text | midpoint |
| 47 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `separated` | yesno | yes |
| 48 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `value` | g3 | 0.0218 |
| 49 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `lower_edge` | g3 | 0.00205 |
| 50 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `upper_edge` | g3 | 0.179 |
| 51 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `set_by` | text | phi_floor:M2_s0.25 |
| 52 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `separated` | yesno | yes |
| 53 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `value` | g3 | 7.78e-05 |
| 54 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `lower_edge` | g3 | 3.35e-05 |
| 55 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `upper_edge` | g3 | 0.00246 |
| 56 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `set_by` | text | null_edge |
| 57 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `separated` | yesno | yes |
| 58 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `value` | g3 | -0.0031 |
| 59 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `lower_edge` | g3 | -1 |
| 60 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `upper_edge` | g3 | 0.994 |
| 61 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `set_by` | text | midpoint |
| 62 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `separated` | yesno | yes |
| 63 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `value` | g3 | 0.0571 |
| 64 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `lower_edge` | g3 | -0.767 |
| 65 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `upper_edge` | g3 | 0.881 |
| 66 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `set_by` | text | midpoint |
| 67 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `separated` | yesno | yes |
| 68 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `value` | g3 | 0.0269 |
| 69 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `lower_edge` | g3 | 0.00331 |
| 70 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `upper_edge` | g3 | 0.179 |
| 71 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `set_by` | text | phi_floor:fitness_only_lognormal_s0.25 |
| 72 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `separated` | yesno | yes |
| 73 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `value` | g3 | 0.000472 |
| 74 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `lower_edge` | g3 | 0.0002 |
| 75 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `upper_edge` | g3 | -0.00277 |
| 76 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `set_by` | text | null_edge |
| 77 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `separated` | yesno | yes |
| 78 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `value` | g3 | 0.492 |
| 79 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `lower_edge` | g3 | -0.00667 |
| 80 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `upper_edge` | g3 | 0.991 |
| 81 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `set_by` | text | midpoint |
| 82 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `separated` | yesno | yes |
| 83 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `value` | g3 | -0.0708 |
| 84 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `lower_edge` | g3 | -0.745 |
| 85 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `upper_edge` | g3 | 0.603 |
| 86 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `set_by` | text | midpoint |
| 87 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `separated` | yesno | yes |
| 88 | `numbers_fitness_recovery.csv` | `version= group= series= name=n_calib` | `value` | calib_range | 1 to 10 |
| 89 | `numbers_fitness_recovery.csv` | `version= group= series= name=test_seeds` | `value` | seed_list | 301 to 310 |
| 90 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=a` | `value` | g3 | 0.0536 |
| 91 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 92 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_lo` | `value` | g3 | 0.922 |
| 93 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 94 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `a` | g3 | 0.119 |
| 95 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `beta` | g3 | 1.06 |
| 96 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `beta_lo` | g3 | 0.899 |
| 97 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `beta_hi` | g3 | 1.21 |
| 98 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `a` | g3 | 0.125 |
| 99 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `beta` | g3 | 1.03 |
| 100 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `beta_lo` | g3 | 0.758 |
| 101 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `beta_hi` | g3 | 1.27 |
| 102 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `a` | g3 | 0.0365 |
| 103 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `beta` | g3 | 1.02 |
| 104 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `beta_lo` | g3 | 0.921 |
| 105 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `beta_hi` | g3 | 1.11 |
| 106 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `a` | g3 | 0.0442 |
| 107 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `beta` | g3 | 1.09 |
| 108 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `beta_lo` | g3 | 0.916 |
| 109 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `beta_hi` | g3 | 1.26 |
| 110 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `a` | g3 | 0.0611 |
| 111 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 112 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.383 |
| 113 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.38 |
| 114 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.151 |
| 115 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 116 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.693 |
| 117 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.43 |
| 118 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.0332 |
| 119 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 120 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.191 |
| 121 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.2 |
| 122 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `a` | g3 | 0.556 |
| 123 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 124 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.194 |
| 125 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.48 |
| 126 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=fe_beta` | `value` | g3 | 0.683 |
| 127 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 128 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta` | `value` | g3 | 0.775 |
| 129 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.7 |
| 130 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.875 |
| 131 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta` | `value` | g3 | 0.993 |
| 132 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.812 |
| 133 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.13 |
| 134 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `verdict` | text | differ |
| 135 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `p_adj` | g3 | 0.0264 |
| 136 | `kernel_families_tests.csv` | `version=full test=bases_beta_equal series=all window=base_25m` | `verdict` | text | no detected difference |
| 137 | `kernel_families_tests.csv` | `version=full test=bases_beta_equal series=all window=base_25m` | `p_adj` | g3 | 0.44 |
| 138 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=a` | `value` | g3 | 0.101 |
| 139 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 140 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_lo` | `value` | g3 | 0.919 |
| 141 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 142 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `a` | g3 | 0.119 |
| 143 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `beta` | g3 | 1.06 |
| 144 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `beta_lo` | g3 | 0.915 |
| 145 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `beta_hi` | g3 | 1.22 |
| 146 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `a` | g3 | 0.125 |
| 147 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `beta` | g3 | 1.03 |
| 148 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `beta_lo` | g3 | 0.775 |
| 149 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `beta_hi` | g3 | 1.27 |
| 150 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `a` | g3 | 0.105 |
| 151 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `beta` | g3 | 1.02 |
| 152 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `beta_lo` | g3 | 0.921 |
| 153 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `beta_hi` | g3 | 1.12 |
| 154 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `a` | g3 | 0.159 |
| 155 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `beta` | g3 | 1.09 |
| 156 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `beta_lo` | g3 | 0.917 |
| 157 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `beta_hi` | g3 | 1.28 |
| 158 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `a` | g3 | 0.0611 |
| 159 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 160 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.409 |
| 161 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.4 |
| 162 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.151 |
| 163 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 164 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.708 |
| 165 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.42 |
| 166 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.0332 |
| 167 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 168 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.197 |
| 169 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.19 |
| 170 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `a` | g3 | 0.556 |
| 171 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 172 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.196 |
| 173 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.46 |
| 174 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=fe_beta` | `value` | g3 | 0.908 |
| 175 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 176 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta` | `value` | g3 | 0.754 |
| 177 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.688 |
| 178 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.84 |
| 179 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta` | `value` | g3 | 1 |
| 180 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.84 |
| 181 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.14 |
| 182 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `verdict` | text | differ |
| 183 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `p_adj` | g3 | 0.00646 |
| 184 | `kernel_families_tests.csv` | `version=no_swarm test=bases_beta_equal series=all window=base_25m` | `verdict` | text | no detected difference |
| 185 | `kernel_families_tests.csv` | `version=no_swarm test=bases_beta_equal series=all window=base_25m` | `p_adj` | g3 | 0.441 |
| 186 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=a` | `value` | g3 | 0.0229 |
| 187 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta` | `value` | g3 | 1 |
| 188 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_lo` | `value` | g3 | 0.955 |
| 189 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_hi` | `value` | g3 | 1.06 |
| 190 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `a` | g3 | 0.0642 |
| 191 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `beta` | g3 | 1.05 |
| 192 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `beta_lo` | g3 | 0.95 |
| 193 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `beta_hi` | g3 | 1.18 |
| 194 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `a` | g3 | 0.117 |
| 195 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `beta` | g3 | 1.11 |
| 196 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `beta_lo` | g3 | 0.998 |
| 197 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `beta_hi` | g3 | 1.25 |
| 198 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `a` | g3 | 0.01 |
| 199 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `beta` | g3 | 0.994 |
| 200 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `beta_lo` | g3 | 0.937 |
| 201 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `beta_hi` | g3 | 1.05 |
| 202 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `a` | g3 | 0.049 |
| 203 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `beta` | g3 | 1.21 |
| 204 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `beta_lo` | g3 | 1.11 |
| 205 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `beta_hi` | g3 | 1.37 |
| 206 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `a` | g3 | 0.0737 |
| 207 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.944 |
| 208 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.664 |
| 209 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.3 |
| 210 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.214 |
| 211 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 1.2 |
| 212 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.979 |
| 213 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.53 |
| 214 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.0169 |
| 215 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.702 |
| 216 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.496 |
| 217 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 0.936 |
| 218 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `a` | g3 | 3.71 |
| 219 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 2.8 |
| 220 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 1.45 |
| 221 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 4 |
| 222 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=fe_beta` | `value` | g3 | 0.652 |
| 223 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=pooled_beta` | `value` | g3 | 1 |
| 224 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta` | `value` | g3 | 0.752 |
| 225 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.671 |
| 226 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.85 |
| 227 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta` | `value` | g3 | 1.01 |
| 228 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.953 |
| 229 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.08 |
| 230 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `verdict` | text | differ |
| 231 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `p_adj` | g3 | 4.79e-06 |
| 232 | `kernel_families_tests.csv` | `version=quant_collapsed test=bases_beta_equal series=all window=base_25m` | `verdict` | text | differ |
| 233 | `kernel_families_tests.csv` | `version=quant_collapsed test=bases_beta_equal series=all window=base_25m` | `p_adj` | g3 | 6.85e-06 |
| 234 | `fitness_full.csv` | `reading=pooled` | `n_selected` | count | 2,081 |
| 235 | `fitness_full.csv` | `reading=pooled` | `hit_share` | percent | 87.7% |
| 236 | `fitness_full.csv` | `reading=pooled` | `sd_log_eta` | g3 | 0.382 |
| 237 | `fitness_full.csv` | `reading=pooled` | `phi` | g3 | 0.0416 |
| 238 | `fitness_full.csv` | `reading=pooled` | `phi_null_p97_5` | g3 | 0.000665 |
| 239 | `fitness_full.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000689 |
| 240 | `fitness_full.csv` | `reading=pooled` | `phi_rank_p` | g3 | 0.0476 |
| 241 | `fitness_full.csv` | `reading=pooled` | `gain` | g3 | 0.0777 |
| 242 | `fitness_full.csv` | `reading=pooled` | `gain_lo` | g3 | 0.0343 |
| 243 | `fitness_full.csv` | `reading=pooled` | `gain_hi` | g3 | 0.121 |
| 244 | `fitness_full.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.0416 |
| 245 | `fitness_full.csv` | `reading=pooled` | `n_shuffles` | count | 200 |
| 246 | `fitness_full.csv` | `reading=Llama` | `n_selected` | count | 439 |
| 247 | `fitness_full.csv` | `reading=Llama` | `hit_share` | percent | 84.2% |
| 248 | `fitness_full.csv` | `reading=Llama` | `sd_log_eta` | g3 | 0.414 |
| 249 | `fitness_full.csv` | `reading=Llama` | `phi` | g3 | 0.0542 |
| 250 | `fitness_full.csv` | `reading=Llama` | `phi_null_p97_5` | g3 | 0.000687 |
| 251 | `fitness_full.csv` | `reading=Llama` | `phi_null_max` | g3 | 0.000688 |
| 252 | `fitness_full.csv` | `reading=Llama` | `phi_rank_p` | g3 | 0.0476 |
| 253 | `fitness_full.csv` | `reading=Llama` | `gain` | g3 | 0.0772 |
| 254 | `fitness_full.csv` | `reading=Llama` | `gain_lo` | g3 | 0.0242 |
| 255 | `fitness_full.csv` | `reading=Llama` | `gain_hi` | g3 | 0.124 |
| 256 | `fitness_full.csv` | `reading=Llama` | `gain_shuffle_p95` | g3 | 0.0018 |
| 257 | `fitness_full.csv` | `reading=Llama` | `n_shuffles` | count | 200 |
| 258 | `fitness_full.csv` | `reading=Mistral` | `n_selected` | count | 381 |
| 259 | `fitness_full.csv` | `reading=Mistral` | `hit_share` | percent | 77.2% |
| 260 | `fitness_full.csv` | `reading=Mistral` | `sd_log_eta` | g3 | 0.369 |
| 261 | `fitness_full.csv` | `reading=Mistral` | `phi` | g3 | 0.0372 |
| 262 | `fitness_full.csv` | `reading=Mistral` | `phi_null_p97_5` | g3 | n/a |
| 263 | `fitness_full.csv` | `reading=Mistral` | `phi_null_max` | g3 | n/a |
| 264 | `fitness_full.csv` | `reading=Mistral` | `phi_rank_p` | g3 | n/a |
| 265 | `fitness_full.csv` | `reading=Mistral` | `gain` | g3 | 0.0506 |
| 266 | `fitness_full.csv` | `reading=Mistral` | `gain_lo` | g3 | -0.0085 |
| 267 | `fitness_full.csv` | `reading=Mistral` | `gain_hi` | g3 | 0.108 |
| 268 | `fitness_full.csv` | `reading=Mistral` | `gain_shuffle_p95` | g3 | 0.0162 |
| 269 | `fitness_full.csv` | `reading=Mistral` | `n_shuffles` | count | 200 |
| 270 | `fitness_full.csv` | `reading=Qwen` | `n_selected` | count | 973 |
| 271 | `fitness_full.csv` | `reading=Qwen` | `hit_share` | percent | 89.7% |
| 272 | `fitness_full.csv` | `reading=Qwen` | `sd_log_eta` | g3 | 0.366 |
| 273 | `fitness_full.csv` | `reading=Qwen` | `phi` | g3 | 0.0358 |
| 274 | `fitness_full.csv` | `reading=Qwen` | `phi_null_p97_5` | g3 | 0.106 |
| 275 | `fitness_full.csv` | `reading=Qwen` | `phi_null_max` | g3 | 0.123 |
| 276 | `fitness_full.csv` | `reading=Qwen` | `phi_rank_p` | g3 | 0.3 |
| 277 | `fitness_full.csv` | `reading=Qwen` | `gain` | g3 | 0.0571 |
| 278 | `fitness_full.csv` | `reading=Qwen` | `gain_lo` | g3 | 0.00756 |
| 279 | `fitness_full.csv` | `reading=Qwen` | `gain_hi` | g3 | 0.102 |
| 280 | `fitness_full.csv` | `reading=Qwen` | `gain_shuffle_p95` | g3 | 0.105 |
| 281 | `fitness_full.csv` | `reading=Qwen` | `n_shuffles` | count | 200 |
| 282 | `fitness_full.csv` | `reading=Gemma` | `n_selected` | count | 288 |
| 283 | `fitness_full.csv` | `reading=Gemma` | `hit_share` | percent | 90.0% |
| 284 | `fitness_full.csv` | `reading=Gemma` | `sd_log_eta` | g3 | 0.33 |
| 285 | `fitness_full.csv` | `reading=Gemma` | `phi` | g3 | 0.0189 |
| 286 | `fitness_full.csv` | `reading=Gemma` | `phi_null_p97_5` | g3 | n/a |
| 287 | `fitness_full.csv` | `reading=Gemma` | `phi_null_max` | g3 | n/a |
| 288 | `fitness_full.csv` | `reading=Gemma` | `phi_rank_p` | g3 | n/a |
| 289 | `fitness_full.csv` | `reading=Gemma` | `gain` | g3 | 0.0213 |
| 290 | `fitness_full.csv` | `reading=Gemma` | `gain_lo` | g3 | -0.0316 |
| 291 | `fitness_full.csv` | `reading=Gemma` | `gain_hi` | g3 | 0.0535 |
| 292 | `fitness_full.csv` | `reading=Gemma` | `gain_shuffle_p95` | g3 | 0.0187 |
| 293 | `fitness_full.csv` | `reading=Gemma` | `n_shuffles` | count | 200 |
| 294 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `n_selected` | count | 105 |
| 295 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `hit_share` | percent | 83.6% |
| 296 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `sd_log_eta` | g3 | 0.472 |
| 297 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `phi` | g3 | 0.0596 |
| 298 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain` | g3 | 0.0932 |
| 299 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain_lo` | g3 | 0.0329 |
| 300 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain_hi` | g3 | 0.207 |
| 301 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain_shuffle_p95` | g3 | 0.00199 |
| 302 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `n_shuffles` | count | 200 |
| 303 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `n_selected` | count | 77 |
| 304 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `hit_share` | percent | 83.1% |
| 305 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `sd_log_eta` | g3 | 0.393 |
| 306 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `phi` | g3 | 0.0445 |
| 307 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain` | g3 | 0.0231 |
| 308 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain_lo` | g3 | -0.0478 |
| 309 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain_hi` | g3 | 0.0627 |
| 310 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00408 |
| 311 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `n_shuffles` | count | 200 |
| 312 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `n_selected` | count | 88 |
| 313 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `hit_share` | percent | 88.5% |
| 314 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `sd_log_eta` | g3 | 0.348 |
| 315 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `phi` | g3 | 0.0348 |
| 316 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain` | g3 | 0.0956 |
| 317 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain_lo` | g3 | 0.0347 |
| 318 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain_hi` | g3 | 0.177 |
| 319 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain_shuffle_p95` | g3 | 0.000291 |
| 320 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `n_shuffles` | count | 200 |
| 321 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `n_selected` | count | 55 |
| 322 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `hit_share` | percent | 67.4% |
| 323 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `sd_log_eta` | g3 | 0.454 |
| 324 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `phi` | g3 | 0.0126 |
| 325 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain` | g3 | 0.0937 |
| 326 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain_lo` | g3 | -0.153 |
| 327 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain_hi` | g3 | 0.144 |
| 328 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain_shuffle_p95` | g3 | 0.00123 |
| 329 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `n_shuffles` | count | 200 |
| 330 | `fitness_full.csv` | `reading=pooled` | `label` | text | M2 |
| 331 | `fitness_full.csv` | `reading=pooled` | `rule_reason` | text | fitness yes: phi test yes: phi 0.04163 vs T_phi 0.02535; hold-out test yes: gain 0.07772 vs T_gain 0.0001544 and shuffle p95 0.04164; PA yes: fe_beta 0.683 vs T_fe_beta -0.04835 |
| 332 | `fitness_no_swarm.csv` | `reading=pooled` | `n_selected` | count | 2,081 |
| 333 | `fitness_no_swarm.csv` | `reading=pooled` | `hit_share` | percent | 83.9% |
| 334 | `fitness_no_swarm.csv` | `reading=pooled` | `sd_log_eta` | g3 | 0.398 |
| 335 | `fitness_no_swarm.csv` | `reading=pooled` | `phi` | g3 | 0.0503 |
| 336 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_null_p97_5` | g3 | 0.000351 |
| 337 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000379 |
| 338 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_rank_p` | g3 | 0.0476 |
| 339 | `fitness_no_swarm.csv` | `reading=pooled` | `gain` | g3 | 0.0738 |
| 340 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_lo` | g3 | 0.038 |
| 341 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_hi` | g3 | 0.109 |
| 342 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.00481 |
| 343 | `fitness_no_swarm.csv` | `reading=pooled` | `n_shuffles` | count | 200 |
| 344 | `fitness_no_swarm.csv` | `reading=Llama` | `n_selected` | count | 439 |
| 345 | `fitness_no_swarm.csv` | `reading=Llama` | `hit_share` | percent | 84.2% |
| 346 | `fitness_no_swarm.csv` | `reading=Llama` | `sd_log_eta` | g3 | 0.414 |
| 347 | `fitness_no_swarm.csv` | `reading=Llama` | `phi` | g3 | 0.0542 |
| 348 | `fitness_no_swarm.csv` | `reading=Llama` | `phi_null_p97_5` | g3 | 0.000365 |
| 349 | `fitness_no_swarm.csv` | `reading=Llama` | `phi_null_max` | g3 | 0.000403 |
| 350 | `fitness_no_swarm.csv` | `reading=Llama` | `phi_rank_p` | g3 | 0.0476 |
| 351 | `fitness_no_swarm.csv` | `reading=Llama` | `gain` | g3 | 0.0772 |
| 352 | `fitness_no_swarm.csv` | `reading=Llama` | `gain_lo` | g3 | 0.026 |
| 353 | `fitness_no_swarm.csv` | `reading=Llama` | `gain_hi` | g3 | 0.122 |
| 354 | `fitness_no_swarm.csv` | `reading=Llama` | `gain_shuffle_p95` | g3 | 0.00165 |
| 355 | `fitness_no_swarm.csv` | `reading=Llama` | `n_shuffles` | count | 200 |
| 356 | `fitness_no_swarm.csv` | `reading=Mistral` | `n_selected` | count | 381 |
| 357 | `fitness_no_swarm.csv` | `reading=Mistral` | `hit_share` | percent | 77.2% |
| 358 | `fitness_no_swarm.csv` | `reading=Mistral` | `sd_log_eta` | g3 | 0.369 |
| 359 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi` | g3 | 0.0372 |
| 360 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi_null_p97_5` | g3 | 0.00903 |
| 361 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi_null_max` | g3 | 0.00903 |
| 362 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi_rank_p` | g3 | 0.5 |
| 363 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain` | g3 | 0.0506 |
| 364 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain_lo` | g3 | -0.00553 |
| 365 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain_hi` | g3 | 0.101 |
| 366 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain_shuffle_p95` | g3 | 0.00806 |
| 367 | `fitness_no_swarm.csv` | `reading=Mistral` | `n_shuffles` | count | 200 |
| 368 | `fitness_no_swarm.csv` | `reading=Qwen` | `n_selected` | count | 973 |
| 369 | `fitness_no_swarm.csv` | `reading=Qwen` | `hit_share` | percent | 85.6% |
| 370 | `fitness_no_swarm.csv` | `reading=Qwen` | `sd_log_eta` | g3 | 0.439 |
| 371 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi` | g3 | 0.0629 |
| 372 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi_null_p97_5` | g3 | 0.00193 |
| 373 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi_null_max` | g3 | 0.00207 |
| 374 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi_rank_p` | g3 | 0.0769 |
| 375 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain` | g3 | 0.0523 |
| 376 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain_lo` | g3 | 0.00917 |
| 377 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain_hi` | g3 | 0.0902 |
| 378 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain_shuffle_p95` | g3 | 0.00592 |
| 379 | `fitness_no_swarm.csv` | `reading=Qwen` | `n_shuffles` | count | 200 |
| 380 | `fitness_no_swarm.csv` | `reading=Gemma` | `n_selected` | count | 288 |
| 381 | `fitness_no_swarm.csv` | `reading=Gemma` | `hit_share` | percent | 82.2% |
| 382 | `fitness_no_swarm.csv` | `reading=Gemma` | `sd_log_eta` | g3 | 0.301 |
| 383 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi` | g3 | 0.0243 |
| 384 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi_null_p97_5` | g3 | n/a |
| 385 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi_null_max` | g3 | n/a |
| 386 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi_rank_p` | g3 | n/a |
| 387 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain` | g3 | 0.00894 |
| 388 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain_lo` | g3 | -0.0177 |
| 389 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain_hi` | g3 | 0.0373 |
| 390 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain_shuffle_p95` | g3 | 0.00252 |
| 391 | `fitness_no_swarm.csv` | `reading=Gemma` | `n_shuffles` | count | 200 |
| 392 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `n_selected` | count | 105 |
| 393 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `hit_share` | percent | 83.6% |
| 394 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `sd_log_eta` | g3 | 0.472 |
| 395 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `phi` | g3 | 0.0596 |
| 396 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain` | g3 | 0.0932 |
| 397 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain_lo` | g3 | 0.035 |
| 398 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain_hi` | g3 | 0.214 |
| 399 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain_shuffle_p95` | g3 | 0.00338 |
| 400 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `n_shuffles` | count | 200 |
| 401 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `n_selected` | count | 77 |
| 402 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `hit_share` | percent | 83.1% |
| 403 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `sd_log_eta` | g3 | 0.393 |
| 404 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `phi` | g3 | 0.0445 |
| 405 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain` | g3 | 0.0231 |
| 406 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain_lo` | g3 | -0.0535 |
| 407 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain_hi` | g3 | 0.0657 |
| 408 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00407 |
| 409 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `n_shuffles` | count | 200 |
| 410 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `n_selected` | count | 88 |
| 411 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `hit_share` | percent | 88.5% |
| 412 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `sd_log_eta` | g3 | 0.463 |
| 413 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `phi` | g3 | 0.068 |
| 414 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain` | g3 | 0.121 |
| 415 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain_lo` | g3 | 0.0153 |
| 416 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain_hi` | g3 | 0.212 |
| 417 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00291 |
| 418 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `n_shuffles` | count | 200 |
| 419 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `n_selected` | count | 55 |
| 420 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `hit_share` | percent | 67.4% |
| 421 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `sd_log_eta` | g3 | 0.302 |
| 422 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `phi` | g3 | 0.00942 |
| 423 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain` | g3 | 0.114 |
| 424 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain_lo` | g3 | -0.0487 |
| 425 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain_hi` | g3 | 0.157 |
| 426 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain_shuffle_p95` | g3 | 0.00275 |
| 427 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `n_shuffles` | count | 200 |
| 428 | `fitness_no_swarm.csv` | `reading=pooled` | `label` | text | M2 |
| 429 | `fitness_no_swarm.csv` | `reading=pooled` | `rule_reason` | text | fitness yes: phi test yes: phi 0.05031 vs T_phi 0.02176; hold-out test yes: gain 0.07385 vs T_gain 7.784e-05 and shuffle p95 0.004807; PA yes: fe_beta 0.9082 vs T_fe_beta 0.05714 |
| 430 | `fitness_quant_collapsed.csv` | `reading=pooled` | `n_selected` | count | 1,099 |
| 431 | `fitness_quant_collapsed.csv` | `reading=pooled` | `hit_share` | percent | 94.3% |
| 432 | `fitness_quant_collapsed.csv` | `reading=pooled` | `sd_log_eta` | g3 | 0.421 |
| 433 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi` | g3 | 0.0667 |
| 434 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_null_p97_5` | g3 | 0.00324 |
| 435 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.00331 |
| 436 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_rank_p` | g3 | 0.0476 |
| 437 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain` | g3 | 0.0888 |
| 438 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_lo` | g3 | 0.044 |
| 439 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_hi` | g3 | 0.13 |
| 440 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.0393 |
| 441 | `fitness_quant_collapsed.csv` | `reading=pooled` | `n_shuffles` | count | 200 |
| 442 | `fitness_quant_collapsed.csv` | `reading=Llama` | `n_selected` | count | 265 |
| 443 | `fitness_quant_collapsed.csv` | `reading=Llama` | `hit_share` | percent | 91.3% |
| 444 | `fitness_quant_collapsed.csv` | `reading=Llama` | `sd_log_eta` | g3 | 0.456 |
| 445 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi` | g3 | 0.0688 |
| 446 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi_null_p97_5` | g3 | 0.00326 |
| 447 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi_null_max` | g3 | 0.00334 |
| 448 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi_rank_p` | g3 | 0.0476 |
| 449 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain` | g3 | 0.0282 |
| 450 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain_lo` | g3 | -0.0234 |
| 451 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain_hi` | g3 | 0.0843 |
| 452 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain_shuffle_p95` | g3 | 0.00225 |
| 453 | `fitness_quant_collapsed.csv` | `reading=Llama` | `n_shuffles` | count | 200 |
| 454 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `n_selected` | count | 219 |
| 455 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `hit_share` | percent | 86.5% |
| 456 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `sd_log_eta` | g3 | 0.383 |
| 457 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi` | g3 | 0.0447 |
| 458 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi_null_p97_5` | g3 | n/a |
| 459 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi_null_max` | g3 | n/a |
| 460 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi_rank_p` | g3 | n/a |
| 461 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain` | g3 | 0.0438 |
| 462 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain_lo` | g3 | -0.0365 |
| 463 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain_hi` | g3 | 0.114 |
| 464 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain_shuffle_p95` | g3 | 0.00425 |
| 465 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `n_shuffles` | count | 200 |
| 466 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `n_selected` | count | 472 |
| 467 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `hit_share` | percent | 95.8% |
| 468 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `sd_log_eta` | g3 | 0.41 |
| 469 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi` | g3 | 0.0759 |
| 470 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi_null_p97_5` | g3 | 0.0179 |
| 471 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi_null_max` | g3 | 0.0179 |
| 472 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi_rank_p` | g3 | 0.5 |
| 473 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain` | g3 | 0.0836 |
| 474 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain_lo` | g3 | 0.0356 |
| 475 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain_hi` | g3 | 0.13 |
| 476 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain_shuffle_p95` | g3 | 0.174 |
| 477 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `n_shuffles` | count | 200 |
| 478 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `n_selected` | count | 143 |
| 479 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `hit_share` | percent | 95.5% |
| 480 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `sd_log_eta` | g3 | 0.398 |
| 481 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi` | g3 | 0.0403 |
| 482 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi_null_p97_5` | g3 | n/a |
| 483 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi_null_max` | g3 | n/a |
| 484 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi_rank_p` | g3 | n/a |
| 485 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain` | g3 | 0.0378 |
| 486 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain_lo` | g3 | -0.124 |
| 487 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain_hi` | g3 | 0.137 |
| 488 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain_shuffle_p95` | g3 | 0.0188 |
| 489 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `n_shuffles` | count | 200 |
| 490 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `n_selected` | count | 49 |
| 491 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `hit_share` | percent | 90.7% |
| 492 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `sd_log_eta` | g3 | 0.485 |
| 493 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `phi` | g3 | 0.0664 |
| 494 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain` | g3 | 0.0413 |
| 495 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain_lo` | g3 | -0.0134 |
| 496 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain_hi` | g3 | 0.225 |
| 497 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain_shuffle_p95` | g3 | 0.00159 |
| 498 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `n_shuffles` | count | 200 |
| 499 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `n_selected` | count | 51 |
| 500 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `hit_share` | percent | 90.7% |
| 501 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `sd_log_eta` | g3 | 0.325 |
| 502 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `phi` | g3 | 0.0396 |
| 503 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain` | g3 | 0.00924 |
| 504 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain_lo` | g3 | -0.112 |
| 505 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain_hi` | g3 | 0.0572 |
| 506 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00171 |
| 507 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `n_shuffles` | count | 200 |
| 508 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `n_selected` | count | 46 |
| 509 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `hit_share` | percent | 95.2% |
| 510 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `sd_log_eta` | g3 | 0.412 |
| 511 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `phi` | g3 | 0.0768 |
| 512 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain` | g3 | 0.085 |
| 513 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain_lo` | g3 | 0.0211 |
| 514 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain_hi` | g3 | 0.179 |
| 515 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00049 |
| 516 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `n_shuffles` | count | 200 |
| 517 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `n_selected` | count | 36 |
| 518 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `hit_share` | percent | 75.6% |
| 519 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `sd_log_eta` | g3 | 0.474 |
| 520 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `phi` | g3 | 0.0176 |
| 521 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain` | g3 | 0.0098 |
| 522 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain_lo` | g3 | -0.141 |
| 523 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain_hi` | g3 | 0.205 |
| 524 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain_shuffle_p95` | g3 | 0.000673 |
| 525 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `n_shuffles` | count | 200 |
| 526 | `fitness_quant_collapsed.csv` | `reading=pooled` | `label` | text | M2 |
| 527 | `fitness_quant_collapsed.csv` | `reading=pooled` | `rule_reason` | text | fitness yes: phi test yes: phi 0.06669 vs T_phi 0.02693; hold-out test yes: gain 0.08882 vs T_gain 0.0004715 and shuffle p95 0.03927; PA yes: fe_beta 0.6518 vs T_fe_beta -0.07078 |
| 528 | `fitness_full.csv` | `reading=pooled` | `phi` | g3 | 0.0416 |
| 529 | `fitness_full.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000689 |
| 530 | `fitness_full.csv` | `reading=pooled` | `phi_dedupe` | g3 | 0.0719 |
| 531 | `numbers_fitness_null.csv` | `version=full group=pooled series= name=phi_dedupe_max` | `value` | g3 | 0.0194 |
| 532 | `fitness_full.csv` | `reading=pooled` | `gain` | g3 | 0.0777 |
| 533 | `fitness_full.csv` | `reading=pooled` | `gain_null_max` | g3 | 6.37e-05 |
| 534 | `fitness_full.csv` | `reading=pooled` | `gain_dedupe` | g3 | 0.104 |
| 535 | `numbers_fitness_null.csv` | `version=full group=pooled series= name=gain_dedupe_max` | `value` | g3 | 0.00822 |
| 536 | `fitness_no_swarm.csv` | `reading=pooled` | `phi` | g3 | 0.0503 |
| 537 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000379 |
| 538 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_dedupe` | g3 | 0.0813 |
| 539 | `numbers_fitness_null.csv` | `version=no_swarm group=pooled series= name=phi_dedupe_max` | `value` | g3 | 0.00813 |
| 540 | `fitness_no_swarm.csv` | `reading=pooled` | `gain` | g3 | 0.0738 |
| 541 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_null_max` | g3 | 3.35e-05 |
| 542 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_dedupe` | g3 | 0.092 |
| 543 | `numbers_fitness_null.csv` | `version=no_swarm group=pooled series= name=gain_dedupe_max` | `value` | g3 | 0.00659 |
| 544 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi` | g3 | 0.0667 |
| 545 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.00331 |
| 546 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_dedupe` | g3 | 0.11 |
| 547 | `numbers_fitness_null.csv` | `version=quant_collapsed group=pooled series= name=phi_dedupe_max` | `value` | g3 | 0.0314 |
| 548 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain` | g3 | 0.0888 |
| 549 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_null_max` | g3 | 0.0002 |
| 550 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_dedupe` | g3 | 0.13 |
| 551 | `numbers_fitness_null.csv` | `version=quant_collapsed group=pooled series= name=gain_dedupe_max` | `value` | g3 | 0.0138 |
| 552 | `numbers_aging_rule.csv` | `version=full group=pop_aging series= name=n_networks` | `value` | count | 10 |
| 553 | `numbers_aging_rule.csv` | `version=full group=pop_aging series= name=n_called_fitness` | `value` | count | 9 |
| 554 | `numbers_aging_rule.csv` | `version=full group=pop_aging series= name=n_undetermined` | `value` | count | 1 |
| 555 | `numbers_aging_rule.csv` | `version=full group=pop_fitness_aging series= name=n_networks` | `value` | count | 10 |
| 556 | `numbers_aging_rule.csv` | `version=full group=pop_fitness_aging series= name=n_called_fitness` | `value` | count | 10 |
| 557 | `numbers_aging_rule.csv` | `version=full group=pop_fitness_aging series= name=n_undetermined` | `value` | count | 0 |
| 558 | `numbers_aging_rule.csv` | `version=no_swarm group=pop_aging series= name=n_networks` | `value` | count | 10 |
| 559 | `numbers_aging_rule.csv` | `version=no_swarm group=pop_aging series= name=n_called_fitness` | `value` | count | 9 |
| 560 | `numbers_aging_rule.csv` | `version=no_swarm group=pop_aging series= name=n_undetermined` | `value` | count | 1 |
| 561 | `numbers_aging_rule.csv` | `version=no_swarm group=pop_fitness_aging series= name=n_networks` | `value` | count | 10 |
| 562 | `numbers_aging_rule.csv` | `version=no_swarm group=pop_fitness_aging series= name=n_called_fitness` | `value` | count | 10 |
| 563 | `numbers_aging_rule.csv` | `version=no_swarm group=pop_fitness_aging series= name=n_undetermined` | `value` | count | 0 |
| 564 | `numbers_aging_rule.csv` | `version=quant_collapsed group=pop_aging series= name=n_networks` | `value` | count | 10 |
| 565 | `numbers_aging_rule.csv` | `version=quant_collapsed group=pop_aging series= name=n_called_fitness` | `value` | count | 10 |
| 566 | `numbers_aging_rule.csv` | `version=quant_collapsed group=pop_aging series= name=n_undetermined` | `value` | count | 0 |
| 567 | `numbers_aging_rule.csv` | `version=quant_collapsed group=pop_fitness_aging series= name=n_networks` | `value` | count | 10 |
| 568 | `numbers_aging_rule.csv` | `version=quant_collapsed group=pop_fitness_aging series= name=n_called_fitness` | `value` | count | 10 |
| 569 | `numbers_aging_rule.csv` | `version=quant_collapsed group=pop_fitness_aging series= name=n_undetermined` | `value` | count | 0 |
| 570 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_networks` | `value` | count | 30 |
| 571 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_called` | `value` | count | 28 |
| 572 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_undetermined` | `value` | count | 2 |
| 573 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=n_seeds` | `value` | count | 10 |
| 574 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.916 |
| 575 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=fe_at_bound_share` | `value` | percent | 30.0% |
| 576 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_M0` | `value` | count | 10 |
| 577 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_M1` | `value` | count | 0 |
| 578 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_fitness_only` | `value` | count | 0 |
| 579 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_M2` | `value` | count | 0 |
| 580 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_undetermined` | `value` | count | 0 |
| 581 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_passed` | `value` | count | 10 |
| 582 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_undetermined` | `value` | count | 0 |
| 583 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_wrong` | `value` | count | 0 |
| 584 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_seeds` | `value` | count | 10 |
| 585 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 586 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_M0` | `value` | count | 0 |
| 587 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_M1` | `value` | count | 9 |
| 588 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_fitness_only` | `value` | count | 0 |
| 589 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_M2` | `value` | count | 0 |
| 590 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_undetermined` | `value` | count | 1 |
| 591 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_passed` | `value` | count | 9 |
| 592 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_undetermined` | `value` | count | 1 |
| 593 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_wrong` | `value` | count | 0 |
| 594 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_seeds` | `value` | count | 10 |
| 595 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 596 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_M0` | `value` | count | 0 |
| 597 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_M1` | `value` | count | 0 |
| 598 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_fitness_only` | `value` | count | 10 |
| 599 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_M2` | `value` | count | 0 |
| 600 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_undetermined` | `value` | count | 0 |
| 601 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_passed` | `value` | count | 10 |
| 602 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_undetermined` | `value` | count | 0 |
| 603 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_wrong` | `value` | count | 0 |
| 604 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_seeds` | `value` | count | 10 |
| 605 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 606 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_M0` | `value` | count | 0 |
| 607 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_M1` | `value` | count | 0 |
| 608 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_fitness_only` | `value` | count | 10 |
| 609 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_M2` | `value` | count | 0 |
| 610 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_undetermined` | `value` | count | 0 |
| 611 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_passed` | `value` | count | 10 |
| 612 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_undetermined` | `value` | count | 0 |
| 613 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_wrong` | `value` | count | 0 |
| 614 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_seeds` | `value` | count | 10 |
| 615 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 616 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_M0` | `value` | count | 0 |
| 617 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_M1` | `value` | count | 0 |
| 618 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_fitness_only` | `value` | count | 0 |
| 619 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_M2` | `value` | count | 9 |
| 620 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_undetermined` | `value` | count | 1 |
| 621 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_passed` | `value` | count | 9 |
| 622 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_undetermined` | `value` | count | 1 |
| 623 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_wrong` | `value` | count | 0 |
| 624 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_seeds` | `value` | count | 10 |
| 625 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 626 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=n_seeds` | `value` | count | 10 |
| 627 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.918 |
| 628 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=fe_at_bound_share` | `value` | percent | 20.0% |
| 629 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_seeds` | `value` | count | 10 |
| 630 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=kernel_beta_mean` | `value` | g3 | 0.913 |
| 631 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=fe_at_bound_share` | `value` | percent | 40.0% |
| 632 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_seeds` | `value` | count | 10 |
| 633 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=kernel_beta_mean` | `value` | g3 | 0.535 |
| 634 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=fe_at_bound_share` | `value` | percent | 100.0% |
| 635 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=n_seeds` | `value` | count | 10 |
| 636 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.917 |
| 637 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=fe_at_bound_share` | `value` | percent | 40.0% |
| 638 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `role` | text | primary |
| 639 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `n` | count | 2,067 |
| 640 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `rho` | g3 | 0.345 |
| 641 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.307 |
| 642 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.383 |
| 643 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `role` | text | secondary |
| 644 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `n` | count | 2,067 |
| 645 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `rho` | g3 | 0.361 |
| 646 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `rho_lo` | g3 | 0.322 |
| 647 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `rho_hi` | g3 | 0.397 |
| 648 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `role` | text | secondary |
| 649 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `n` | count | 2,067 |
| 650 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `rho` | g3 | 0.129 |
| 651 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `rho_lo` | g3 | 0.0878 |
| 652 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `rho_hi` | g3 | 0.172 |
| 653 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `role` | text | primary |
| 654 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `n` | count | 2,077 |
| 655 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `rho` | g3 | -0.127 |
| 656 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `rho_lo` | g3 | -0.167 |
| 657 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `rho_hi` | g3 | -0.0838 |
| 658 | `fitness_outside.csv` | `version=full set=headline measure=official` | `role` | text | control |
| 659 | `fitness_outside.csv` | `version=full set=headline measure=official` | `n` | count | 2,081 |
| 660 | `fitness_outside.csv` | `version=full set=headline measure=official` | `rho` | g3 | 0.147 |
| 661 | `fitness_outside.csv` | `version=full set=headline measure=official` | `rho_lo` | g3 | 0.107 |
| 662 | `fitness_outside.csv` | `version=full set=headline measure=official` | `rho_hi` | g3 | 0.187 |
| 663 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `n` | count | 105 |
| 664 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho` | g3 | 0.544 |
| 665 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.404 |
| 666 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.667 |
| 667 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `n` | count | 105 |
| 668 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `rho` | g3 | 0.0288 |
| 669 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `rho_lo` | g3 | -0.203 |
| 670 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `rho_hi` | g3 | 0.251 |
| 671 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `n` | count | 77 |
| 672 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.5 |
| 673 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.282 |
| 674 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.671 |
| 675 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `n` | count | 77 |
| 676 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `rho` | g3 | 0.255 |
| 677 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `rho_lo` | g3 | -0.00591 |
| 678 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.481 |
| 679 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `n` | count | 83 |
| 680 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.469 |
| 681 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.279 |
| 682 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.636 |
| 683 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `n` | count | 88 |
| 684 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `rho` | g3 | 0.283 |
| 685 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `rho_lo` | g3 | 0.106 |
| 686 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.434 |
| 687 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `n` | count | 55 |
| 688 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho` | g3 | 0.359 |
| 689 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_lo` | g3 | -0.0395 |
| 690 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.663 |
| 691 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `n` | count | 55 |
| 692 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `rho` | g3 | -0.263 |
| 693 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `rho_lo` | g3 | -0.492 |
| 694 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `rho_hi` | g3 | -0.0451 |
| 695 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `role` | text | primary |
| 696 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `n` | count | 2,067 |
| 697 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `rho` | g3 | 0.344 |
| 698 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.303 |
| 699 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.381 |
| 700 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `role` | text | secondary |
| 701 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `n` | count | 2,067 |
| 702 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `rho` | g3 | 0.357 |
| 703 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `rho_lo` | g3 | 0.317 |
| 704 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `rho_hi` | g3 | 0.395 |
| 705 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `role` | text | secondary |
| 706 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `n` | count | 2,067 |
| 707 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `rho` | g3 | 0.12 |
| 708 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `rho_lo` | g3 | 0.0752 |
| 709 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `rho_hi` | g3 | 0.163 |
| 710 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `role` | text | primary |
| 711 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `n` | count | 2,077 |
| 712 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `rho` | g3 | -0.13 |
| 713 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `rho_lo` | g3 | -0.173 |
| 714 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `rho_hi` | g3 | -0.0846 |
| 715 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `role` | text | control |
| 716 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `n` | count | 2,081 |
| 717 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `rho` | g3 | 0.127 |
| 718 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `rho_lo` | g3 | 0.0844 |
| 719 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `rho_hi` | g3 | 0.17 |
| 720 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `n` | count | 105 |
| 721 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho` | g3 | 0.544 |
| 722 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.405 |
| 723 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.666 |
| 724 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `n` | count | 105 |
| 725 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `rho` | g3 | 0.0288 |
| 726 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `rho_lo` | g3 | -0.218 |
| 727 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `rho_hi` | g3 | 0.247 |
| 728 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `n` | count | 77 |
| 729 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.5 |
| 730 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.27 |
| 731 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.662 |
| 732 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `n` | count | 77 |
| 733 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `rho` | g3 | 0.255 |
| 734 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `rho_lo` | g3 | 0.0108 |
| 735 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.481 |
| 736 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `n` | count | 83 |
| 737 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.483 |
| 738 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.303 |
| 739 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.633 |
| 740 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `n` | count | 88 |
| 741 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `rho` | g3 | 0.276 |
| 742 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `rho_lo` | g3 | 0.108 |
| 743 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.437 |
| 744 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `n` | count | 55 |
| 745 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho` | g3 | 0.471 |
| 746 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.164 |
| 747 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.732 |
| 748 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `n` | count | 55 |
| 749 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `rho` | g3 | -0.269 |
| 750 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `rho_lo` | g3 | -0.568 |
| 751 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `rho_hi` | g3 | 0.0599 |
| 752 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `role` | text | primary |
| 753 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `n` | count | 1,092 |
| 754 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `rho` | g3 | 0.333 |
| 755 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.276 |
| 756 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.389 |
| 757 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `role` | text | secondary |
| 758 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `n` | count | 1,092 |
| 759 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `rho` | g3 | 0.334 |
| 760 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `rho_lo` | g3 | 0.274 |
| 761 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `rho_hi` | g3 | 0.392 |
| 762 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `role` | text | secondary |
| 763 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `n` | count | 1,092 |
| 764 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `rho` | g3 | 0.232 |
| 765 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `rho_lo` | g3 | 0.17 |
| 766 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `rho_hi` | g3 | 0.291 |
| 767 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `role` | text | primary |
| 768 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `n` | count | 1,098 |
| 769 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `rho` | g3 | -0.0808 |
| 770 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `rho_lo` | g3 | -0.139 |
| 771 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `rho_hi` | g3 | -0.0256 |
| 772 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `role` | text | control |
| 773 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `n` | count | 1,099 |
| 774 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `rho` | g3 | 0.199 |
| 775 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `rho_lo` | g3 | 0.14 |
| 776 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `rho_hi` | g3 | 0.264 |
| 777 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `n` | count | 49 |
| 778 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho` | g3 | 0.632 |
| 779 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.428 |
| 780 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.785 |
| 781 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `n` | count | 49 |
| 782 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `rho` | g3 | 0.29 |
| 783 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `rho_lo` | g3 | -0.12 |
| 784 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `rho_hi` | g3 | 0.627 |
| 785 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `n` | count | 51 |
| 786 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.197 |
| 787 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | -0.0976 |
| 788 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.507 |
| 789 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `n` | count | 51 |
| 790 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `rho` | g3 | 0.238 |
| 791 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `rho_lo` | g3 | -0.0896 |
| 792 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.488 |
| 793 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `n` | count | 44 |
| 794 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.396 |
| 795 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.132 |
| 796 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.74 |
| 797 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `n` | count | 46 |
| 798 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `rho` | g3 | 0.195 |
| 799 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `rho_lo` | g3 | -0.0906 |
| 800 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.412 |
| 801 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `n` | count | 36 |
| 802 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho` | g3 | 0.153 |
| 803 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_lo` | g3 | -0.379 |
| 804 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.617 |
| 805 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `n` | count | 36 |
| 806 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `rho` | g3 | -0.323 |
| 807 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `rho_lo` | g3 | -0.621 |
| 808 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `rho_hi` | g3 | 0.00627 |
| 809 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_networks` | `value` | count | 30 |
| 810 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_called` | `value` | count | 28 |
| 811 | `numbers_aging_rule.csv` | `version= group= series= name=n_nofitness_undetermined` | `value` | count | 2 |
| 812 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 813 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=fe_beta` | `value` | g3 | 0.683 |
| 814 | `numbers_kernel_fe.csv` | `version=full group=M2 series=all name=pooled_beta_mean` | `value` | g3 | 1.37 |
| 815 | `numbers_kernel_fe.csv` | `version=full group=M2 series=all name=fe_beta_mean` | `value` | g3 | 0.894 |
| 816 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.916 |
| 817 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 818 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=fe_beta` | `value` | g3 | 0.908 |
| 819 | `numbers_kernel_fe.csv` | `version=no_swarm group=M2 series=all name=pooled_beta_mean` | `value` | g3 | 1.32 |
| 820 | `numbers_kernel_fe.csv` | `version=no_swarm group=M2 series=all name=fe_beta_mean` | `value` | g3 | 0.949 |
| 821 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.918 |
| 822 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=pooled_beta` | `value` | g3 | 1 |
| 823 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=fe_beta` | `value` | g3 | 0.652 |
| 824 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=M2 series=all name=pooled_beta_mean` | `value` | g3 | 1.34 |
| 825 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=M2 series=all name=fe_beta_mean` | `value` | g3 | 0.877 |
| 826 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.917 |
| 827 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 828 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_lo` | `value` | g3 | 0.922 |
| 829 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 830 | `quoted constant` | `alpha_full` | `text` | text | alpha 2.04 to 2.11 over all models with children, 1.60 to 1.94 over the hubs |
| 831 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 832 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_lo` | `value` | g3 | 0.919 |
| 833 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 834 | `quoted constant` | `alpha_no_swarm` | `text` | text | alpha 2.04 to 2.11 over all models with children, 1.66 to 1.94 over the hubs |
| 835 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta` | `value` | g3 | 1 |
| 836 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_lo` | `value` | g3 | 0.955 |
| 837 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_hi` | `value` | g3 | 1.06 |
| 838 | `quoted constant` | `alpha_quant_collapsed` | `text` | text | alpha 1.79 to 1.85 over all models with children, 1.55 to 2.04 over the hubs |
| 839 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta` | `value` | g3 | 0.775 |
| 840 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.7 |
| 841 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.875 |
| 842 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta` | `value` | g3 | 0.993 |
| 843 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.812 |
| 844 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.13 |
| 845 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `verdict` | text | differ |
| 846 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `p_adj` | g3 | 0.0264 |
| 847 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta` | `value` | g3 | 0.754 |
| 848 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.688 |
| 849 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.84 |
| 850 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta` | `value` | g3 | 1 |
| 851 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.84 |
| 852 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.14 |
| 853 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `verdict` | text | differ |
| 854 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `p_adj` | g3 | 0.00646 |
| 855 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta` | `value` | g3 | 0.752 |
| 856 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.671 |
| 857 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.85 |
| 858 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta` | `value` | g3 | 1.01 |
| 859 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.953 |
| 860 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.08 |
| 861 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `verdict` | text | differ |
| 862 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `p_adj` | g3 | 4.79e-06 |
| 863 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 864 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.383 |
| 865 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.38 |
| 866 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 867 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.409 |
| 868 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.4 |
| 869 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.944 |
| 870 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.664 |
| 871 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.3 |
| 872 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 873 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.693 |
| 874 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.43 |
| 875 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 876 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.708 |
| 877 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.42 |
| 878 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 1.2 |
| 879 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.979 |
| 880 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.53 |
| 881 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 882 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.191 |
| 883 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.2 |
| 884 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 885 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.197 |
| 886 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.19 |
| 887 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.702 |
| 888 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.496 |
| 889 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 0.936 |
| 890 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 891 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.194 |
| 892 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.48 |
| 893 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 894 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.196 |
| 895 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.46 |
| 896 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 2.8 |
| 897 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 1.45 |
| 898 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 4 |
| 899 | `numbers_kernel_official.csv` | `version=full group=base:Qwen2.5-7B series= name=n_official_nodes` | `value` | count | 17 |
| 900 | `numbers_kernel_official.csv` | `version=no_swarm group=base:Qwen2.5-7B series= name=n_official_nodes` | `value` | count | 17 |
| 901 | `numbers_kernel_official.csv` | `version=quant_collapsed group=base:Qwen2.5-7B series= name=n_official_nodes` | `value` | count | 9 |

## Inputs

| file | md5 |
|---|---|
| `fitness_full.csv` | 02d0cf55f6c240250b6f706130f75ceb |
| `fitness_no_swarm.csv` | e0788af056db759c131a0d5d6ece7c26 |
| `fitness_outside.csv` | 0a6e02b433003bbb2819a53c48e8a6e8 |
| `fitness_quant_collapsed.csv` | 425975e7d87618774a981e0878a057dc |
| `fitness_rule.csv` | ca7d420c2f226c3592f18f7863d37dd4 |
| `fitness_sensitivity.csv` | 805c052a3d8cfad34e521ea7b7ca4e6a |
| `fitness_sensitivity_outside.csv` | d4ada0acedfa1d2fcda226f08de2c607 |
| `kernel_families_tests.csv` | a4b024663d397bc87a9b10c8f5ff52ca |
| `kernel_official_tests.csv` | 65d1a56dbb6100c4f23711b10e78c003 |
| `numbers_aging_rule.csv` | c26183d69c5fa87e8640e0f6277a1481 |
| `numbers_fitness_null.csv` | 706f9f63afcc1f3a450c7df80cdd93fb |
| `numbers_fitness_recovery.csv` | df119432484671076ba7b4eac717c209 |
| `numbers_kernel_families.csv` | 2aa2ede3af50e5279385b034d57ca512 |
| `numbers_kernel_fe.csv` | 144dd5f9c01757bf9ff8a66f8a2e4694 |
| `numbers_kernel_official.csv` | 31e5fec2d9b33ad5a45d255d917bb927 |
| `params_full.csv` | 2be8331f4e5734ef634d98562cc417b1 |
| `params_no_swarm.csv` | 40fbf0421f2b28f7025333a4c708bdbf |
| `params_quant_collapsed.csv` | 01799974442c47d3ef623ed04f39da28 |
