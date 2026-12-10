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
| 25 | `fitness_rule.csv` | `version=full threshold=phi` | `value` | g3 | 0.0253 |
| 26 | `fitness_rule.csv` | `version=full threshold=phi` | `lower_edge` | g3 | 0.000765 |
| 27 | `fitness_rule.csv` | `version=full threshold=phi` | `upper_edge` | g3 | 0.179 |
| 28 | `fitness_rule.csv` | `version=full threshold=phi` | `set_by` | text | phi_floor:M2_s0.25 |
| 29 | `fitness_rule.csv` | `version=full threshold=phi` | `separated` | yesno | yes |
| 30 | `fitness_rule.csv` | `version=full threshold=gain` | `value` | g3 | 0.000154 |
| 31 | `fitness_rule.csv` | `version=full threshold=gain` | `lower_edge` | g3 | 6.37e-05 |
| 32 | `fitness_rule.csv` | `version=full threshold=gain` | `upper_edge` | g3 | 0.00486 |
| 33 | `fitness_rule.csv` | `version=full threshold=gain` | `set_by` | text | null_edge |
| 34 | `fitness_rule.csv` | `version=full threshold=gain` | `separated` | yesno | yes |
| 35 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `value` | g3 | 0.493 |
| 36 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `lower_edge` | g3 | -0.00474 |
| 37 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `upper_edge` | g3 | 0.991 |
| 38 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `set_by` | text | midpoint |
| 39 | `fitness_rule.csv` | `version=full threshold=kernel_beta` | `separated` | yesno | yes |
| 40 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `value` | g3 | -0.0484 |
| 41 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `lower_edge` | g3 | -0.782 |
| 42 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `upper_edge` | g3 | 0.685 |
| 43 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `set_by` | text | midpoint |
| 44 | `fitness_rule.csv` | `version=full threshold=fe_beta` | `separated` | yesno | yes |
| 45 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `value` | g3 | 0.0218 |
| 46 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `lower_edge` | g3 | 0.00205 |
| 47 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `upper_edge` | g3 | 0.179 |
| 48 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `set_by` | text | phi_floor:M2_s0.25 |
| 49 | `fitness_rule.csv` | `version=no_swarm threshold=phi` | `separated` | yesno | yes |
| 50 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `value` | g3 | 7.78e-05 |
| 51 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `lower_edge` | g3 | 3.35e-05 |
| 52 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `upper_edge` | g3 | 0.00246 |
| 53 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `set_by` | text | null_edge |
| 54 | `fitness_rule.csv` | `version=no_swarm threshold=gain` | `separated` | yesno | yes |
| 55 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `value` | g3 | -0.0031 |
| 56 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `lower_edge` | g3 | -1 |
| 57 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `upper_edge` | g3 | 0.994 |
| 58 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `set_by` | text | midpoint |
| 59 | `fitness_rule.csv` | `version=no_swarm threshold=kernel_beta` | `separated` | yesno | yes |
| 60 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `value` | g3 | 0.0571 |
| 61 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `lower_edge` | g3 | -0.767 |
| 62 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `upper_edge` | g3 | 0.881 |
| 63 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `set_by` | text | midpoint |
| 64 | `fitness_rule.csv` | `version=no_swarm threshold=fe_beta` | `separated` | yesno | yes |
| 65 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `value` | g3 | 0.0269 |
| 66 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `lower_edge` | g3 | 0.00331 |
| 67 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `upper_edge` | g3 | 0.179 |
| 68 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `set_by` | text | phi_floor:fitness_only_lognormal_s0.25 |
| 69 | `fitness_rule.csv` | `version=quant_collapsed threshold=phi` | `separated` | yesno | yes |
| 70 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `value` | g3 | 0.000472 |
| 71 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `lower_edge` | g3 | 0.0002 |
| 72 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `upper_edge` | g3 | -0.00277 |
| 73 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `set_by` | text | null_edge |
| 74 | `fitness_rule.csv` | `version=quant_collapsed threshold=gain` | `separated` | yesno | yes |
| 75 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `value` | g3 | 0.492 |
| 76 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `lower_edge` | g3 | -0.00667 |
| 77 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `upper_edge` | g3 | 0.991 |
| 78 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `set_by` | text | midpoint |
| 79 | `fitness_rule.csv` | `version=quant_collapsed threshold=kernel_beta` | `separated` | yesno | yes |
| 80 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `value` | g3 | -0.0708 |
| 81 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `lower_edge` | g3 | -0.745 |
| 82 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `upper_edge` | g3 | 0.603 |
| 83 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `set_by` | text | midpoint |
| 84 | `fitness_rule.csv` | `version=quant_collapsed threshold=fe_beta` | `separated` | yesno | yes |
| 85 | `numbers_fitness_recovery.csv` | `version= group= series= name=n_calib` | `value` | calib_range | 1 to 10 |
| 86 | `numbers_fitness_recovery.csv` | `version= group= series= name=test_seeds` | `value` | seed_list | 301 to 310 |
| 87 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=a` | `value` | g3 | 0.0536 |
| 88 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 89 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_lo` | `value` | g3 | 0.922 |
| 90 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 91 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `a` | g3 | 0.119 |
| 92 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `beta` | g3 | 1.06 |
| 93 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `beta_lo` | g3 | 0.899 |
| 94 | `params_full.csv` | `group=Llama series=all fit=headline window=family` | `beta_hi` | g3 | 1.21 |
| 95 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `a` | g3 | 0.125 |
| 96 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `beta` | g3 | 1.03 |
| 97 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `beta_lo` | g3 | 0.758 |
| 98 | `params_full.csv` | `group=Mistral series=all fit=headline window=family` | `beta_hi` | g3 | 1.27 |
| 99 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `a` | g3 | 0.0365 |
| 100 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `beta` | g3 | 1.02 |
| 101 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `beta_lo` | g3 | 0.921 |
| 102 | `params_full.csv` | `group=Qwen series=all fit=headline window=family` | `beta_hi` | g3 | 1.11 |
| 103 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `a` | g3 | 0.0442 |
| 104 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `beta` | g3 | 1.09 |
| 105 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `beta_lo` | g3 | 0.916 |
| 106 | `params_full.csv` | `group=Gemma series=all fit=headline window=family` | `beta_hi` | g3 | 1.26 |
| 107 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `a` | g3 | 0.0611 |
| 108 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 109 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.383 |
| 110 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.38 |
| 111 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.151 |
| 112 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 113 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.693 |
| 114 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.43 |
| 115 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.0332 |
| 116 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 117 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.191 |
| 118 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.2 |
| 119 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `a` | g3 | 0.556 |
| 120 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 121 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.194 |
| 122 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.48 |
| 123 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=fe_beta` | `value` | g3 | 0.683 |
| 124 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 125 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta` | `value` | g3 | 0.775 |
| 126 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.7 |
| 127 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.875 |
| 128 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta` | `value` | g3 | 0.993 |
| 129 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.812 |
| 130 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.13 |
| 131 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `verdict` | text | differ |
| 132 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `p_adj` | g3 | 0.0264 |
| 133 | `kernel_families_tests.csv` | `version=full test=bases_beta_equal series=all window=base_25m` | `verdict` | text | no detected difference |
| 134 | `kernel_families_tests.csv` | `version=full test=bases_beta_equal series=all window=base_25m` | `p_adj` | g3 | 0.44 |
| 135 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=a` | `value` | g3 | 0.101 |
| 136 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 137 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_lo` | `value` | g3 | 0.919 |
| 138 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 139 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `a` | g3 | 0.119 |
| 140 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `beta` | g3 | 1.06 |
| 141 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `beta_lo` | g3 | 0.915 |
| 142 | `params_no_swarm.csv` | `group=Llama series=all fit=headline window=family` | `beta_hi` | g3 | 1.22 |
| 143 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `a` | g3 | 0.125 |
| 144 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `beta` | g3 | 1.03 |
| 145 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `beta_lo` | g3 | 0.775 |
| 146 | `params_no_swarm.csv` | `group=Mistral series=all fit=headline window=family` | `beta_hi` | g3 | 1.27 |
| 147 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `a` | g3 | 0.105 |
| 148 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `beta` | g3 | 1.02 |
| 149 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `beta_lo` | g3 | 0.921 |
| 150 | `params_no_swarm.csv` | `group=Qwen series=all fit=headline window=family` | `beta_hi` | g3 | 1.12 |
| 151 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `a` | g3 | 0.159 |
| 152 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `beta` | g3 | 1.09 |
| 153 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `beta_lo` | g3 | 0.917 |
| 154 | `params_no_swarm.csv` | `group=Gemma series=all fit=headline window=family` | `beta_hi` | g3 | 1.28 |
| 155 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `a` | g3 | 0.0611 |
| 156 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 157 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.409 |
| 158 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.4 |
| 159 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.151 |
| 160 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 161 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.708 |
| 162 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.42 |
| 163 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.0332 |
| 164 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 165 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.197 |
| 166 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.19 |
| 167 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `a` | g3 | 0.556 |
| 168 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 169 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.196 |
| 170 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.46 |
| 171 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=fe_beta` | `value` | g3 | 0.908 |
| 172 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 173 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta` | `value` | g3 | 0.754 |
| 174 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.688 |
| 175 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.84 |
| 176 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta` | `value` | g3 | 1 |
| 177 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.84 |
| 178 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.14 |
| 179 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `verdict` | text | differ |
| 180 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `p_adj` | g3 | 0.00646 |
| 181 | `kernel_families_tests.csv` | `version=no_swarm test=bases_beta_equal series=all window=base_25m` | `verdict` | text | no detected difference |
| 182 | `kernel_families_tests.csv` | `version=no_swarm test=bases_beta_equal series=all window=base_25m` | `p_adj` | g3 | 0.441 |
| 183 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=a` | `value` | g3 | 0.0229 |
| 184 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta` | `value` | g3 | 1 |
| 185 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_lo` | `value` | g3 | 0.955 |
| 186 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_hi` | `value` | g3 | 1.06 |
| 187 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `a` | g3 | 0.0642 |
| 188 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `beta` | g3 | 1.05 |
| 189 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `beta_lo` | g3 | 0.95 |
| 190 | `params_quant_collapsed.csv` | `group=Llama series=all fit=headline window=family` | `beta_hi` | g3 | 1.18 |
| 191 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `a` | g3 | 0.117 |
| 192 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `beta` | g3 | 1.11 |
| 193 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `beta_lo` | g3 | 0.998 |
| 194 | `params_quant_collapsed.csv` | `group=Mistral series=all fit=headline window=family` | `beta_hi` | g3 | 1.25 |
| 195 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `a` | g3 | 0.01 |
| 196 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `beta` | g3 | 0.994 |
| 197 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `beta_lo` | g3 | 0.937 |
| 198 | `params_quant_collapsed.csv` | `group=Qwen series=all fit=headline window=family` | `beta_hi` | g3 | 1.05 |
| 199 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `a` | g3 | 0.049 |
| 200 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `beta` | g3 | 1.21 |
| 201 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `beta_lo` | g3 | 1.11 |
| 202 | `params_quant_collapsed.csv` | `group=Gemma series=all fit=headline window=family` | `beta_hi` | g3 | 1.37 |
| 203 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `a` | g3 | 0.0737 |
| 204 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.944 |
| 205 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.664 |
| 206 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.3 |
| 207 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.214 |
| 208 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 1.2 |
| 209 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.979 |
| 210 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.53 |
| 211 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `a` | g3 | 0.0169 |
| 212 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.702 |
| 213 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.496 |
| 214 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 0.936 |
| 215 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `a` | g3 | 3.71 |
| 216 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 2.8 |
| 217 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 1.45 |
| 218 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 4 |
| 219 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=fe_beta` | `value` | g3 | 0.652 |
| 220 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=pooled_beta` | `value` | g3 | 1 |
| 221 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta` | `value` | g3 | 0.752 |
| 222 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.671 |
| 223 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.85 |
| 224 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta` | `value` | g3 | 1.01 |
| 225 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.953 |
| 226 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.08 |
| 227 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `verdict` | text | differ |
| 228 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `p_adj` | g3 | 4.79e-06 |
| 229 | `kernel_families_tests.csv` | `version=quant_collapsed test=bases_beta_equal series=all window=base_25m` | `verdict` | text | differ |
| 230 | `kernel_families_tests.csv` | `version=quant_collapsed test=bases_beta_equal series=all window=base_25m` | `p_adj` | g3 | 6.85e-06 |
| 231 | `fitness_full.csv` | `reading=pooled` | `n_selected` | count | 2,081 |
| 232 | `fitness_full.csv` | `reading=pooled` | `hit_share` | percent | 87.7% |
| 233 | `fitness_full.csv` | `reading=pooled` | `sd_log_eta` | g3 | 0.382 |
| 234 | `fitness_full.csv` | `reading=pooled` | `phi` | g3 | 0.0416 |
| 235 | `fitness_full.csv` | `reading=pooled` | `phi_null_p97_5` | g3 | 0.000665 |
| 236 | `fitness_full.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000689 |
| 237 | `fitness_full.csv` | `reading=pooled` | `phi_rank_p` | g3 | 0.0476 |
| 238 | `fitness_full.csv` | `reading=pooled` | `gain` | g3 | 0.0777 |
| 239 | `fitness_full.csv` | `reading=pooled` | `gain_lo` | g3 | 0.0343 |
| 240 | `fitness_full.csv` | `reading=pooled` | `gain_hi` | g3 | 0.121 |
| 241 | `fitness_full.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.0416 |
| 242 | `fitness_full.csv` | `reading=pooled` | `n_shuffles` | count | 200 |
| 243 | `fitness_full.csv` | `reading=Llama` | `n_selected` | count | 439 |
| 244 | `fitness_full.csv` | `reading=Llama` | `hit_share` | percent | 84.2% |
| 245 | `fitness_full.csv` | `reading=Llama` | `sd_log_eta` | g3 | 0.414 |
| 246 | `fitness_full.csv` | `reading=Llama` | `phi` | g3 | 0.0542 |
| 247 | `fitness_full.csv` | `reading=Llama` | `phi_null_p97_5` | g3 | 0.000687 |
| 248 | `fitness_full.csv` | `reading=Llama` | `phi_null_max` | g3 | 0.000688 |
| 249 | `fitness_full.csv` | `reading=Llama` | `phi_rank_p` | g3 | 0.0476 |
| 250 | `fitness_full.csv` | `reading=Llama` | `gain` | g3 | 0.0772 |
| 251 | `fitness_full.csv` | `reading=Llama` | `gain_lo` | g3 | 0.0242 |
| 252 | `fitness_full.csv` | `reading=Llama` | `gain_hi` | g3 | 0.124 |
| 253 | `fitness_full.csv` | `reading=Llama` | `gain_shuffle_p95` | g3 | 0.0018 |
| 254 | `fitness_full.csv` | `reading=Llama` | `n_shuffles` | count | 200 |
| 255 | `fitness_full.csv` | `reading=Mistral` | `n_selected` | count | 381 |
| 256 | `fitness_full.csv` | `reading=Mistral` | `hit_share` | percent | 77.2% |
| 257 | `fitness_full.csv` | `reading=Mistral` | `sd_log_eta` | g3 | 0.369 |
| 258 | `fitness_full.csv` | `reading=Mistral` | `phi` | g3 | 0.0372 |
| 259 | `fitness_full.csv` | `reading=Mistral` | `phi_null_p97_5` | g3 | n/a |
| 260 | `fitness_full.csv` | `reading=Mistral` | `phi_null_max` | g3 | n/a |
| 261 | `fitness_full.csv` | `reading=Mistral` | `phi_rank_p` | g3 | n/a |
| 262 | `fitness_full.csv` | `reading=Mistral` | `gain` | g3 | 0.0506 |
| 263 | `fitness_full.csv` | `reading=Mistral` | `gain_lo` | g3 | -0.0085 |
| 264 | `fitness_full.csv` | `reading=Mistral` | `gain_hi` | g3 | 0.108 |
| 265 | `fitness_full.csv` | `reading=Mistral` | `gain_shuffle_p95` | g3 | 0.0162 |
| 266 | `fitness_full.csv` | `reading=Mistral` | `n_shuffles` | count | 200 |
| 267 | `fitness_full.csv` | `reading=Qwen` | `n_selected` | count | 973 |
| 268 | `fitness_full.csv` | `reading=Qwen` | `hit_share` | percent | 89.7% |
| 269 | `fitness_full.csv` | `reading=Qwen` | `sd_log_eta` | g3 | 0.366 |
| 270 | `fitness_full.csv` | `reading=Qwen` | `phi` | g3 | 0.0358 |
| 271 | `fitness_full.csv` | `reading=Qwen` | `phi_null_p97_5` | g3 | 0.106 |
| 272 | `fitness_full.csv` | `reading=Qwen` | `phi_null_max` | g3 | 0.123 |
| 273 | `fitness_full.csv` | `reading=Qwen` | `phi_rank_p` | g3 | 0.3 |
| 274 | `fitness_full.csv` | `reading=Qwen` | `gain` | g3 | 0.0571 |
| 275 | `fitness_full.csv` | `reading=Qwen` | `gain_lo` | g3 | 0.00756 |
| 276 | `fitness_full.csv` | `reading=Qwen` | `gain_hi` | g3 | 0.102 |
| 277 | `fitness_full.csv` | `reading=Qwen` | `gain_shuffle_p95` | g3 | 0.105 |
| 278 | `fitness_full.csv` | `reading=Qwen` | `n_shuffles` | count | 200 |
| 279 | `fitness_full.csv` | `reading=Gemma` | `n_selected` | count | 288 |
| 280 | `fitness_full.csv` | `reading=Gemma` | `hit_share` | percent | 90.0% |
| 281 | `fitness_full.csv` | `reading=Gemma` | `sd_log_eta` | g3 | 0.33 |
| 282 | `fitness_full.csv` | `reading=Gemma` | `phi` | g3 | 0.0189 |
| 283 | `fitness_full.csv` | `reading=Gemma` | `phi_null_p97_5` | g3 | n/a |
| 284 | `fitness_full.csv` | `reading=Gemma` | `phi_null_max` | g3 | n/a |
| 285 | `fitness_full.csv` | `reading=Gemma` | `phi_rank_p` | g3 | n/a |
| 286 | `fitness_full.csv` | `reading=Gemma` | `gain` | g3 | 0.0213 |
| 287 | `fitness_full.csv` | `reading=Gemma` | `gain_lo` | g3 | -0.0316 |
| 288 | `fitness_full.csv` | `reading=Gemma` | `gain_hi` | g3 | 0.0535 |
| 289 | `fitness_full.csv` | `reading=Gemma` | `gain_shuffle_p95` | g3 | 0.0187 |
| 290 | `fitness_full.csv` | `reading=Gemma` | `n_shuffles` | count | 200 |
| 291 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `n_selected` | count | 105 |
| 292 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `hit_share` | percent | 83.6% |
| 293 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `sd_log_eta` | g3 | 0.472 |
| 294 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `phi` | g3 | 0.0596 |
| 295 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain` | g3 | 0.0932 |
| 296 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain_lo` | g3 | 0.0329 |
| 297 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain_hi` | g3 | 0.207 |
| 298 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `gain_shuffle_p95` | g3 | 0.00199 |
| 299 | `fitness_sensitivity.csv` | `version=full reading=base:Llama-3.1-8B run=primary` | `n_shuffles` | count | 200 |
| 300 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `n_selected` | count | 77 |
| 301 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `hit_share` | percent | 83.1% |
| 302 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `sd_log_eta` | g3 | 0.393 |
| 303 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `phi` | g3 | 0.0445 |
| 304 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain` | g3 | 0.0231 |
| 305 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain_lo` | g3 | -0.0478 |
| 306 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain_hi` | g3 | 0.0627 |
| 307 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00408 |
| 308 | `fitness_sensitivity.csv` | `version=full reading=base:Mistral-7B run=primary` | `n_shuffles` | count | 200 |
| 309 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `n_selected` | count | 88 |
| 310 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `hit_share` | percent | 88.5% |
| 311 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `sd_log_eta` | g3 | 0.348 |
| 312 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `phi` | g3 | 0.0348 |
| 313 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain` | g3 | 0.0956 |
| 314 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain_lo` | g3 | 0.0347 |
| 315 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain_hi` | g3 | 0.177 |
| 316 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `gain_shuffle_p95` | g3 | 0.000291 |
| 317 | `fitness_sensitivity.csv` | `version=full reading=base:Qwen2.5-7B run=primary` | `n_shuffles` | count | 200 |
| 318 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `n_selected` | count | 55 |
| 319 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `hit_share` | percent | 67.4% |
| 320 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `sd_log_eta` | g3 | 0.454 |
| 321 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `phi` | g3 | 0.0126 |
| 322 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain` | g3 | 0.0937 |
| 323 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain_lo` | g3 | -0.153 |
| 324 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain_hi` | g3 | 0.144 |
| 325 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `gain_shuffle_p95` | g3 | 0.00123 |
| 326 | `fitness_sensitivity.csv` | `version=full reading=base:Gemma-2-9B run=primary` | `n_shuffles` | count | 200 |
| 327 | `fitness_full.csv` | `reading=pooled` | `label` | text | M2 |
| 328 | `fitness_full.csv` | `reading=pooled` | `rule_reason` | text | fitness yes: phi test yes: phi 0.04163 vs T_phi 0.02535; hold-out test yes: gain 0.07772 vs T_gain 0.0001544 and shuffle p95 0.04164; PA yes: fe_beta 0.683 vs T_fe_beta -0.04835 |
| 329 | `fitness_no_swarm.csv` | `reading=pooled` | `n_selected` | count | 2,081 |
| 330 | `fitness_no_swarm.csv` | `reading=pooled` | `hit_share` | percent | 83.9% |
| 331 | `fitness_no_swarm.csv` | `reading=pooled` | `sd_log_eta` | g3 | 0.398 |
| 332 | `fitness_no_swarm.csv` | `reading=pooled` | `phi` | g3 | 0.0503 |
| 333 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_null_p97_5` | g3 | 0.000351 |
| 334 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000379 |
| 335 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_rank_p` | g3 | 0.0476 |
| 336 | `fitness_no_swarm.csv` | `reading=pooled` | `gain` | g3 | 0.0738 |
| 337 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_lo` | g3 | 0.038 |
| 338 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_hi` | g3 | 0.109 |
| 339 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.00481 |
| 340 | `fitness_no_swarm.csv` | `reading=pooled` | `n_shuffles` | count | 200 |
| 341 | `fitness_no_swarm.csv` | `reading=Llama` | `n_selected` | count | 439 |
| 342 | `fitness_no_swarm.csv` | `reading=Llama` | `hit_share` | percent | 84.2% |
| 343 | `fitness_no_swarm.csv` | `reading=Llama` | `sd_log_eta` | g3 | 0.414 |
| 344 | `fitness_no_swarm.csv` | `reading=Llama` | `phi` | g3 | 0.0542 |
| 345 | `fitness_no_swarm.csv` | `reading=Llama` | `phi_null_p97_5` | g3 | 0.000365 |
| 346 | `fitness_no_swarm.csv` | `reading=Llama` | `phi_null_max` | g3 | 0.000403 |
| 347 | `fitness_no_swarm.csv` | `reading=Llama` | `phi_rank_p` | g3 | 0.0476 |
| 348 | `fitness_no_swarm.csv` | `reading=Llama` | `gain` | g3 | 0.0772 |
| 349 | `fitness_no_swarm.csv` | `reading=Llama` | `gain_lo` | g3 | 0.026 |
| 350 | `fitness_no_swarm.csv` | `reading=Llama` | `gain_hi` | g3 | 0.122 |
| 351 | `fitness_no_swarm.csv` | `reading=Llama` | `gain_shuffle_p95` | g3 | 0.00165 |
| 352 | `fitness_no_swarm.csv` | `reading=Llama` | `n_shuffles` | count | 200 |
| 353 | `fitness_no_swarm.csv` | `reading=Mistral` | `n_selected` | count | 381 |
| 354 | `fitness_no_swarm.csv` | `reading=Mistral` | `hit_share` | percent | 77.2% |
| 355 | `fitness_no_swarm.csv` | `reading=Mistral` | `sd_log_eta` | g3 | 0.369 |
| 356 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi` | g3 | 0.0372 |
| 357 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi_null_p97_5` | g3 | 0.00903 |
| 358 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi_null_max` | g3 | 0.00903 |
| 359 | `fitness_no_swarm.csv` | `reading=Mistral` | `phi_rank_p` | g3 | 0.5 |
| 360 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain` | g3 | 0.0506 |
| 361 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain_lo` | g3 | -0.00553 |
| 362 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain_hi` | g3 | 0.101 |
| 363 | `fitness_no_swarm.csv` | `reading=Mistral` | `gain_shuffle_p95` | g3 | 0.00806 |
| 364 | `fitness_no_swarm.csv` | `reading=Mistral` | `n_shuffles` | count | 200 |
| 365 | `fitness_no_swarm.csv` | `reading=Qwen` | `n_selected` | count | 973 |
| 366 | `fitness_no_swarm.csv` | `reading=Qwen` | `hit_share` | percent | 85.6% |
| 367 | `fitness_no_swarm.csv` | `reading=Qwen` | `sd_log_eta` | g3 | 0.439 |
| 368 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi` | g3 | 0.0629 |
| 369 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi_null_p97_5` | g3 | 0.00193 |
| 370 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi_null_max` | g3 | 0.00207 |
| 371 | `fitness_no_swarm.csv` | `reading=Qwen` | `phi_rank_p` | g3 | 0.0769 |
| 372 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain` | g3 | 0.0523 |
| 373 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain_lo` | g3 | 0.00917 |
| 374 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain_hi` | g3 | 0.0902 |
| 375 | `fitness_no_swarm.csv` | `reading=Qwen` | `gain_shuffle_p95` | g3 | 0.00592 |
| 376 | `fitness_no_swarm.csv` | `reading=Qwen` | `n_shuffles` | count | 200 |
| 377 | `fitness_no_swarm.csv` | `reading=Gemma` | `n_selected` | count | 288 |
| 378 | `fitness_no_swarm.csv` | `reading=Gemma` | `hit_share` | percent | 82.2% |
| 379 | `fitness_no_swarm.csv` | `reading=Gemma` | `sd_log_eta` | g3 | 0.301 |
| 380 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi` | g3 | 0.0243 |
| 381 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi_null_p97_5` | g3 | n/a |
| 382 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi_null_max` | g3 | n/a |
| 383 | `fitness_no_swarm.csv` | `reading=Gemma` | `phi_rank_p` | g3 | n/a |
| 384 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain` | g3 | 0.00894 |
| 385 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain_lo` | g3 | -0.0177 |
| 386 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain_hi` | g3 | 0.0373 |
| 387 | `fitness_no_swarm.csv` | `reading=Gemma` | `gain_shuffle_p95` | g3 | 0.00252 |
| 388 | `fitness_no_swarm.csv` | `reading=Gemma` | `n_shuffles` | count | 200 |
| 389 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `n_selected` | count | 105 |
| 390 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `hit_share` | percent | 83.6% |
| 391 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `sd_log_eta` | g3 | 0.472 |
| 392 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `phi` | g3 | 0.0596 |
| 393 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain` | g3 | 0.0932 |
| 394 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain_lo` | g3 | 0.035 |
| 395 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain_hi` | g3 | 0.214 |
| 396 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `gain_shuffle_p95` | g3 | 0.00338 |
| 397 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Llama-3.1-8B run=primary` | `n_shuffles` | count | 200 |
| 398 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `n_selected` | count | 77 |
| 399 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `hit_share` | percent | 83.1% |
| 400 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `sd_log_eta` | g3 | 0.393 |
| 401 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `phi` | g3 | 0.0445 |
| 402 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain` | g3 | 0.0231 |
| 403 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain_lo` | g3 | -0.0535 |
| 404 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain_hi` | g3 | 0.0657 |
| 405 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00407 |
| 406 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Mistral-7B run=primary` | `n_shuffles` | count | 200 |
| 407 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `n_selected` | count | 88 |
| 408 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `hit_share` | percent | 88.5% |
| 409 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `sd_log_eta` | g3 | 0.463 |
| 410 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `phi` | g3 | 0.068 |
| 411 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain` | g3 | 0.121 |
| 412 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain_lo` | g3 | 0.0153 |
| 413 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain_hi` | g3 | 0.212 |
| 414 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00291 |
| 415 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Qwen2.5-7B run=primary` | `n_shuffles` | count | 200 |
| 416 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `n_selected` | count | 55 |
| 417 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `hit_share` | percent | 67.4% |
| 418 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `sd_log_eta` | g3 | 0.302 |
| 419 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `phi` | g3 | 0.00942 |
| 420 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain` | g3 | 0.114 |
| 421 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain_lo` | g3 | -0.0487 |
| 422 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain_hi` | g3 | 0.157 |
| 423 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `gain_shuffle_p95` | g3 | 0.00275 |
| 424 | `fitness_sensitivity.csv` | `version=no_swarm reading=base:Gemma-2-9B run=primary` | `n_shuffles` | count | 200 |
| 425 | `fitness_no_swarm.csv` | `reading=pooled` | `label` | text | M2 |
| 426 | `fitness_no_swarm.csv` | `reading=pooled` | `rule_reason` | text | fitness yes: phi test yes: phi 0.05031 vs T_phi 0.02176; hold-out test yes: gain 0.07385 vs T_gain 7.784e-05 and shuffle p95 0.004807; PA yes: fe_beta 0.9082 vs T_fe_beta 0.05714 |
| 427 | `fitness_quant_collapsed.csv` | `reading=pooled` | `n_selected` | count | 1,099 |
| 428 | `fitness_quant_collapsed.csv` | `reading=pooled` | `hit_share` | percent | 94.3% |
| 429 | `fitness_quant_collapsed.csv` | `reading=pooled` | `sd_log_eta` | g3 | 0.421 |
| 430 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi` | g3 | 0.0667 |
| 431 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_null_p97_5` | g3 | 0.00324 |
| 432 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.00331 |
| 433 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_rank_p` | g3 | 0.0476 |
| 434 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain` | g3 | 0.0888 |
| 435 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_lo` | g3 | 0.044 |
| 436 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_hi` | g3 | 0.13 |
| 437 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_shuffle_p95` | g3 | 0.0393 |
| 438 | `fitness_quant_collapsed.csv` | `reading=pooled` | `n_shuffles` | count | 200 |
| 439 | `fitness_quant_collapsed.csv` | `reading=Llama` | `n_selected` | count | 265 |
| 440 | `fitness_quant_collapsed.csv` | `reading=Llama` | `hit_share` | percent | 91.3% |
| 441 | `fitness_quant_collapsed.csv` | `reading=Llama` | `sd_log_eta` | g3 | 0.456 |
| 442 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi` | g3 | 0.0688 |
| 443 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi_null_p97_5` | g3 | 0.00326 |
| 444 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi_null_max` | g3 | 0.00334 |
| 445 | `fitness_quant_collapsed.csv` | `reading=Llama` | `phi_rank_p` | g3 | 0.0476 |
| 446 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain` | g3 | 0.0282 |
| 447 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain_lo` | g3 | -0.0234 |
| 448 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain_hi` | g3 | 0.0843 |
| 449 | `fitness_quant_collapsed.csv` | `reading=Llama` | `gain_shuffle_p95` | g3 | 0.00225 |
| 450 | `fitness_quant_collapsed.csv` | `reading=Llama` | `n_shuffles` | count | 200 |
| 451 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `n_selected` | count | 219 |
| 452 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `hit_share` | percent | 86.5% |
| 453 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `sd_log_eta` | g3 | 0.383 |
| 454 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi` | g3 | 0.0447 |
| 455 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi_null_p97_5` | g3 | n/a |
| 456 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi_null_max` | g3 | n/a |
| 457 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `phi_rank_p` | g3 | n/a |
| 458 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain` | g3 | 0.0438 |
| 459 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain_lo` | g3 | -0.0365 |
| 460 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain_hi` | g3 | 0.114 |
| 461 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `gain_shuffle_p95` | g3 | 0.00425 |
| 462 | `fitness_quant_collapsed.csv` | `reading=Mistral` | `n_shuffles` | count | 200 |
| 463 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `n_selected` | count | 472 |
| 464 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `hit_share` | percent | 95.8% |
| 465 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `sd_log_eta` | g3 | 0.41 |
| 466 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi` | g3 | 0.0759 |
| 467 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi_null_p97_5` | g3 | 0.0179 |
| 468 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi_null_max` | g3 | 0.0179 |
| 469 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `phi_rank_p` | g3 | 0.5 |
| 470 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain` | g3 | 0.0836 |
| 471 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain_lo` | g3 | 0.0356 |
| 472 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain_hi` | g3 | 0.13 |
| 473 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `gain_shuffle_p95` | g3 | 0.174 |
| 474 | `fitness_quant_collapsed.csv` | `reading=Qwen` | `n_shuffles` | count | 200 |
| 475 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `n_selected` | count | 143 |
| 476 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `hit_share` | percent | 95.5% |
| 477 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `sd_log_eta` | g3 | 0.398 |
| 478 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi` | g3 | 0.0403 |
| 479 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi_null_p97_5` | g3 | n/a |
| 480 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi_null_max` | g3 | n/a |
| 481 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `phi_rank_p` | g3 | n/a |
| 482 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain` | g3 | 0.0378 |
| 483 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain_lo` | g3 | -0.124 |
| 484 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain_hi` | g3 | 0.137 |
| 485 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `gain_shuffle_p95` | g3 | 0.0188 |
| 486 | `fitness_quant_collapsed.csv` | `reading=Gemma` | `n_shuffles` | count | 200 |
| 487 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `n_selected` | count | 49 |
| 488 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `hit_share` | percent | 90.7% |
| 489 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `sd_log_eta` | g3 | 0.485 |
| 490 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `phi` | g3 | 0.0664 |
| 491 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain` | g3 | 0.0413 |
| 492 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain_lo` | g3 | -0.0134 |
| 493 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain_hi` | g3 | 0.225 |
| 494 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `gain_shuffle_p95` | g3 | 0.00159 |
| 495 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Llama-3.1-8B run=primary` | `n_shuffles` | count | 200 |
| 496 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `n_selected` | count | 51 |
| 497 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `hit_share` | percent | 90.7% |
| 498 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `sd_log_eta` | g3 | 0.325 |
| 499 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `phi` | g3 | 0.0396 |
| 500 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain` | g3 | 0.00924 |
| 501 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain_lo` | g3 | -0.112 |
| 502 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain_hi` | g3 | 0.0572 |
| 503 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00171 |
| 504 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Mistral-7B run=primary` | `n_shuffles` | count | 200 |
| 505 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `n_selected` | count | 46 |
| 506 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `hit_share` | percent | 95.2% |
| 507 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `sd_log_eta` | g3 | 0.412 |
| 508 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `phi` | g3 | 0.0768 |
| 509 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain` | g3 | 0.085 |
| 510 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain_lo` | g3 | 0.0211 |
| 511 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain_hi` | g3 | 0.179 |
| 512 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `gain_shuffle_p95` | g3 | 0.00049 |
| 513 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Qwen2.5-7B run=primary` | `n_shuffles` | count | 200 |
| 514 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `n_selected` | count | 36 |
| 515 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `hit_share` | percent | 75.6% |
| 516 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `sd_log_eta` | g3 | 0.474 |
| 517 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `phi` | g3 | 0.0176 |
| 518 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain` | g3 | 0.0098 |
| 519 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain_lo` | g3 | -0.141 |
| 520 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain_hi` | g3 | 0.205 |
| 521 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `gain_shuffle_p95` | g3 | 0.000673 |
| 522 | `fitness_sensitivity.csv` | `version=quant_collapsed reading=base:Gemma-2-9B run=primary` | `n_shuffles` | count | 200 |
| 523 | `fitness_quant_collapsed.csv` | `reading=pooled` | `label` | text | M2 |
| 524 | `fitness_quant_collapsed.csv` | `reading=pooled` | `rule_reason` | text | fitness yes: phi test yes: phi 0.06669 vs T_phi 0.02693; hold-out test yes: gain 0.08882 vs T_gain 0.0004715 and shuffle p95 0.03927; PA yes: fe_beta 0.6518 vs T_fe_beta -0.07078 |
| 525 | `fitness_full.csv` | `reading=pooled` | `phi` | g3 | 0.0416 |
| 526 | `fitness_full.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000689 |
| 527 | `fitness_full.csv` | `reading=pooled` | `phi_dedupe` | g3 | 0.0719 |
| 528 | `numbers_fitness_null.csv` | `version=full group=pooled series= name=phi_dedupe_max` | `value` | g3 | 0.0194 |
| 529 | `fitness_full.csv` | `reading=pooled` | `gain` | g3 | 0.0777 |
| 530 | `fitness_full.csv` | `reading=pooled` | `gain_null_max` | g3 | 6.37e-05 |
| 531 | `fitness_full.csv` | `reading=pooled` | `gain_dedupe` | g3 | 0.104 |
| 532 | `numbers_fitness_null.csv` | `version=full group=pooled series= name=gain_dedupe_max` | `value` | g3 | 0.00822 |
| 533 | `fitness_no_swarm.csv` | `reading=pooled` | `phi` | g3 | 0.0503 |
| 534 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.000379 |
| 535 | `fitness_no_swarm.csv` | `reading=pooled` | `phi_dedupe` | g3 | 0.0813 |
| 536 | `numbers_fitness_null.csv` | `version=no_swarm group=pooled series= name=phi_dedupe_max` | `value` | g3 | 0.00813 |
| 537 | `fitness_no_swarm.csv` | `reading=pooled` | `gain` | g3 | 0.0738 |
| 538 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_null_max` | g3 | 3.35e-05 |
| 539 | `fitness_no_swarm.csv` | `reading=pooled` | `gain_dedupe` | g3 | 0.092 |
| 540 | `numbers_fitness_null.csv` | `version=no_swarm group=pooled series= name=gain_dedupe_max` | `value` | g3 | 0.00659 |
| 541 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi` | g3 | 0.0667 |
| 542 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_null_max` | g3 | 0.00331 |
| 543 | `fitness_quant_collapsed.csv` | `reading=pooled` | `phi_dedupe` | g3 | 0.11 |
| 544 | `numbers_fitness_null.csv` | `version=quant_collapsed group=pooled series= name=phi_dedupe_max` | `value` | g3 | 0.0314 |
| 545 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain` | g3 | 0.0888 |
| 546 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_null_max` | g3 | 0.0002 |
| 547 | `fitness_quant_collapsed.csv` | `reading=pooled` | `gain_dedupe` | g3 | 0.13 |
| 548 | `numbers_fitness_null.csv` | `version=quant_collapsed group=pooled series= name=gain_dedupe_max` | `value` | g3 | 0.0138 |
| 549 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=n_seeds` | `value` | count | 10 |
| 550 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.916 |
| 551 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=fe_at_bound_share` | `value` | percent | 30.0% |
| 552 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_M0` | `value` | count | 10 |
| 553 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_M1` | `value` | count | 0 |
| 554 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_fitness_only` | `value` | count | 0 |
| 555 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_M2` | `value` | count | 0 |
| 556 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_label_undetermined` | `value` | count | 0 |
| 557 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_passed` | `value` | count | 10 |
| 558 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_undetermined` | `value` | count | 0 |
| 559 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_wrong` | `value` | count | 0 |
| 560 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=n_seeds` | `value` | count | 10 |
| 561 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M0 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 562 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_M0` | `value` | count | 0 |
| 563 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_M1` | `value` | count | 9 |
| 564 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_fitness_only` | `value` | count | 0 |
| 565 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_M2` | `value` | count | 0 |
| 566 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_label_undetermined` | `value` | count | 1 |
| 567 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_passed` | `value` | count | 9 |
| 568 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_undetermined` | `value` | count | 1 |
| 569 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_wrong` | `value` | count | 0 |
| 570 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=n_seeds` | `value` | count | 10 |
| 571 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M1 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 572 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_M0` | `value` | count | 0 |
| 573 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_M1` | `value` | count | 0 |
| 574 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_fitness_only` | `value` | count | 10 |
| 575 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_M2` | `value` | count | 0 |
| 576 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_label_undetermined` | `value` | count | 0 |
| 577 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_passed` | `value` | count | 10 |
| 578 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_undetermined` | `value` | count | 0 |
| 579 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_wrong` | `value` | count | 0 |
| 580 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_seeds` | `value` | count | 10 |
| 581 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 582 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_M0` | `value` | count | 0 |
| 583 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_M1` | `value` | count | 0 |
| 584 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_fitness_only` | `value` | count | 10 |
| 585 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_M2` | `value` | count | 0 |
| 586 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_label_undetermined` | `value` | count | 0 |
| 587 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_passed` | `value` | count | 10 |
| 588 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_undetermined` | `value` | count | 0 |
| 589 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_wrong` | `value` | count | 0 |
| 590 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_seeds` | `value` | count | 10 |
| 591 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 592 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_M0` | `value` | count | 0 |
| 593 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_M1` | `value` | count | 0 |
| 594 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_fitness_only` | `value` | count | 0 |
| 595 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_M2` | `value` | count | 9 |
| 596 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_label_undetermined` | `value` | count | 1 |
| 597 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_passed` | `value` | count | 9 |
| 598 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_undetermined` | `value` | count | 1 |
| 599 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_wrong` | `value` | count | 0 |
| 600 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=n_seeds` | `value` | count | 10 |
| 601 | `numbers_fitness_recovery.csv` | `version=no_swarm group=M2 series=asserted name=pass_mark_met` | `value` | yesno | yes |
| 602 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=n_seeds` | `value` | count | 10 |
| 603 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.918 |
| 604 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=fe_at_bound_share` | `value` | percent | 20.0% |
| 605 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=n_seeds` | `value` | count | 10 |
| 606 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=kernel_beta_mean` | `value` | g3 | 0.913 |
| 607 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=asserted name=fe_at_bound_share` | `value` | percent | 40.0% |
| 608 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=n_seeds` | `value` | count | 10 |
| 609 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=kernel_beta_mean` | `value` | g3 | 0.535 |
| 610 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_gamma2 series=asserted name=fe_at_bound_share` | `value` | percent | 100.0% |
| 611 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=n_seeds` | `value` | count | 10 |
| 612 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.917 |
| 613 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=fe_at_bound_share` | `value` | percent | 40.0% |
| 614 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `role` | text | primary |
| 615 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `n` | count | 2,067 |
| 616 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `rho` | g3 | 0.345 |
| 617 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.307 |
| 618 | `fitness_outside.csv` | `version=full set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.383 |
| 619 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `role` | text | secondary |
| 620 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `n` | count | 2,067 |
| 621 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `rho` | g3 | 0.361 |
| 622 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `rho_lo` | g3 | 0.322 |
| 623 | `fitness_outside.csv` | `version=full set=headline measure=downloads_30d` | `rho_hi` | g3 | 0.397 |
| 624 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `role` | text | secondary |
| 625 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `n` | count | 2,067 |
| 626 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `rho` | g3 | 0.129 |
| 627 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `rho_lo` | g3 | 0.0878 |
| 628 | `fitness_outside.csv` | `version=full set=headline measure=likes` | `rho_hi` | g3 | 0.172 |
| 629 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `role` | text | primary |
| 630 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `n` | count | 2,077 |
| 631 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `rho` | g3 | -0.127 |
| 632 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `rho_lo` | g3 | -0.167 |
| 633 | `fitness_outside.csv` | `version=full set=headline measure=log_params` | `rho_hi` | g3 | -0.0838 |
| 634 | `fitness_outside.csv` | `version=full set=headline measure=official` | `role` | text | control |
| 635 | `fitness_outside.csv` | `version=full set=headline measure=official` | `n` | count | 2,081 |
| 636 | `fitness_outside.csv` | `version=full set=headline measure=official` | `rho` | g3 | 0.147 |
| 637 | `fitness_outside.csv` | `version=full set=headline measure=official` | `rho_lo` | g3 | 0.107 |
| 638 | `fitness_outside.csv` | `version=full set=headline measure=official` | `rho_hi` | g3 | 0.187 |
| 639 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `n` | count | 105 |
| 640 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho` | g3 | 0.544 |
| 641 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.404 |
| 642 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.667 |
| 643 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `n` | count | 105 |
| 644 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `rho` | g3 | 0.0288 |
| 645 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `rho_lo` | g3 | -0.203 |
| 646 | `fitness_sensitivity_outside.csv` | `version=full base=Llama-3.1-8B set=headline measure=log_params` | `rho_hi` | g3 | 0.251 |
| 647 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `n` | count | 77 |
| 648 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.5 |
| 649 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.282 |
| 650 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.671 |
| 651 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `n` | count | 77 |
| 652 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `rho` | g3 | 0.255 |
| 653 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `rho_lo` | g3 | -0.00591 |
| 654 | `fitness_sensitivity_outside.csv` | `version=full base=Mistral-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.481 |
| 655 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `n` | count | 83 |
| 656 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.469 |
| 657 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.279 |
| 658 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.636 |
| 659 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `n` | count | 88 |
| 660 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `rho` | g3 | 0.283 |
| 661 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `rho_lo` | g3 | 0.106 |
| 662 | `fitness_sensitivity_outside.csv` | `version=full base=Qwen2.5-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.434 |
| 663 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `n` | count | 55 |
| 664 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho` | g3 | 0.359 |
| 665 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_lo` | g3 | -0.0395 |
| 666 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.663 |
| 667 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `n` | count | 55 |
| 668 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `rho` | g3 | -0.263 |
| 669 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `rho_lo` | g3 | -0.492 |
| 670 | `fitness_sensitivity_outside.csv` | `version=full base=Gemma-2-9B set=headline measure=log_params` | `rho_hi` | g3 | -0.0451 |
| 671 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `role` | text | primary |
| 672 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `n` | count | 2,067 |
| 673 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `rho` | g3 | 0.344 |
| 674 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.303 |
| 675 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.381 |
| 676 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `role` | text | secondary |
| 677 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `n` | count | 2,067 |
| 678 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `rho` | g3 | 0.357 |
| 679 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `rho_lo` | g3 | 0.317 |
| 680 | `fitness_outside.csv` | `version=no_swarm set=headline measure=downloads_30d` | `rho_hi` | g3 | 0.395 |
| 681 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `role` | text | secondary |
| 682 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `n` | count | 2,067 |
| 683 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `rho` | g3 | 0.12 |
| 684 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `rho_lo` | g3 | 0.0752 |
| 685 | `fitness_outside.csv` | `version=no_swarm set=headline measure=likes` | `rho_hi` | g3 | 0.163 |
| 686 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `role` | text | primary |
| 687 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `n` | count | 2,077 |
| 688 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `rho` | g3 | -0.13 |
| 689 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `rho_lo` | g3 | -0.173 |
| 690 | `fitness_outside.csv` | `version=no_swarm set=headline measure=log_params` | `rho_hi` | g3 | -0.0846 |
| 691 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `role` | text | control |
| 692 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `n` | count | 2,081 |
| 693 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `rho` | g3 | 0.127 |
| 694 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `rho_lo` | g3 | 0.0844 |
| 695 | `fitness_outside.csv` | `version=no_swarm set=headline measure=official` | `rho_hi` | g3 | 0.17 |
| 696 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `n` | count | 105 |
| 697 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho` | g3 | 0.544 |
| 698 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.405 |
| 699 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.666 |
| 700 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `n` | count | 105 |
| 701 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `rho` | g3 | 0.0288 |
| 702 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `rho_lo` | g3 | -0.218 |
| 703 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Llama-3.1-8B set=headline measure=log_params` | `rho_hi` | g3 | 0.247 |
| 704 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `n` | count | 77 |
| 705 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.5 |
| 706 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.27 |
| 707 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.662 |
| 708 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `n` | count | 77 |
| 709 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `rho` | g3 | 0.255 |
| 710 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `rho_lo` | g3 | 0.0108 |
| 711 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Mistral-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.481 |
| 712 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `n` | count | 83 |
| 713 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.483 |
| 714 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.303 |
| 715 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.633 |
| 716 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `n` | count | 88 |
| 717 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `rho` | g3 | 0.276 |
| 718 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `rho_lo` | g3 | 0.108 |
| 719 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Qwen2.5-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.437 |
| 720 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `n` | count | 55 |
| 721 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho` | g3 | 0.471 |
| 722 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.164 |
| 723 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.732 |
| 724 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `n` | count | 55 |
| 725 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `rho` | g3 | -0.269 |
| 726 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `rho_lo` | g3 | -0.568 |
| 727 | `fitness_sensitivity_outside.csv` | `version=no_swarm base=Gemma-2-9B set=headline measure=log_params` | `rho_hi` | g3 | 0.0599 |
| 728 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `role` | text | primary |
| 729 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `n` | count | 1,092 |
| 730 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `rho` | g3 | 0.333 |
| 731 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.276 |
| 732 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.389 |
| 733 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `role` | text | secondary |
| 734 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `n` | count | 1,092 |
| 735 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `rho` | g3 | 0.334 |
| 736 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `rho_lo` | g3 | 0.274 |
| 737 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=downloads_30d` | `rho_hi` | g3 | 0.392 |
| 738 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `role` | text | secondary |
| 739 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `n` | count | 1,092 |
| 740 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `rho` | g3 | 0.232 |
| 741 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `rho_lo` | g3 | 0.17 |
| 742 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=likes` | `rho_hi` | g3 | 0.291 |
| 743 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `role` | text | primary |
| 744 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `n` | count | 1,098 |
| 745 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `rho` | g3 | -0.0808 |
| 746 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `rho_lo` | g3 | -0.139 |
| 747 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=log_params` | `rho_hi` | g3 | -0.0256 |
| 748 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `role` | text | control |
| 749 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `n` | count | 1,099 |
| 750 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `rho` | g3 | 0.199 |
| 751 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `rho_lo` | g3 | 0.14 |
| 752 | `fitness_outside.csv` | `version=quant_collapsed set=headline measure=official` | `rho_hi` | g3 | 0.264 |
| 753 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `n` | count | 49 |
| 754 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho` | g3 | 0.632 |
| 755 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.428 |
| 756 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.785 |
| 757 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `n` | count | 49 |
| 758 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `rho` | g3 | 0.29 |
| 759 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `rho_lo` | g3 | -0.12 |
| 760 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Llama-3.1-8B set=headline measure=log_params` | `rho_hi` | g3 | 0.627 |
| 761 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `n` | count | 51 |
| 762 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.197 |
| 763 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | -0.0976 |
| 764 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.507 |
| 765 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `n` | count | 51 |
| 766 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `rho` | g3 | 0.238 |
| 767 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `rho_lo` | g3 | -0.0896 |
| 768 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Mistral-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.488 |
| 769 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `n` | count | 44 |
| 770 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho` | g3 | 0.396 |
| 771 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_lo` | g3 | 0.132 |
| 772 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.74 |
| 773 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `n` | count | 46 |
| 774 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `rho` | g3 | 0.195 |
| 775 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `rho_lo` | g3 | -0.0906 |
| 776 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Qwen2.5-7B set=headline measure=log_params` | `rho_hi` | g3 | 0.412 |
| 777 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `n` | count | 36 |
| 778 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho` | g3 | 0.153 |
| 779 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_lo` | g3 | -0.379 |
| 780 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=downloads_per_day` | `rho_hi` | g3 | 0.617 |
| 781 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `n` | count | 36 |
| 782 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `rho` | g3 | -0.323 |
| 783 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `rho_lo` | g3 | -0.621 |
| 784 | `fitness_sensitivity_outside.csv` | `version=quant_collapsed base=Gemma-2-9B set=headline measure=log_params` | `rho_hi` | g3 | 0.00627 |
| 785 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 786 | `numbers_kernel_fe.csv` | `version=full group=pooled series=all name=fe_beta` | `value` | g3 | 0.683 |
| 787 | `numbers_kernel_fe.csv` | `version=full group=M2 series=all name=pooled_beta_mean` | `value` | g3 | 1.37 |
| 788 | `numbers_kernel_fe.csv` | `version=full group=M2 series=all name=fe_beta_mean` | `value` | g3 | 0.894 |
| 789 | `numbers_fitness_recovery.csv` | `version=full group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.916 |
| 790 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=pooled_beta` | `value` | g3 | 1.01 |
| 791 | `numbers_kernel_fe.csv` | `version=no_swarm group=pooled series=all name=fe_beta` | `value` | g3 | 0.908 |
| 792 | `numbers_kernel_fe.csv` | `version=no_swarm group=M2 series=all name=pooled_beta_mean` | `value` | g3 | 1.32 |
| 793 | `numbers_kernel_fe.csv` | `version=no_swarm group=M2 series=all name=fe_beta_mean` | `value` | g3 | 0.949 |
| 794 | `numbers_fitness_recovery.csv` | `version=no_swarm group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.918 |
| 795 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=pooled_beta` | `value` | g3 | 1 |
| 796 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=pooled series=all name=fe_beta` | `value` | g3 | 0.652 |
| 797 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=M2 series=all name=pooled_beta_mean` | `value` | g3 | 1.34 |
| 798 | `numbers_kernel_fe.csv` | `version=quant_collapsed group=M2 series=all name=fe_beta_mean` | `value` | g3 | 0.877 |
| 799 | `numbers_fitness_recovery.csv` | `version=quant_collapsed group=fitness_only_lognormal series=calibration name=kernel_beta_mean` | `value` | g3 | 0.917 |
| 800 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 801 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_lo` | `value` | g3 | 0.922 |
| 802 | `numbers_kernel_families.csv` | `version=full group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 803 | `quoted constant` | `alpha_full` | `text` | text | alpha 2.04 to 2.11 over all models with children, 1.60 to 1.94 over the hubs |
| 804 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta` | `value` | g3 | 1.01 |
| 805 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_lo` | `value` | g3 | 0.919 |
| 806 | `numbers_kernel_families.csv` | `version=no_swarm group=pooled series=all name=beta_hi` | `value` | g3 | 1.09 |
| 807 | `quoted constant` | `alpha_no_swarm` | `text` | text | alpha 2.04 to 2.11 over all models with children, 1.66 to 1.94 over the hubs |
| 808 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta` | `value` | g3 | 1 |
| 809 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_lo` | `value` | g3 | 0.955 |
| 810 | `numbers_kernel_families.csv` | `version=quant_collapsed group=pooled series=all name=beta_hi` | `value` | g3 | 1.06 |
| 811 | `quoted constant` | `alpha_quant_collapsed` | `text` | text | alpha 1.79 to 1.85 over all models with children, 1.55 to 2.04 over the hubs |
| 812 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta` | `value` | g3 | 0.775 |
| 813 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.7 |
| 814 | `numbers_kernel_official.csv` | `version=full group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.875 |
| 815 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta` | `value` | g3 | 0.993 |
| 816 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.812 |
| 817 | `numbers_kernel_official.csv` | `version=full group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.13 |
| 818 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `verdict` | text | differ |
| 819 | `kernel_official_tests.csv` | `version=full test=official_vs_community_beta` | `p_adj` | g3 | 0.0264 |
| 820 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta` | `value` | g3 | 0.754 |
| 821 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.688 |
| 822 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.84 |
| 823 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta` | `value` | g3 | 1 |
| 824 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.84 |
| 825 | `numbers_kernel_official.csv` | `version=no_swarm group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.14 |
| 826 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `verdict` | text | differ |
| 827 | `kernel_official_tests.csv` | `version=no_swarm test=official_vs_community_beta` | `p_adj` | g3 | 0.00646 |
| 828 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta` | `value` | g3 | 0.752 |
| 829 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_lo` | `value` | g3 | 0.671 |
| 830 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=official name=main_beta_hi` | `value` | g3 | 0.85 |
| 831 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta` | `value` | g3 | 1.01 |
| 832 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_lo` | `value` | g3 | 0.953 |
| 833 | `numbers_kernel_official.csv` | `version=quant_collapsed group=pooled series=community name=main_beta_hi` | `value` | g3 | 1.08 |
| 834 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `verdict` | text | differ |
| 835 | `kernel_official_tests.csv` | `version=quant_collapsed test=official_vs_community_beta` | `p_adj` | g3 | 4.79e-06 |
| 836 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 837 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.383 |
| 838 | `params_full.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.38 |
| 839 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.829 |
| 840 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.409 |
| 841 | `params_no_swarm.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.4 |
| 842 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta` | g3 | 0.944 |
| 843 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.664 |
| 844 | `params_quant_collapsed.csv` | `group=base:Llama-3.1-8B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.3 |
| 845 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 846 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.693 |
| 847 | `params_full.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.43 |
| 848 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.981 |
| 849 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.708 |
| 850 | `params_no_swarm.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.42 |
| 851 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta` | g3 | 1.2 |
| 852 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.979 |
| 853 | `params_quant_collapsed.csv` | `group=base:Mistral-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.53 |
| 854 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 855 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.191 |
| 856 | `params_full.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.2 |
| 857 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.676 |
| 858 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.197 |
| 859 | `params_no_swarm.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 1.19 |
| 860 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta` | g3 | 0.702 |
| 861 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.496 |
| 862 | `params_quant_collapsed.csv` | `group=base:Qwen2.5-7B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 0.936 |
| 863 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 864 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.194 |
| 865 | `params_full.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.48 |
| 866 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 1.15 |
| 867 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 0.196 |
| 868 | `params_no_swarm.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 2.46 |
| 869 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta` | g3 | 2.8 |
| 870 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_lo` | g3 | 1.45 |
| 871 | `params_quant_collapsed.csv` | `group=base:Gemma-2-9B series=all fit=headline window=base_25m` | `beta_hi` | g3 | 4 |
| 872 | `numbers_kernel_official.csv` | `version=full group=base:Qwen2.5-7B series= name=n_official_nodes` | `value` | count | 17 |
| 873 | `numbers_kernel_official.csv` | `version=no_swarm group=base:Qwen2.5-7B series= name=n_official_nodes` | `value` | count | 17 |
| 874 | `numbers_kernel_official.csv` | `version=quant_collapsed group=base:Qwen2.5-7B series= name=n_official_nodes` | `value` | count | 9 |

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
| `numbers_fitness_null.csv` | 706f9f63afcc1f3a450c7df80cdd93fb |
| `numbers_fitness_recovery.csv` | df119432484671076ba7b4eac717c209 |
| `numbers_kernel_families.csv` | 2aa2ede3af50e5279385b034d57ca512 |
| `numbers_kernel_fe.csv` | 144dd5f9c01757bf9ff8a66f8a2e4694 |
| `numbers_kernel_official.csv` | 31e5fec2d9b33ad5a45d255d917bb927 |
| `params_full.csv` | 2be8331f4e5734ef634d98562cc417b1 |
| `params_no_swarm.csv` | 40fbf0421f2b28f7025333a4c708bdbf |
| `params_quant_collapsed.csv` | 01799974442c47d3ef623ed04f39da28 |
