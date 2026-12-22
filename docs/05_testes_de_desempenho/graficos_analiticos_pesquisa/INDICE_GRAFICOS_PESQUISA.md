# Índice dos Gráficos Analíticos de Pesquisa (Dados Reais Acumulados)

**Gerado em:** 2026-12-21 05:50:53  
**Script gerador:** [`scripts/generate_research_analytics_charts.py`](../../../scripts/generate_research_analytics_charts.py)  
**CSV de auditoria de paridade:** [`paridade_pc_vs_esp32_D1_360.csv`](paridade_pc_vs_esp32_D1_360.csv)

| # | Arquivo | Achado Principal Medido |
| :-: | :--- | :--- |
| 01 | `01_rejeicao_seletiva_e_calibracao_ece.png` | Em `D1`, `conf ≥ 0,80` no `α=0.35@224` atinge **98.3%** de acerto com **79.7%** de cobertura (`ECE D1=2.30%` vs. `ECE D2_B1=52.03%`). |
| 02 | `02_curvas_roc_ood_por_regime.png` | No `α=0.35@192`, `AUROC D1 vs OOD (-Entropia)` = **86.2%**, `D2_B1 vs OOD` = **52.3%**, mistura `D1+D2_B1` (Benchmark 09) = **68.0%**. |
| 03 | `03_heatmap_cross_domain_e_afinidade_d2.png` | Em `α=0.35@224`, `D2_B1` = **16.5%**, `RedRot` absorve **37.0%** das amostras de `D2` e `Viral Disease → Mosaic` = **0.0%**. |
| 04 | `04_pareto_silicio_real_e_memoria_n16r8.png` | Corrige estimativas Colab com medições em silício (`01`: **404.8 ms** vs `02`: **526.2 ms** vs `04`: **552.4 ms**); mostra inversão `02 ↔ 04` e SRAM interna livre mín. de `54,2 KB`. |
| 05 | `05_auditoria_anti_leakage_dataset_v11.png` | `19926` brutas → `19086` limpas (`-840` MD5) → `12520` grupos `dHash D4` (`15263` treino / `1913` val / `1910` teste, `0%` leakage). |
| 06 | `06_paridade_numerica_pc_vs_esp32s3.png` | Paridade em `D1` (n=360): `α=0.35@192` match **95.28%** (`MAE=0.0198`, `r=0.9771`); `α=0.35@224` match **97.22%** (`MAE=0.0142`). |
| 07 | `07_gantt_dualcore_e_estabilidade_termica.png` | Gantt real 2 frames (`T1` 1441 ms → `T6` 386 ms / `v11_01` 544 ms) e `7.200` inferências contínuas entre **44.3–46.3 °C** (folga térmica **28.7 °C**). |
| 08 | `08_ablacao_fatorial_jpegdraw_e_bias_dc.png` | Viés DC `M0` = **-2.90 LSB** vs `M7` = **+0.00 LSB**; ganho isolado `M0→M7` em `v08 limpo` = **+1.82 pp**, ganho limpeza MD5 (`v08 M7`) = **+23.64 pp**. |
| 09 | `09_painel_hil_gabarito_predito_entropia.png` | Auditoria HIL: **34/55** acertos, **8** FN de Carvão, **10** FP de Sadia; ciclo total médio = **1130.1 ms** (`501+94+283+252` ms) vs meta `1.850 ms`. |
| 10a | `10a_latencia_decode_vs_tamanho_jpeg.png` | Correlação `decode_ms` vs KB (`R²=0.152`) e vs Megapixels (`R²=0.358` em 192px / `R²=0.620` em 224px); degrau fixo médio = **+35.2 ms**. |
| 10b | `10b_galeria_visual_extremos_D1.png` | Galeria `3×6` com miniaturas reais de `D1` (piores margens, fronteira e 1 melhor exemplo por classe) para `α=0.35@192`. |
