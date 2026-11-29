# Integrity Gate 2 & Phase 5a — Auditoria Numérica e de Conformidade Bibliográfica (`citation_compliance_agent`)

**Data:** 2026-11-24  
**Status:** `PASSED` (0 referências órfãs, 0 DOIs placeholder, 100% dos números auditados nos CSVs)

## 1. Reconciliação Numérica com Planilhas CSV

| Métrica no Manuscrito | Valor Reportado | Fonte CSV Verificada | Status |
| :--- | :---: | :--- | :---: |
| Teste 1 (Baseline v07, $N=550$) | Dec $814,0 \pm 104,2\text{ ms}$; Inf $626,6 \pm 1,0\text{ ms}$; Tot $1.440,6 \pm 104,2\text{ ms}$; Acc $82,55\%$ | `01_baseline_single_core_v07_550.csv` | **OK** |
| Teste 2 (Dual-Core s/ SRAM, $N=550$) | Dec $1.032,4 \pm 137,4\text{ ms}$; Inf $777,4 \pm 12,2\text{ ms}$; Tot $1.809,7 \pm 139,4\text{ ms}$; Acc $82,55\%$ | `02_pipeline_dual_core_v07_550.csv` | **OK** |
| Teste 5 (SRAM + Fork-Join, $N=550$) | Dec $145,2 \pm 45,4\text{ ms}$; Inf $336,3 \pm 0,8\text{ ms}$; Tot $481,5 \pm 45,3\text{ ms}$; Acc $83,09\%$ | `03_sram_fork_join_240mhz_bruto_550.csv` | **OK** |
| Teste 6 (PSRAM 80 MHz + v08 Limpo, $N=550$) | Dec $102,7 \pm 39,4\text{ ms}$; Inf $283,4 \pm 0,5\text{ ms}$; Tot $386,1 \pm 39,3\text{ ms}$; Acc $89,82\%$ ($494/550$) | `04_psram80mhz_v08_limpo_550.csv` | **OK** |
| Teste 7 Primário ($N=6.748$) | Dec $98,2 \pm 29,7\text{ ms}$; Inf $283,4 \pm 0,5\text{ ms}$; Tot $381,5 \pm 29,7\text{ ms}$; Acc $82,26\%$ ($5.551/6.748$) | `05_dataset_completo_9269.csv` | **OK** |
| Teste 7 Archive ($N=2.521$) | Dec $77,9 \pm 29,1\text{ ms}$; Inf $283,4 \pm 0,5\text{ ms}$; Acc mapeada $3,13\%$ ($0,00\%$ direto) | `05_dataset_completo_9269.csv` | **OK** |
| Teste 8 (Fase 2 SPA + Telemetria, $N=132$) | Dec $96,3 \pm 29,1\text{ ms}$; Inf $284,4 \pm 1,0\text{ ms}$; Tot $380,7 \pm 29,2\text{ ms}$; Acc $78,03\%$ | `06_homologacao_fase2_telemetria_132.csv` | **OK** |
| JPEGDraw Modo 0 vs. Modo 7 ($N=550$) | Modo 0: $89,27\%$, Bias $-2,90$, PSNR $27,05\text{ dB}$; Modo 7: $91,09\%$, Bias $0,00$, MAE $0,00$, PSNR $\infty$ | `03_jpegdraw_8modos_v08_550limpas.csv` | **OK** |
| HIL MAVLink ($N=55$ waypoints) | Est $500,6 \pm 0,1\text{ ms}$; Dec $94,2 \pm 27,5\text{ ms}$; Inf $283,3 \pm 0,5\text{ ms}$; Ciclo $1.130,1 \pm 128,0\text{ ms}$ | `missao_hil_georreferenciada.csv` | **OK** |

**Nota de Reconciliação:** O valor de `92,43%` citado em `README.md:43` não corresponde aos CSVs auditados (`82,26%` nos 6.748 arquivos brutos do Teste 7 e `89,82%` no lote limpo de 550 amostras do Teste 6) e foi deliberadamente excluído deste manuscrito.

## 2. Conformidade Bibliográfica (APA 7.0 / `references_verified.bib`)

- **Total de chaves citadas no texto:** 22 chaves únicas, todas presentes em `07_final_publication/references_verified.bib`.
- **Citações órfãs:** 0.
- **Referências com DOI fictício/placeholder:** 0 (todas as entradas problemáticas do `.bib` legado foram bloqueadas no Gate 1).
