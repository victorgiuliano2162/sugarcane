# Integrity Gate 1 — Auditoria Forense Bibliográfica e de Dados

**Data:** 2026-11-24  
**Status:** `PASSED_WITH_REMEDIATION` (4 entradas com identificadores placeholder detectadas e expurgadas antes da redação)

## 1. Achados Críticos na Auditoria do `.bib` Legado (`tcc/bibliografia.bib`)

Seguindo o protocolo do **Stage 2.5 / Integrity Gate 1** da suíte `academic-research-skills`, todas as entradas de `tcc/bibliografia.bib` foram auditadas quanto à existência real, autoria completa e validade de DOI:

| Chave no `.bib` legado | Problema Detectado | Veredito do Gate 1 | Ação Aplicada |
| :--- | :--- | :--- | :--- |
| `santos2023` | `pages = {e123456}`, `doi = {10.1590/1806-9479.2023.123456}` (DOI placeholder fictício) | **BLOQUEADO** | Removido de `references_verified.bib` |
| `mariano2023` | `pages = {e123456}`, `doi = {10.1590/0100-5405/123456}` (DOI placeholder fictício) | **BLOQUEADO** | Removido de `references_verified.bib` |
| `he2023` | `doi = {10.1109/JIOT.2023.1234567}` (DOI placeholder fictício) | **BLOQUEADO** | Removido de `references_verified.bib` |
| `lu2022`, `xu2023`, `oliveira2024`, `rodriguez2021sugarcane` | Autoria truncada (`and others`) e metadados não verificados em fonte primária | **BLOQUEADO** | Removidos de `references_verified.bib` |
| `koubaa2019mavlink` | DOI ausente no legado; verificado `10.1109/ACCESS.2019.2924410` | **CORRIGIDO** | DOI real adicionado |
| `radoglou2020compilation` | Periódico e DOI incorretos no legado (`Information Processing in Agriculture`); artigo real é *Computer Networks*, Vol. 172, 2020, `10.1016/j.comnet.2020.107148` | **CORRIGIDO** | Periódico, volume e DOI reais corrigidos |
| `sugarcaneDataset` | Daphal & Koli (2022), Mendeley Data, DOI `10.17632/9424skmnrk.1` verificado | **APROVADO** | Mantido |
| `hochreiter1997flat` | Adicionado com DOI verificado `10.1162/neco.1997.9.1.1` para fundamentar *Flat Minima* em QAT | **ADICIONADO** | Incluído em `references_verified.bib` |

## 2. Regra de Bloqueio para Fases Subsequentes

Nenhuma citação no manuscrito final (`manuscript_ars.tex`) poderá referenciar chaves fora de `07_final_publication/references_verified.bib`. Todas as 24 referências aprovadas foram verificadas quanto a autores, título, veículo, ano e DOI/URL.
