# Phase 6 — Relatório de Revisão por Pares (`academic-paper-reviewer` / `peer_reviewer_agent`)

`calibration_status: NOT_CALIBRATED`  
`criteria_binding_unavailable` (avaliação conduzida sob critérios acadêmicos gerais de Engenharia de Sistemas Embarcados, TinyML e Agricultura de Precisão)

**Manuscrito Avaliado:** `04_draft_and_visualizations/phase4_initial_manuscript.md`  
**Perspectivas do Painel:** (1) *Methodology & Embedded Systems Reviewer* e (2) *Devil's Advocate*

## 1. Avaliação Categórica e Veredito

| Dimensão | Avaliação | Síntese |
| :--- | :---: | :--- |
| **Originality** | **Strong** | Auditoria MD5 + Modo 7 ($\text{PSNR}=\infty$) + paralelismo híbrido ESP32-S3 + HIL MAVLink. |
| **Methodological Rigor** | **Weak / Needs Major Revision** | Confundimento na Seção 4.2 (`v07` vs `v08`), omissão dos Testes 3–4, ausência de F1 por classe e p95/p99, e inconsistência cinemática na Seção 4.5. |
| **Evidence Sufficiency** | **Moderate / Needs Revision** | Números reconciliados com CSVs, mas faltam tabelas comparativas consolidadas e métricas por classe. |
| **Argument Coherence** | **Moderate / Needs Revision** | Projeção de 1.320 pontos sem tempo de voo; necessidade de explicitar limites de validade externa (sem câmera física no HIL e *Domain Shift* de 3,13%). |
| **Writing Quality** | **Moderate / Needs Revision** | Necessidade de expandir para artigo completo com Resumo/Abstract, Tabelas 1–4, equações numeradas e legendas formais. |

**Veredito Editorial:** **Major Revision**

## 2. Achados Consolidados para Ação (Etapa 6)

1. **[CRÍTICO]** Corrigir a cinemática da Seção 4.5 (explicar o fator de aceleração da simulação vs. tempo físico real a $5,0\text{ m/s}$ e recalcular a projeção de autonomia em 25 min incluindo tempo de deslocamento entre waypoints).
2. **[CRÍTICO]** Desambiguar a comparação `v07` vs. `v08` (Seção 4.2), isolando o ganho do Modo 7 sobre o mesmo modelo (`v08` em 550 limpas: $89,27\% \rightarrow 91,09\%$) e explicando a diferença entre emulação em host ($91,09\%$) e hardware ESP32-S3 ($89,82\%$).
3. **[CRÍTICO]** Recalibrar as reivindicações de validade externa (deixar explícito que o HIL valida o pipeline computacional e de telemetria com injeção WebSocket, sem câmera física, e discutir o *Domain Shift* de $3,13\%$ com proposição de rejeição por confiança).
4. **[MAIOR]** Explicitar os Testes 3 e 4 (auditorias dos 8 modos JPEGDraw sobre `v07` e `v08`), remover ou limitar a menção ao `v09` sem dados tabulados, e adicionar tabela completa de Precisão/Revocação/F1 das 11 classes + Macro-F1 + p95/p99 de latência no Teste 6.
5. **[MAIOR/MENOR]** Especificar o tamanho e alocação da *Tensor Arena* ($800\text{ KB}$ em Octal PSRAM), a análise de não-overflow do `BoxAccumulator` (`uint16_t`) sob `JPEG_SCALE_HALF`, a nomenclatura `RGB888`/`RGB8888`, e formatar integralmente em LaTeX com Tabelas, Equações numeradas, Figuras 1–5 e Resumo/Abstract bilíngues.
