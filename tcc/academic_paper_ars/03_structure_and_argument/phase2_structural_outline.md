# Phase 2 — Blueprint Estrutural do Artigo (`structure_architect_agent`)

- **Padrão Estrutural:** IMRaD (Artigo Empírico de Engenharia de Sistemas Embarcados e TinyML)
- **Orçamento Total Alvo:** ~5.500–6.500 palavras

| Seção | Subseções | Evidências / Figuras / Tabelas | Orçamento (%) |
| :--- | :--- | :--- | :---: |
| **Resumo & Abstract** | Estruturados (Contexto, Objetivo, Método, Resultados, Conclusão) + 6 Palavras-chave | — | ~4% |
| **1. Introdução** | Contexto canavieiro, gargalos de borda (aliasing + contenção), RQ1–RQ4, 5 contribuições | Daphal & Koli (2022), CONAB (2024), Barbedo (2019) | ~12% |
| **2. Fundamentação Teórica** | 2.1 Edge Computing & MAVLink; 2.2 MobileNetV2 & TinyML INT8/QAT; 2.3 Amostragem de Nyquist & Box-Averaging | Eq. (1) Quantização Afim, Eq. (2) Box-Averaging | ~16% |
| **3. Materiais e Métodos** | 3.1 Plataforma ESP32-S3 & Endurecimento; 3.2 Auditoria MD5 & Treino `v08`/`v09`; 3.3 Modo 7 (RGB8888 + LUT Q16); 3.4 FreeRTOS Dual-Core + SRAM `esp-nn`; 3.5 HIL MAVLink *Pause-and-Classify* | Tabela 1 (Auditoria MD5), Eq. (3) LUT Q16 | ~28% |
| **4. Resultados e Discussão** | 4.1 Fidelidade Radiométrica (8 modos); 4.2 Impacto da Auditoria MD5 (`v07` vs `v08`); 4.3 Evolução em Silício (Testes 1–8); 4.4 Stress Test 9.269 & *Domain Shift*; 4.5 Co-Simulação HIL & SIG | Tabelas 2–5, Figuras 1–5 | ~30% |
| **5. Limitações, Trabalhos Futuros e Conclusão** | Limitações declaradas (domínio fechado, sensor simulado/bancada), DANN, 12ª classe (*RedRot*), voo em campo | Ganin et al. (2016) | ~10% |
