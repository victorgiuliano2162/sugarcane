# Phase 1 — Estratégia de Literatura e Bibliografia Anotada (`literature_strategist_agent`)

## 1. Research Question Brief (RQ Brief)

- **RQ1 (Fidelidade Radiométrica e Amostragem):** Como eliminar o viés DC e o *aliasing* espacial na decodificação JPEG em microcontroladores sem sistema operacional Linux, atingindo paridade numérica com o pipeline de treinamento em ponto flutuante?
- **RQ2 (Curadoria de Dados e Auditoria MD5):** Qual é o impacto quantitativo da contaminação por duplicatas binárias exatas entre classes (*cross-class label collision*) sobre a sensibilidade de patologias minoritárias (*smut* / *Pokkah Boeng*) em modelos quantizados INT8?
- **RQ3 (Arquitetura de Memória e Paralelismo Dual-Core):** Em que medida o acoplamento entre pipeline assíncrono FreeRTOS (Core 0 / Core 1), alocação de *scratch buffers* em SRAM interna para instruções SIMD `esp-nn` e aceleração da Octal PSRAM (80 MHz DDR) reduz a latência e elimina a contenção de barramento sob telemetria web concorrente?
- **RQ4 (Generalização e Operação HIL com VANT):** Qual é o limite de generalização (*Domain Shift*) frente a sensores heterogêneos e qual é a viabilidade temporal da máquina de estados *Pause-and-Classify* em co-simulação HIL via protocolo MAVLink?

## 2. Estratégia de Busca e Eixos Temáticos

| Eixo Temático | Termos / Descritores | Fontes Verificadas Selecionadas |
| :--- | :--- | :--- |
| **1. Fitopatologia da Cana e Dataset** | sugarcane leaf disease dataset, UAV plant stress monitoring | Daphal & Koli (2022); Barbedo (2019); CONAB (2024, 2025); Freyre (2004); Mello (2007) |
| **2. Arquiteturas Compactas e TinyML/QAT** | MobileNetV2, depthwise separable convolution, INT8 quantization, QAT, Flat Minima, Focal Loss | Howard et al. (2017, 2019); Sandler et al. (2018); Jacob et al. (2018); Lin et al. (2017); Warden & Situnayake (2019); Hochreiter & Schmidhuber (1997); Moons et al. (2020) |
| **3. Processamento de Sinal e Amostragem** | Nyquist-Shannon sampling theorem, anti-aliasing box averaging, digital image processing | Nyquist (1928); Shannon (1949); Gonzalez & Woods (2018) |
| **4. Hardware ESP32-S3, SIMD e Edge Computing** | ESP32-S3 Xtensa LX7 PIE SIMD, esp-nn, TFLite Micro, edge computing | Espressif Systems (2023a, 2023b, 2024); Satyanarayanan et al. (2009); Shi et al. (2016); Kagermann et al. (2013) |
| **5. VANTs, MAVLink e Domain Shift** | MAVLink survey, UAV precision agriculture, domain-adversarial neural networks | Koubâa et al. (2019); Radoglou-Grammatikis et al. (2020); Ganin et al. (2016) |

## 3. Bibliografia Anotada (Síntese por Eixo)

1. **Sandler et al. (2018) & Howard et al. (2017):** Fundamentam os *inverted residuals*, *linear bottlenecks* e convoluções separáveis em profundidade da MobileNetV2, essenciais para viabilizar execução INT8 em microcontroladores com <1 MB de Tensor Arena.
2. **Jacob et al. (2018) & Warden & Situnayake (2019):** Estabelecem a aritmética inteira afim INT8 e o *Quantization-Aware Training* (QAT) em TinyML, base para a conversão TFLite Micro sem degradação de acurácia.
3. **Hochreiter & Schmidhuber (1997) & Lin et al. (2017):** Explicam teoricamente por que mínimos planos (*Flat Minima*) sobrevivem à discretização INT8 e como a *Focal Loss* ($\gamma=2,0$) corrige o desbalanceamento de gradiente em classes críticas como *smut*.
4. **Nyquist (1928), Shannon (1949) & Gonzalez & Woods (2018):** Fornecem o rigor matemático que comprova a violação de amostragem na subamostragem pontual (RGB565 *Last-Pixel-Wins*) e fundamentam o filtro passa-baixas *Box Averaging* do Modo 7.
5. **Daphal & Koli (2022):** Fonte primária do *Sugarcane Leaf Disease Dataset* (`10.17632/9424skmnrk.1`), utilizado neste estudo como base secundária (*Archive*) para quantificar empiricamente o fenômeno de *Domain Shift* entre câmeras heterogêneas.
6. **Koubâa et al. (2019) & Radoglou-Grammatikis et al. (2020):** Estruturam o protocolo MAVLink (`GLOBAL_POSITION_INT`, `COMMAND_LONG`) e o estado da arte em VANTs para agricultura de precisão.
7. **Ganin et al. (2016):** Fundamentam a proposição de Adaptação Adversarial de Domínio (DANN) como trabalho futuro diante do colapso de acurácia observado no domínio cruzado.
