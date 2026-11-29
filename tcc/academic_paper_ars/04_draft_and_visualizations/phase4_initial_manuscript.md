# Diagnóstico Fitossanitário em Folhas de Cana-de-Açúcar via TinyML Dual-Core no ESP32-S3, Pré-Processamento Radiométrico sem Aliasing e Co-Simulação HIL com MAVLink

## 1. Introdução

A cultura da cana-de-açúcar (*Saccharum officinarum* L.) desempenha papel histórico, econômico e territorial central no Nordeste brasileiro e em Pernambuco, desde a implantação dos engenhos coloniais até a atual cadeia sucroenergética de açúcar, etanol e bioeletricidade (Freyre, 2004; Mello, 2007; CONAB, 2024). Na safra 2024/25, o acompanhamento oficial da Companhia Nacional de Abastecimento destaca a necessidade contínua de ganhos de eficiência agronômica frente a pressões climáticas e fitossanitárias (CONAB, 2024). Entre os principais fatores de perda produtiva em campo figuram patologias foliares de rápida disseminação, como o Carvão da Cana (*Sporisorium scitamineum*), a Ferrugem Marrom (*Puccinia melanocephala*), a Mancha Parda, a Clorose Zonada (*Banded Chlorosis*), o complexo *Pokkah Boeng* e viroses foliares.

A inspeção visual tradicional por caminhamento técnico é laboriosa, subjetiva e limitada pelo porte denso do dossel canavieiro, motivando o emprego de Veículos Aéreos Não Tripulados (VANTs) integrados a sistemas de visão computacional na Agricultura 4.0 (Kagermann et al., 2013; Barbedo, 2019; Radoglou-Grammatikis et al., 2020). Entretanto, arquiteturas que dependem de computação em nuvem esbarram na intermitência ou ausência de conectividade rural (Satyanarayanan et al., 2009; Shi et al., 2016), enquanto computadores de bordo baseados em GPUs embarcadas elevam o custo financeiro, o peso de carga útil e o consumo energético. A computação de borda extrema baseada em *TinyML* sobre microcontroladores de baixo custo surge como alternativa autônoma (Warden & Situnayake, 2019; Moons et al., 2020), mas sua implantação aérea no SoC dual-core **ESP32-S3** enfrenta quatro desafios fundamentais:

1. **Distorção radiométrica e *aliasing* espacial (RQ1):** Decodificadores JPEG embarcados frequentemente operam em RGB565 (16 bits) com subamostragem pontual (*Last-Pixel-Wins*), violando o Teorema da Amostragem de Nyquist-Shannon (Nyquist, 1928; Shannon, 1949; Gonzalez & Woods, 2018) e introduzindo um viés DC sistemático de $-2,90\text{ LSB}$.
2. **Contaminação silenciosa de bases públicas (RQ2):** Duplicatas binárias internas e colisões cruzadas de rótulos entre classes em conjuntos de dados públicos degradam o gradiente de treinamento e colapsam a sensibilidade de patologias críticas como o Carvão (*smut*).
3. **Contenção de barramento de memória e concorrência (RQ3):** A execução simultânea de decodificação de imagem, inferência neural INT8, servidor HTTP/WebSocket e telemetria a 1 Hz sobre a memória externa Octal PSRAM gera contenção severa caso os *buffers* críticos não sejam isolados na SRAM interna.
4. **Generalização entre sensores e fechamento de malha com VANT (RQ4):** Sensores ópticos heterogêneos induzem deslocamento de domínio (*Domain Shift*), e sensores CMOS de obturador rolante (*rolling shutter*) sofrem borrão de movimento (*motion blur*) em voo contínuo.

Este artigo apresenta o projeto, a auditoria forense de dados, a otimização de baixo nível em firmware nativo (ESP-IDF/FreeRTOS) e a validação experimental em silício físico e co-simulação *Hardware-in-the-Loop* (HIL) MAVLink de um sistema completo para classificação em tempo real de 11 classes fitossanitárias da cana-de-açúcar. As contribuições principais compreendem: (i) auditoria criptográfica por hash MD5 de 6.748 imagens e treinamento do modelo `v08` quantizado em INT8 com *Focal Loss* e interpolação por área; (ii) formulação do algoritmo on-chip **Modo 7** (`RGB8888 + Box-Averaging + LUT Q16 + IDCT`), atingindo paridade matemática exata ($\text{PSNR} = \infty$) com `tf.image.resize(method='area')`; (iii) arquitetura concorrente em dois níveis no FreeRTOS combinada a *scratch buffers* em SRAM interna (`48 KB + 25 KB`), Octal PSRAM a `80 MHz DDR` e SPA Vue.js 3 offline comprimida em Gzip (`89,1 KB`); (iv) avaliação exaustiva em silício sobre **9.269 imagens**, caracterizando empiricamente o *Domain Shift* frente à base secundária de Daphal e Koli (2022); e (v) validação HIL MAVLink da estratégia *Pause-and-Classify* em 55 waypoints com geração automática de camadas GeoJSON e mapas KDE para Sistemas de Informação Geográfica (SIG).

---

## 2. Fundamentação Teórica

### 2.1 Computação em Borda e Protocolo MAVLink em VANTs Agrícolas

A computação em borda (*edge computing*) desloca o processamento analítico para próximo do sensor óptico, assegurando latência determinística, independência de enlaces externos, redução de largura de banda e soberania dos dados (Satyanarayanan et al., 2009; Shi et al., 2016). Em aplicações agrícolas com VANTs (Barbedo, 2019; Radoglou-Grammatikis et al., 2020), a coordenação entre a carga útil computacional e o controlador de voo é padronizada pelo protocolo binário **MAVLink** (*Micro Air Vehicle Link*), que provê mensagens compactas verificadas por CRC-16 para telemetria geodésica (`GLOBAL_POSITION_INT`), atitude (`ATTITUDE`), estado (`HEARTBEAT`) e comandos de navegação (`COMMAND_LONG`) (Koubâa et al., 2019).

### 2.2 Arquitetura MobileNetV2, Quantização INT8 e Mínimos Planos

Redes Neurais Convolucionais (CNNs) combinadas ao aprendizado por transferência constituem a base da classificação visual automatizada (Krizhevsky et al., 2012; Yosinski et al., 2014; Goodfellow et al., 2016). Para microcontroladores com restrição estrita de memória, a família MobileNet fatora convoluções padrão em convoluções separáveis em profundidade (*Depthwise* $3\times 3$ e *Pointwise* $1\times 1$) (Howard et al., 2017). A **MobileNetV2** introduz blocos residuais invertidos e gargalos lineares (*linear bottlenecks*) parametrizáveis pelo multiplicador de largura $\alpha$ (Sandler et al., 2018), evitando operadores não suportados por kernels SIMD embarcados, diferentemente de blocos Squeeze-and-Excitation e Hard-Swish da MobileNetV3 (Howard et al., 2019).

A quantização inteira completa (INT8) mapeia valores reais $r \in \mathbb{R}$ para inteiros com sinal $q \in [-128, 127]$ pela transformação afim (Jacob et al., 2018):

$$q = \mathrm{clip}\left(\left\lfloor \frac{r}{S} \right\rceil + Z,\ -128,\ 127\right)$$

onde $S > 0$ é o fator de escala e $Z \in \mathbb{Z}$ o ponto zero. Durante o *Quantization-Aware Training* (QAT), a simulação de quantização empurra a otimização para mínimos planos (*flat minima*) da paisagem de perda (Hochreiter & Schmidhuber, 1997), tornando a rede resiliente à discretização de 8 bits e habilitando multiplicações e acumulações vetoriais SIMD de 128 bits no ESP32-S3 via biblioteca `esp-nn` (Espressif Systems, 2023a, 2023b, 2024).

### 2.3 Teoria da Amostragem Espacial e Anti-Aliasing

Pelo Teorema da Amostragem de Nyquist-Shannon (Nyquist, 1928; Shannon, 1949) e pela teoria clássica de processamento digital de imagens (Gonzalez & Woods, 2018), reduzir a resolução espacial de $W_0 \times H_0$ para $W_1 \times H_1$ (fator $M = W_0/W_1$) sem filtragem passa-baixas prévia provoca *aliasing* de altas frequências espaciais. A subamostragem pontual descarta a maioria dos pixels originais, distorcendo microlesões foliares. O filtro de Média em Caixa (*Box-Averaging*) integra todos os pixels contidos na janela projetada $\Omega(u,v)$:

$$T(u,v) = \left\lfloor \frac{1}{|\Omega(u,v)|} \sum_{(x,y)\in\Omega(u,v)} I(x,y) \right\rceil - 128$$

suprimindo componentes acima da frequência de corte $\pi/M$ e garantindo equivalência matemática à interpolação `area`.

---

## 3. Materiais e Métodos

### 3.1 Plataforma de Hardware e Arquitetura do Firmware

O sistema foi implementado na placa **ESP32-S3-DevKitM-1** (SoC Xtensa Dual-Core LX7 a $240\text{ MHz}$ com extensões vetoriais PIE de 128 bits, $512\text{ KB}$ de SRAM interna, $8\text{ MB}$ de Octal PSRAM DDR a $80\text{ MHz}$ e $16\text{ MB}$ de Flash Quad-SPI) (Espressif Systems, 2024). O firmware nativo foi construído em C/C++ sobre **ESP-IDF v5.x / FreeRTOS** via PlatformIO com otimização `-O2`. A memória Flash foi particionada em `factory` ($4\text{ MB}$) para o firmware e `storage` ($10\text{ MB}$, LittleFS) para armazenar o modelo quantizado (`model_mbnet_int8.tflite`, $624\text{ KB}$ no `v08`), os ativos da interface web Vue.js 3 comprimidos em Gzip ($89,1\text{ KB}$) e o registro persistente `/storage/inspections.csv`.

Na etapa de endurecimento de produção, o servidor HTTP/WebSocket (`src/web_server.cpp`) foi blindado contra *race conditions* por meio de despacho assíncrono com cópia em heap (`WsWorkItem` via `httpd_queue_work`), mutex dedicado para o histórico CSV (`s_csv_mutex`), sanitização de caminhos contra *path traversal* (`..` e `\`), autenticação via `CONFIG_SUGARCANE_WS_AUTH_TOKEN`, fila de inferência não bloqueante (timeout de $100\text{ ms}$), credenciais Wi-Fi em NVS com fallback para SoftAP (`Sugarcane-AI-AP`), sincronização SNTP, driver UART2 para GPS NEO-6M (`src/gps_neo6m.cpp`) e monitoramento térmico com alerta acima de $75\,^\circ\text{C}$.

### 3.2 Auditoria Forense MD5 e Treinamento dos Modelos (`v07` → `v08` → `v09`)

A base primária compreende **6.748 imagens** distribuídas em 11 classes fitossanitárias: *Banded Chlorosis*, *Brown Spot*, *BrownRust*, *Dried Leaves*, *Grassy shoot*, *Healthy Leaves*, *Pokkah Boeng*, *Sett Rot*, *Viral Disease*, *Yellow Leaf* e *smut* (Carvão). Ao investigar o colapso da classe *smut* no modelo inicial `v07` ($4,0\%$ de acerto no hardware), calculou-se o hash criptográfico MD5 de 128 bits de todos os 6.748 arquivos. A auditoria revelou **747 duplicatas internas** (vazamento entre treino e validação) e **614 arquivos em colisão cruzada** (306 pares binariamente idênticos rotulados em classes distintas), destacando-se 110 cópias compartilhadas entre *Pokkah Boeng* e *smut* e 30 entre *Viral Disease* e *smut* (44,3\% da classe *smut* contaminada).

Após o expurgo estrito por MD5, restaram **5.389 imagens únicas e puras**, particionadas de forma estratificada. O modelo **`v08`** (MobileNetV2 $\alpha=0,35$ / $160\times 160\times 3$, cabeça dual-pooling `GlobalAveragePooling2D + MaxPool2D(5,5)`, `BatchNormalization` congelado no ajuste fino) foi treinado com `interpolation="area"`, aumentação de dados preservadora de bordas e *Categorical Focal Crossentropy* ($\gamma=2,0$) (Lin et al., 2017) com pesos balanceados ($w_{\text{smut}}=3,50$, $w_{\text{Pokkah}}=2,80$), seguido de quantização inteira completa INT8. Em estudo complementar de ablação multi-escala (`v09`), avaliou-se MobileNetV2 com $\alpha \in \{0,35, 0,50, 0,75\}$, confirmando-se $\alpha=0,35$ como ponto ótimo na fronteira de Pareto para operação contínua no ESP32-S3 devido ao menor consumo de Flash ($\sim 40\%$ da partição) e latência abaixo de $300\text{ ms}$.

### 3.3 Pipeline Óptico On-Chip: Modo 7 (`RGB8888 + BoxAvg + LUT Q16 + IDCT`)

Para eliminar o viés de truncamento do modo legado RGB565 (*Modo 0*) e acelerar a subamostragem em `src/image_processor.cpp`, projetou-se o **Modo 7**:
1. **Escalonamento IDCT no domínio da frequência:** Imagens com menor dimensão $>640\text{ px}$ utilizam `JPEG_SCALE_HALF`, reduzindo blocos $8\times 8$ para $4\times 4$ na descompressão entrópica.
2. **Decodificação nativa em 24 bits (`RGB8888`) e LUTs em SRAM:** Tabelas de mapeamento `s_src_to_dst_x/y` em SRAM interna direcionam cada pixel para uma matriz `BoxAccumulator` compactada em **8 bytes** (`uint16_t r, g, b, count`, totalizando $200\text{ KB}$ na PSRAM para $160\times 160$).
3. **Normalização sem divisão inteira (Q16):** Ao final do quadro, a média e a quantização afim são computadas com tabela de recíprocos pré-calculada $\text{inv\_lut}[c] = \lfloor 65536/c \rfloor$:

$$q_{\text{canal}}(u,v) = \left(\left(\text{soma}_{\text{canal}} \times \text{inv\_lut}[c] + 32768\right) \gg 16\right) - 128$$

substituindo $786.432$ divisões inteiras por multiplicações e deslocamentos de 1 ciclo de clock ($-99,77\%$ de divisões).

### 3.4 Paralelismo Híbrido FreeRTOS em Dois Níveis e Hierarquia de Memória

O firmware (`src/main.cpp`, `src/tflite_classifier.cpp`) desacopla rede, decodificação e inferência em dois níveis:
- **Nível 1 (Macro-Pipeline Inter-Quadros):** O Core 0 (`PRO_CPU`) executa a pilha LwIP (`WIFI_PS_NONE`, `lru_purge_enable`), o servidor HTTP/WebSocket (prioridade 2) e a tarefa `decode_task` (prioridade 5); o Core 1 (`APP_CPU`) executa `inference_task` (prioridade 5). Um *pool* duplo de tensores de entrada ($2 \times 76,8\text{ KB}$) com devolução antecipada após `memcpy` permite decodificar o quadro $N+1$ enquanto o quadro $N$ é inferido.
- **Nível 2 (Fork-Join `esp-nn` + SRAM Interna):** Alocou-se um *scratch buffer* de **$48\text{ KB}$ na SRAM interna** (`s_sram_scratch_buf`, alinhado a 16 bytes) para os kernels SIMD do Core 1 e **$25\text{ KB}$ em SRAM** para o trabalhador auxiliar `esp_nn_worker` no Core 0, além de `CONFIG_NN_SKIP_NUDGE=y` e barramento Octal PSRAM a $80\text{ MHz}$ DDR.

### 3.5 Co-Simulação HIL MAVLink (*Pause-and-Classify*)

A bancada HIL (`scripts/hil_mavlink_simulator.py`) modela um VANT em grade de $5\times 11$ waypoints ($55$ pontos, espaçamento $25\text{ m}\times 18\text{ m}$, $15\text{ m}$ AGL, $5,0\text{ m/s}$) sobre um talhão de referência em Ribeirão Preto/SP, transmitindo telemetria MAVLink v2 via UDP (`14550`) e enviando quadros via WebSocket binário para a placa física ESP32-S3. Em cada ponto amostral, o controlador executa uma parada momentânea (`MAV_CMD_DO_PAUSE_CONTINUE`) de $\approx 500\text{ ms}$ para amortecimento de vibração antes da captura e classificação, gerando ao final arquivos CSV, GeoJSON (RFC 7946) e mapas KDE 2D (`scripts/generate_infestation_heatmaps.py`).

---

## 4. Resultados e Discussão

### 4.1 Fidelidade Radiométrica das 8 Variantes de `JPEGDraw()`

A Figura 2 sintetiza a avaliação das 8 variantes de decodificação sobre o lote limpo de 550 amostras (50 por classe) sob o modelo `v08`, tendo como referência áurea a função `tf.image.resize(method='area')`. O modo legado *Modo 0* (`RGB565 ZeroFill + Overwrite`) apresentou viés DC de $-2,90\text{ LSB}$, MAE de $9,14\text{ LSB}$, RMSE de $13,86\text{ LSB}$ ($\text{PSNR} = 27,05\text{ dB}$) e acurácia de $89,27\%$. Em contraste, o **Modo 7** (`RGB8888 + BoxAvg`) atingiu erro nulo ($\text{Bias DC} = 0,00\text{ LSB}$, $\text{MAE} = 0,00\text{ LSB}$, $\text{RMSE} = 0,00\text{ LSB}$, $\text{PSNR} = \infty$) e a maior acurácia diagnóstica (**$91,09\%$**, $501/550$ acertos em emulação de host; $90,52\%$ na partição inédita `val/` de 1.076 imagens).

### 4.2 Impacto da Auditoria Forense MD5 no Hardware Físico

No hardware físico ESP32-S3, comparando o Teste 1 (`v07` com Modo 0 em 550 amostras brutas) com o Teste 6 (`v08` com Modo 7 em 550 amostras limpas MD5), a acurácia global elevou-se de **$82,55\%$** ($454/550$) para **$89,82\%$** ($494/550$, confiança média de $84,83\%$ no lote limpo). Conforme ilustrado na Figura 3, a classe *smut* saltou de **$4,0\%$** ($2/50$ no `v07` Modo 0) para **$84,0\%$** ($42/50$ no `v08` Modo 7), um ganho de $+80,0\text{ p.p.}$, enquanto *Pokkah Boeng* avançou de $74,0\%$ para **$100,0\%$** ($+26,0\text{ p.p.}$) com eliminação completa das confusões cruzadas entre ambas. Como limitação observada, *Dried Leaves* recuou de $98,0\%$ para $52,0\%$ devido à sobreposição visual com necroses cloróticas de outras patologias quando avaliada sem duplicatas.

### 4.3 Evolução Computacional em Silício (Testes 1 a 8)

A Figura 1 e os dados das planilhas empíricas demonstram a progressão arquitetural no silício físico:
- **Teste 1 (Baseline Single-Core, $N=550$):** Decodificação $814,0 \pm 104,2\text{ ms}$, inferência $626,6 \pm 1,0\text{ ms}$, total no chip $1.440,6 \pm 104,2\text{ ms}$ ($0,63\text{ img/s}$, lote em $871,5\text{ s}$).
- **Teste 2 (Pipeline Dual-Core s/ SRAM, $N=550$):** Embora a vazão de lote tenha subido para $0,96\text{ img/s}$ ($574,9\text{ s}$), a latência individual no chip degradou para $1.809,7 \pm 139,4\text{ ms}$ ($1.032,4\text{ ms}$ dec + $777,4\text{ ms}$ inf) devido à contenção na PSRAM a $40\text{ MHz}$.
- **Teste 5 (SRAM $48\text{ KB}+25\text{ KB}$ + Fork-Join `esp-nn` + IDCT, $N=550$):** A inferência caiu para $336,3 \pm 0,8\text{ ms}$ e a decodificação para $145,2 \pm 45,4\text{ ms}$ ($481,5\text{ ms}$ no chip), porém o *Modem Sleep* do Wi-Fi causou retenções TCP (lote de $65,8\text{ min}$).
- **Teste 6 (PSRAM $80\text{ MHz}$ DDR + `BoxAccumulator` 8 B + `-O2` + `WIFI_PS_NONE`, $N=550$):** A inferência atingiu **$283,4 \pm 0,5\text{ ms}$** ($-63,5\%$ vs. Teste 2) e a decodificação **$102,7 \pm 39,4\text{ ms}$** ($-90,1\%$ vs. Teste 2), totalizando **$386,1 \pm 39,3\text{ ms}$** no chip e vazão de **$1,77\text{ img/s}$** (lote completo em $310,8\text{ s}$, $-64,3\%$ vs. linha de base).
- **Teste 8 (Homologação Fase 2 com SPA Vue 3 + Telemetria 1 Hz, $N=132$):** Sob carga concorrente da interface web e broadcast WebSocket a 1 Hz protegido por `s_ws_mutex`, a inferência manteve-se em **$284,4 \pm 1,0\text{ ms}$** e a decodificação em **$96,3 \pm 29,1\text{ ms}$** ($380,7 \pm 29,2\text{ ms}$ no chip, acurácia de $78,03\%$), confirmando o isolamento de prioridades FreeRTOS.

### 4.4 Stress Test em Larga Escala (9.269 Imagens) e Caracterização de *Domain Shift*

No Teste 7 ($9.269$ imagens executadas continuamente em $5.678,1\text{ s}$ / $94,6\text{ min}$ com **zero falhas de memória ou rede**), a inferência permaneceu invariante em **$283,4 \pm 0,5\text{ ms}$** ($98,2 \pm 29,7\text{ ms}$ de decodificação no conjunto primário; $376,0\text{ ms}$ no chip na média global dos $9.269$ quadros), atestando estabilidade térmica a $240\text{ MHz}$. Na base primária ($N=6.748$ arquivos brutos, incluindo as colisões originais), a acurácia foi de **$82,26\%$** ($5.551/6.748$). Contudo, na base secundária (*Archive* de Daphal & Koli, 2022, $N=2.521$ imagens em 5 classes), a acurácia mapeada nas classes equivalentes caiu para **$3,13\%$** (com $0,00\%$ direto devido à nomenclatura distinta e 518 amostras da classe *RedRot*, ausente no vocabulário de 11 classes), evidenciando severo **Deslocamento de Domínio** (*Domain Shift*) decorrente de câmeras, iluminação e compressão heterogêneas.

### 4.5 Co-Simulação HIL MAVLink e Produtos Cartográficos SIG

Na missão HIL de 55 waypoints ($1.000\text{ m}$ percorridos em $78,2\text{ s}$, taxa de entrega de $100\%$), a máquina de estados *Pause-and-Classify* registrou tempo médio de ciclo por ponto de **$1.130,1 \pm 128,0\text{ ms}$** — composto por $500,6 \pm 0,1\text{ ms}$ de estabilização aerodinâmica, $94,2 \pm 27,5\text{ ms}$ de decodificação, $283,3 \pm 0,5\text{ ms}$ de inferência neural e transmissão JSON/CSV — permanecendo **$38,9\%$ abaixo do teto de projeto de $1.850\text{ ms}$** e projetando cobertura de até $1.320$ pontos por carga de bateria de $25\text{ min}$. As Figuras 4 e 5 apresentam o painel cartográfico 2D da missão e o mapa de calor georreferenciado de focos de Ferrugem Marrom prontos para importação em QGIS via GeoJSON.

---

## 5. Limitações, Trabalhos Futuros e Conclusão

Entre as limitações deste estudo reconhecem-se: (i) a operação em mundo fechado de 11 classes, vulnerável a patologias não treinadas como *RedRot* (OOV); (ii) o colapso de generalização em domínio cruzado ($3,13\%$ no *Archive*); (iii) a queda de sensibilidade em *Dried Leaves* ($52,0\%$) após a remoção de duplicatas; e (iv) a validação aérea realizada em bancada HIL com cinemática simulada e injeção de imagens do conjunto de dados, sem voo real em lavoura. Como trabalhos futuros propõem-se: (a) Adaptação Adversarial de Domínio (DANN) (Ganin et al., 2016) e aumentação fotométrica (CLAHE / *Color Jittering*); (b) inclusão da 12ª classe (*RedRot*) e detecção fora de distribuição (OOD); e (c) ensaios de voo em campo com sensor de obturador global.

Conclui-se que o co-design entre auditoria criptográfica de dados, pré-processamento radiométrico sem *aliasing* (Modo 7) e paralelismo híbrido em SRAM interna torna viável o diagnóstico fitossanitário em tempo real de 11 classes em microcontrolador ESP32-S3 de baixo custo, com latência determinística ($376\text{--}386\text{ ms}$ no chip) e integração nativa a fluxos SIG agrícolas.
