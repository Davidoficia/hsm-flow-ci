# HSM-Flow — Arquitetura Generativa Neuro-Esparsa para CPU

> **Objetivo central:** fugir de redes neurais tradicionais pesadas (densas, dependentes de GPU, que tocam 100% dos pesos na inferência e exigem milhões/bilhões de exemplos) e construir uma arquitetura **leve em CPU, eficiente em poucos dados, guiada por prompt, atualizável online e escalável para bilhões de parâmetros via memória esparsa quantizada (`INT8`/`INT4`)**.

---

## 1. Visão Geral do Pipeline Completo

O **HSM-Flow (Hierarchical Sparse-Memory Flow)** separa o que precisa ser **contínuo e compartilhado** do que precisa ser **grande e esparso**, com alinhamento por prompt em tempo de inferência:

```text
Prompt do usuário + Ruído puro z ~ N(0, I)
        │
        ▼
[GuideModel + RewardModel — Alinhamento em ~1,5 ms na CPU]
  • RewardModel avalia alinhamento Prompt ↔ Imagem (escala 0–100)
  • GuideModel puxa o vetor latente z na direção do pedido
    e seleciona o melhor candidato (Best-of-K) ANTES do refinamento
        │
        ▼
[Estágio 0 — Gerador de Esboço Global (z guiado → 32×32 RGB)]
  • Fatores latentes globais via SVD/PCA + temperatura controlada
  • Define céu, horizonte, paleta de cores e layout inéditos
        │
        ▼
[Pirâmide Neuro-Esparsa Multi-Escala: 32 → 64 → 128 → ...]
  Em cada escala s:
  ┌──────────────────────────────────────────────────────────┐
  │ Contexto Halo (8×8 ao redor de cada bloco 4×4)           │
  │  + gradientes locais + contraste (invariante a x, y!)    │
  └──────────────────────────┬───────────────────────────────┘
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
  [Núcleo Contínuo Minúsculo]     [Memória Esparsa INT4/INT8]
   • ~1–7% dos parâmetros          • ~93–99% dos parâmetros
   • Fatores ortogonais aprendidos • Indexada pelos FATORES
     (base PCA/hebbiana)             (não por pixels cegos!)
   • Ativação não-linear:          • M subespaços × 2^bits baldes
     [z, |z|, tanh(z)]             • Aprendizado em 1 passagem:
   • Readout fechado (Ridge)         Bayesian shrinkage (soma/cont.)
             │                               │
             └───────────────┬───────────────┘
                             ▼
                Residual 4×4 + janela Hann suave
                             │
                             ▼
                Imagem final gerada (RGB)
```

---

## 2. Por que cada peça existe

1. **Invariância à posição (sem `(x, y)` fixo):**
   Um mesmo padrão de borda, contraste ou sombra aprendido em um canto da imagem é reutilizado em qualquer lugar — e também em **outros domínios** (ex.: treinado só em retrato e transferido *zero-shot* para relevo, MRI e mapa costeiro).
2. **Núcleo pequeno + memória esparsa grande:**
   - Sozinho, um hash aleatório cego (`v1`) não generaliza entre objetos diferentes.
   - Sozinho, um núcleo contínuo pequeno (`1.908–7.500` params) generaliza bem, mas não tem capacidade para guardar todos os detalhes de múltiplos domínios.
   - Juntos (`v4`), o núcleo aprende os **fatores reutilizáveis** e a memória esparsa guarda o **resíduo específico** de cada padrão, permitindo **curva de escala monotônica**.
3. **Quantização `INT4` empacotada (2 valores por byte):**
   Cada balde guarda valores inteiros em `[-7, 7]` empacotados em `uint8` com escala `FP16` por balde. Na prática, isso reduziu a tabela em **4,9× a 6,5×** com perda de PSNR entre `0,000` e `0,004 dB` — e muitas vezes deixou a inferência **mais rápida** por caber melhor no cache L2/L3 da CPU.
4. **Estágio 0 (Ruído → Esboço Global):**
   Para gerar imagens **do zero** (e não apenas melhorar uma base pronta), o modelo aprende um espaço latente global compacto sobre o corpus e sorteia combinações inéditas `z ~ N(0, I) * temperatura`, alimentando a pirâmide refinadora.
5. **`RewardModel` + `GuideModel` (alinhamento ao prompt na inferência):**
   - O **`RewardModel`** compara a imagem gerada com o pedido em texto (*regiões de céu/horizonte/água, brilho, contraste e posição no espaço latente `z`*) e emite uma nota de **0 a 100**.
   - O **`GuideModel`** puxa `z` na direção do protótipo do prompt e seleciona o melhor entre `K=6` candidatos ruidosos (`Best-of-6`), garantindo obediência ao pedido com custo extra mínimo (**`1,39–1,68 ms`** na CPU).

---

## 3. Como escalar para bilhões de parâmetros na CPU

Diferente de um Transformer/Diffusion denso (que precisa ler quase todos os pesos da RAM a cada passo), o fluxo de pesos do HSM-Flow mantém o custo de memória por patch **constante**:

- **Acesso $\mathcal{O}(M)$:** para $M=8$ subespaços e vetores de `64 bytes` (`INT8`), cada patch lê apenas `8 × 64 = 512 bytes` — independente de a tabela ter 1 milhão ou 10 bilhões de parâmetros.
- **`mmap` em disco/RAM:** tabelas bilionárias ficam mapeadas no sistema de arquivos sem travar o startup; apenas as páginas quentes sobem para a RAM.
- **Execução *scale-major*:** finalizar todos os patches da escala `32→64` antes de tocar nas páginas da escala `64→128` mantém o *working set* dentro do cache.
- **Curva espacial Z-order (Morton):** percorrer patches vizinhos em ordem Morton melhora localidade de páginas/TLB quando o modelo ultrapassa a RAM física.

---

## 4. Módulos opcionais já validados

- **`Filter Guide` + Learning Online (`v2`):** filtra rapidamente exemplos relevantes por assinatura compacta (24 floats + tags) e permite inserir exemplos inéditos em tempo de inferência (`3,53 ms`, zero retreino).
- **RLAF em forma fechada — Bradley-Terry (`v2`):** compara pares `(A, B)` e atualiza diretamente os log-pesos de políticas/exemplares via `Δ log w = ± η · σ(log w_win − log w_lose)`, sem PPO nem instabilidade de gradiente.

---

## 5. Resumo honesto de todos os benchmarks reais (VM CPU: 2 vCPUs Intel Xeon 6985P-C, 8 GB RAM)

| Versão / Experimento | Dados reais testados | Principal resultado medido |
| :--- | :--- | :--- |
| **`v1` SimHash Cego** | Grace Hopper, Jacksboro DEM, MRI | Quantização `INT4` sem perda de PSNR (`20,13 → 20,14 dB`, **6,5× menor** no RGB). Modo *Crisp* aumentou nitidez **8,7×**. |
| **Escalonamento `INT8`** | Benchmark esparso `1M → 200M` params | **200× mais parâmetros**, apenas **4× mais latência** (`0,55 → 2,19 µs/patch`), **4,88 MB tocados constantes**, `456k patches/s`. |
| **`v2` Filter Guide + RLAF** | Corpus real + ícone inédito online | Inserção online: `3,53 ms`; filtro: `0,016 ms`; 20 rodadas RLAF: `964 ms` (encontrou política #1 do oráculo `P5`). |
| **`v3` Neuro-Esparso (*zero-shot*)** | Treinado só em 75% de Grace Hopper | Superou bicúbico e `v1` nos **4 domínios** (incluindo 3 **100% inéditos**: DEM `+0,56 dB`, MRI `+0,43 dB`, Topobathy `+0,22 dB`). Núcleo: só `1.908` params (`0,388 s` treino). |
| **`v4` Halo `8×8` + Multi-Domínio** | 5 domínios reais (*held-out* 25%) | Escala monotônica `0 → 6 → 8 → 10 bits`: PSNR `24,73` (bic.) → `25,24` → `25,25` → `25,26` → **`25,27 dB`**. `INT4`: `0,328 MB` (`4,9×` menor e **mais rápido** que `FP32`). |
| **`v5` Multi-Step Flow (`T=1..8`)** | 5 domínios reais (*held-out* 25%) | Nitidez subiu (`HF 0,033 → 0,066`), mas PSNR caiu por *exposure bias* (`25,12 → 24,92 dB`) e latência multiplicou linearmente (`814 → 6.463 ms`). **Conclusão:** manter a pirâmide `v4`. |
| **Gerador do Ruído (20 paisagens)** | 20 paisagens geradas (Nano Banana) | Treino total **`6,71 s`**, geração do zero **`237 ms/img` (`4,2 img/s`)**, memória `INT4`: **`0,117 MB`**. Criou paisagens inéditas coerentes (distância RMSE `0,12–0,18`), ainda com aparência suave/impressionista devido ao corpus pequeno (`N=20`). |
| **`RewardModel` + `GuideModel`** | 20 paisagens rotuladas + 4 prompts | Alinhamento em **`1,39–1,68 ms/prompt`**, elevando a nota de contexto de `24,5–70,1` para **`88,9–91,5 / 100`** em todos os 4 prompts. |

### Detalhe do benchmark `RewardModel` + `GuideModel`

| Prompt | Sem Guia | Com Guia + Reward | Ganho | Latência da guiagem |
| :--- | :---: | :---: | :---: | :---: |
| `"por do sol vermelho no lago"` | 70,1 | **91,5** | +21,4 | 1,68 ms |
| `"noite escura com aurora verde e neve"` | 27,2 | **90,4** | **+63,2** | 1,44 ms |
| `"montanha com neve inverno azul branco"` | 46,6 | **88,9** | +42,3 | 1,40 ms |
| `"deserto dunas dourado quente"` | 24,5 | **90,8** | **+66,3** | 1,39 ms |

---

## 6. Limitações atuais e próximos passos recomendados

### O que ainda falta para nitidez e vocabulário de nível *Diffusion*
1. **Volume de dados homogêneos:** com apenas 20 paisagens muito distintas, o esboço linear mistura estilos e suaviza nuvens/árvores. Testar com **200–2.000+ imagens do mesmo tema** gera o maior salto imediato.
2. **Trocar o `RewardModel` de palavras-chave por um codificador leve:** no protótipo de 20 imagens, o `RewardModel` usa tags manuais. Em escala real, basta plugar um codificador texto-imagem pequeno quantizado em CPU (ex.: `CLIP`/`SigLIP` leve) mantendo o mesmo `GuideModel` + refinador `INT4`.
3. **Afiar bordas sem *exposure bias*:** adicionar um segundo passo de correção *on-policy* (treinado sobre a saída real do primeiro passo) ou seleção de textura *Crisp* condicionada à borda dos vizinhos.

### Backlog arquivado (para ensinar ao modelo depois)
- **Sistema de Layers / Z-order aprendido:** o próprio modelo decidir o que vai no fundo (ex.: plantas/terreno) e o que vai na frente (ex.: rosto humano).
- **Sistema de Junção / Composição multi-elemento:** aprender a combinar e iluminar múltiplos objetos sem colagem manual.

---

## 7. Como usar o script `hsm_flow_generator.py` no seu PC

### Requisitos
```bash
pip install numpy pillow
```

### Treinar com uma pasta de imagens suas
```bash
python3 hsm_flow_generator.py train \
  --data_dir ./minhas_paisagens \
  --out_model ./modelo_hsm_int4.npz \
  --size 128 \
  --bits 8 \
  --latent_dim 24 \
  --flip
```

### Gerar imagens novas do ruído puro
```bash
python3 hsm_flow_generator.py generate \
  --model ./modelo_hsm_int4.npz \
  --out_dir ./geradas \
  --count 12 \
  --temp 0.90 \
  --seed 42
```

### Testar direto a partir de uma imagem em grade (ex.: 4×5 = 20 imagens)
```bash
python3 hsm_flow_generator.py train-grid \
  --grid_image ./grade_20.jpg \
  --rows 4 --cols 5 \
  --out_model ./modelo_grade.npz \
  --size 128
```
