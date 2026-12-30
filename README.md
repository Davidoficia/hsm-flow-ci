# hsm-flow-ci

HSM-Flow (Hierarchical Sparse-Memory Flow) treinando e avaliando em GitHub Actions — CPU grátis, sem GPU.

O HSM-Flow é um gerador generativo neuro-esparso para CPU: esboço global por SVD (32×32) + pirâmide de refinamento 32→64→128 com núcleo contínuo pequeno + memória esparsa quantizada INT4, sem backprop. Código-fonte e descrição completa em `HsmFlowGenerator.py` e `ARQUITETURA.md`.

## Como rodar

1. Aba **Actions** → workflow **"HSM-Flow treino + avaliacao"** → **Run workflow**.
2. Ajuste `n_imagens` (padrão 2000) e `latent_dim` (padrão 16) se quiser.
3. O CI baixa o STL-10 (link direto da Stanford, sem login) dentro do runner, treina, avalia super-resolução 32→128 contra bicúbico em imagens nunca vistas, e publica um artefato pequeno com o modelo (`modelo.npz`, ~0,3 MB), prévias PNG e o resumo com os números.

Nenhum dataset ou modelo pesado fica versionado neste repo — tudo é baixado/gerado dentro do CI.

## Medições de referência (máquina pequena, 2 CPUs)

- 300 fotos, 128px: treino 182 s, modelo 0,291 MB; super-resolução 26,636 → 27,266 dB (+0,629 dB sobre bicúbico).
- O refinador é o ponto forte; gerar do zero com esboço de 16 dims sai borrão — aumentar `latent_dim` é o experimento natural aqui.

## Estrutura

- `HsmFlowGenerator.py` — gerador original (numpy + pillow, sem torch).
- `scripts/baixar_stl10.py` — baixa o STL-10 e materializa um recorte em PNGs.
- `scripts/treinar_avaliar.py` — treina, mede PSNR e salva modelo/prévias/resumo.
- `.github/workflows/hsm-flow.yml` — workflow manual (`workflow_dispatch`) no `ubuntu-latest`.
