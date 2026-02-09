# Projeto Sementes — Pipeline de imagens + Classificação (end-to-end)

Este repositório contém uma **pipeline completa** para transformar imagens “grandes” (scans/fotos em raio-X contendo várias sementes) em um **dataset de sementes recortadas** e, em seguida, treinar **classificadores binários** (defeito vs. sem defeito).

A lógica está organizada em **notebooks** (para experimentação/validação) e em **scripts Python** dentro de `projeto_imagens/src/` (para deixar o treino reutilizável e mais “produtizável”).

> **Objetivo final**: a partir de uma imagem de entrada (semente), retornar a probabilidade de “defeito” e a classe (0/1) dada um threshold.

---

## Visão geral do fluxo

A execução foi pensada em **etapas**, cada uma gerando artefatos consumidos pela próxima:

1. **Criar estrutura do projeto**  
   Notebook `01_criacao_diretorios.ipynb` cria as pastas esperadas e arquivos-base.

2. **Pipeline de preparação das imagens**  
   Notebook `03_pipeline_trat_imagem.ipynb`:
   - Remove um “header” (metadados/área fixa do topo);
   - Alinha imagens com ECC (para padronizar posição);
   - Recorta automaticamente **25 sementes por imagem** em um grid;
   - Consolida rótulos em um CSV final `dataset_labels.csv`.

3. **Treino baseline dos classificadores** (comparação de arquiteturas)  
   Notebook `04_classificador.ipynb`:
   - Lê `dataset_labels.csv`;
   - Faz split estratificado treino/teste;
   - Treina modelos (ResNet50, EfficientNetB0, EfficientNetV2B0, ConvNeXt Tiny);
   - Calcula métricas, salva relatórios e modelos;
   - Ranqueia e plota matrizes de confusão.

4. **Tuning / fine-tuning com dataset maior (~16k)**  
   Notebook `05_train_tune_16k.ipynb`:
   - Cria splits maiores (train/val/test);
   - Monta `tf.data` (carregamento eficiente);
   - Faz warmup + fine-tuning;
   - Escolhe *threshold* no conjunto de validação;
   - Salva relatórios e modelos finais e inclui inferência.

---

## Estrutura de diretórios (esperada)

A estrutura (criadas no `01_criacao_diretorios.ipynb`) segue o padrão:

```
projeto_imagens/
  data/
    raw/         # imagens “grandes” originais (com várias sementes por imagem)
    interim/      # imagens após remoção do header
    aligned/      # imagens após alinhamento (ECC)
    processed/    # sementes recortadas (1 imagem = 1 semente)
    labels/       # rótulos “humanos” e dataset_labels.csv
    model_reports/        # relatórios JSON do baseline (notebook 04)
    model_reports_15k/    # relatórios JSON do tuning (notebook 05)
  outputs/
    models/       # modelos baseline (.keras)
    models_15k/   # modelos tuned (.keras)
  src/
    train_resnet50.py
    train_efficientnetb0.py
    train_efficientnetv2b0.py
    train_convnext_tiny.py
```

### Observação importante (paths absolutos)
Algumas células dos notebooks usam caminhos absolutos do tipo:

- `/Users/jegydio/projeto_imagens/...`

Para reprodutibilidade, o recomendado é padronizar para caminhos relativos a partir da raiz do repositório, por exemplo:

- `./projeto_imagens/data/raw`
- `./projeto_imagens/data/interim`
- `./projeto_imagens/data/aligned`
- `./projeto_imagens/data/processed`

No `05_train_tune_16k.ipynb` existe uma estratégia explícita para “normalizar” paths via `to_local_abs()`, criando uma coluna `filepath_abs` em memória (sem reescrever o CSV original).

---

## Requisitos

### Pacotes (principais)
- `python>=3.10` (recomendado)
- `opencv-python` (cv2) — manipulação e alinhamento das imagens
- `numpy`, `pandas`, `matplotlib` — processamento/EDA e plots
- `scikit-learn` — split estratificado e métricas
- `tensorflow` + `keras` — treino dos modelos de deep learning

> Se você estiver em Mac (Apple Silicon), verifique a combinação correta de TensorFlow/Keras compatível com seu sistema.

### Reprodutibilidade
- O split usa `SEED = 42` e `TRAIN_SIZE = 0.70` no baseline.
- Sempre que possível, fixe seed também em TensorFlow (`tf.random.set_seed`) e NumPy.

---

# Notebooks em detalhes

Abaixo, o “porquê” de cada etapa, o que entra, o que sai e como isso se conecta ao próximo notebook.

---

## 01_criacao_diretorios.ipynb — criação da estrutura do projeto

### O que este notebook faz
- Cria a árvore de diretórios dentro de `projeto_imagens/`.
- Cria arquivos base (por exemplo, `README.md`, placeholders etc., dependendo da lista definida no notebook).

### Por que isso existe
Em projetos com pipeline de dados (raw → interim → processed), é comum:
- manter **artefatos intermediários** versionáveis *ou* regeneráveis;
- padronizar caminhos para evitar “cada máquina usa um path diferente”;
- facilitar execução em ordem por qualquer pessoa.

---

## 03_pipeline_trat_imagem.ipynb — pipeline para criação do banco de imagens

Este notebook é o “coração” da construção do dataset.

### Entradas esperadas
- Imagens originais em: `./projeto_imagens/data/raw/`
  - Exemplo usado no notebook: `./projeto_imagens/data/raw/001-A.jpg`
- Um CSV de rótulos “long” em:
  - `./projeto_imagens/data/labels/labels_sementes_long.csv` (no notebook aparece um path absoluto)

### Saídas geradas
1. `./projeto_imagens/data/interim/`  
   imagens com o header removido

2. `./projeto_imagens/data/aligned/`  
   imagens alinhadas (registradas) com base em uma imagem de referência

3. `./projeto_imagens/data/processed/`  
   sementes recortadas (uma imagem por semente)

4. `./projeto_imagens/data/labels/dataset_labels.csv`  
   dataset final com **filepath** + rótulo binário `defeito`

---

### Etapa 1.1 — eliminação do header (crop fixo)

**Ideia**: remover uma região fixa do topo que não contém informação da semente (ex.: cabeçalho do scanner, identificações, bordas, etc.).

- Parâmetro principal: `CROP_TOP_PX = 95`  
- Função: `crop_header_fixed(img, crop_top_px)`

**Por que isso é importante**
- Reduz ruído visual e área inútil;
- Evita “atalhos” (data leakage) caso o header carregue alguma marcação correlacionada com a classe;
- Melhora a estabilidade do alinhamento (etapa 1.2), porque o algoritmo foca no conteúdo relevante.

---

### Etapa 1.2 — alinhamento das imagens (ECC)

**Problema**: mesmo com fotos/scan padronizados, pequenas variações de posição/rotação podem deslocar o grid de sementes.  
Se você recorta em posições fixas, esses deslocamentos geram recortes “tortos” ou pegam partes fora da semente.

**Solução**: usar **ECC (Enhanced Correlation Coefficient)** com OpenCV (`cv2.findTransformECC`) para alinhar cada imagem à referência.

- Referência fixa no notebook:
  - `ref_path = INTERIM_DIR / "001-A.jpg"`
- Movimento usado com prioridade para simplicidade:
  - `motion="translation"` (também há suporte a `affine` no código)

**Por que ECC?**
- É robusto para alinhamento baseado em intensidade;
- Funciona bem quando as imagens têm estrutura semelhante e pequenas transformações (translação/afim);
- Gera uma matriz de warp que pode ser aplicada com `cv2.warpAffine`.

**Resultado esperado**
- Todas as imagens ficam aproximadamente “no mesmo lugar”, permitindo recortes por grid com parâmetros fixos.

---

### Etapa 1.3 — segmentação das sementes (recorte em grid)

Após alinhadas, as imagens são recortadas em um grid de “slots” onde se espera que cada semente esteja.

Parâmetros principais (definidos no notebook):

- `ROWS = 4`
- `COLS = 7`
- `KEEP_SLOTS = 25` (mantém apenas as primeiras 25 posições)
- `CELL_W = 330` e `CELL_H = 560`
- `X0 = 10`, `Y0 = 10` (origem do primeiro slot)
- `STEP_X = 335`, `STEP_Y = 570` (distância entre slots)

#### Como o recorte funciona
Para cada célula (r, c) do grid, calcula-se:
- `x = X0 + c * STEP_X`
- `y = Y0 + r * STEP_Y`
e recorta:
- `img[y:y+CELL_H, x:x+CELL_W]`

Como `ROWS*COLS` pode ser maior que 25 (ex.: 4×7 = 28), o notebook mantém apenas os **25 primeiros slots** (ordem de varredura linha → coluna).

#### Por que um grid fixo?
Porque a forma de aquisição sugere uma disposição regular das sementes (ex.: bandeja, scanner ou layout repetível).  
Com o alinhamento (etapa 1.2), o grid vira uma abordagem:
- simples;
- rápida;
- consistente (desde que os parâmetros estejam bem ajustados).

#### Naming convention das sementes recortadas
As sementes são salvas com um nome que carrega rastreabilidade:

- `{counter:05d}-{seed_idx:02d}-{source_stem}.jpg`

Exemplo (no notebook):
- `00001-01-001-A.jpg`

Isso permite:
- recuperar a imagem “mãe” (`source_stem`);
- recuperar a posição no grid (`seed_idx` 01..25);
- ter um ID global único (`counter`).

---

### Etapa 2 — tratamento dos rótulos e criação do dataset final

O notebook lê um CSV de rótulos no formato “long” (uma linha por semente):

- Colunas esperadas (implícitas pelo merge):
  - `source_image` (ex.: `001-A`)
  - `seed_idx` (01..25)
  - `label` (string com o rótulo original)

Depois:
1. Varre `processed/` e extrai `source_image` e `seed_idx` do nome do arquivo via regex:
   - `^\d{5}-(\d{2})-(.+)\.jpg$`
2. Faz `merge` com o CSV de rótulos
3. Cria a coluna alvo binária `defeito` com a regra:
   - `defeito = 0` se `label` contém **SD**
   - `defeito = 1` caso contrário

> A interpretação natural é: **SD = “sem defeito”**. Se o seu domínio usa outra convenção, ajuste a regra.

Por fim, salva:
- `./projeto_imagens/data/labels/dataset_labels.csv`

Esse é o arquivo “ponto de verdade” para treino: ele liga cada arquivo de imagem ao rótulo.

---

## 04_classificador.ipynb — treino baseline e comparação de arquiteturas

O objetivo aqui é comparar rapidamente arquiteturas e entender qual “família” de modelo faz mais sentido antes do tuning.

### Entradas
- `./projeto_imagens/data/labels/dataset_labels.csv`
- Imagens em `./projeto_imagens/data/processed/`

### Saída
- Modelos `.keras` em `./projeto_imagens/outputs/models/`
- Relatórios JSON em `./projeto_imagens/data/model_reports/`
- Ranking e plots no próprio notebook

---

### 1. Labels e split

O notebook:
1. Carrega o dataset:
   - `df_data_labels = pd.read_csv('./projeto_imagens/data/labels/dataset_labels.csv')`
2. Mede proporção de defeitos (sanity check):
   - `df_data_labels.defeito.mean()`
3. Cria split estratificado treino/teste:
   - `TRAIN_SIZE = 0.70`
   - `SEED = 42`
   - `stratify=df_data_labels["defeito"]`

**Por que estratificar?**  
Para manter a proporção de classes parecida em treino e teste, evitando “sorte/azar” em datasets desbalanceados.

---

### 2. Treino dos modelos

O notebook chama funções de treino implementadas como scripts em `projeto_imagens/src/`:

- `train_resnet50.run_training`
- `train_efficientnetb0.run_training`
- `train_efficientnetv2b0.run_training`
- `train_convnext_tiny.run_training`

Cada função recebe:
- `train_df`, `test_df`
- `threshold` (default `0.5`)

E retorna um dicionário de resultados (o notebook assume que existe, no mínimo):
- `test_predictions: { y_true, y_prob }`

**Por que colocar treino em scripts?**
- Evita duplicação de código entre notebooks;
- Facilita reuso (por exemplo, o notebook 05 importa os mesmos módulos);
- Permite “subir” a mesma lógica para um pipeline mais automático no futuro.

---

### 3. Métricas, relatórios e ranking

O notebook calcula, para cada modelo:
- Matriz de confusão no teste
- ROC AUC, PR AUC
- F1, precision, recall, accuracy
- TP, TN, FP, FN

E então:
- Salva relatórios JSON em `./projeto_imagens/data/model_reports/`
- Cria um dataframe de ranking (melhor → pior) para comparação rápida.

**Por que PR AUC é importante aqui?**  
Em problemas com classe positiva rara, PR AUC costuma ser mais informativa do que ROC AUC, pois foca no trade-off precisão/recall.

---

### 4. Salvando modelos e compatibilidade de load (Keras)

Há uma função de “load universal” no notebook (`load_model_universal`) para lidar com um problema comum:

- Alguns modelos usam `Lambda(preprocess_input)` e, ao salvar, o Keras pode exigir `custom_objects` na hora de carregar.

O loader tenta:
1. `keras.models.load_model(path, compile=False)`
2. se falhar por preprocess_input, aplica um fallback apropriado.

**Por que isso é relevante?**
- Evita que o usuário final “quebre” na etapa de inferência por detalhes de serialização.

---

### 5. Inferência de uma imagem

O notebook inclui teste rápido:

- `model_path = ./projeto_imagens/outputs/models/effnetb0.keras` (exemplo)
- `image_path = ./projeto_imagens/data/processed/00001-01-001-A.jpg`

E roda uma função `predict_one_image(...)` com threshold.

---

## 05_train_tune_15k.ipynb — tuning / warmup + fine-tune (dataset maior)

Este notebook foca em **refinar** (fine-tuning) os melhores modelos com um dataset maior (mencionado como ~15k imagens).

### Entradas
- `./projeto_imagens/data/labels/dataset_labels.csv` (base)
- imagens em `./projeto_imagens/data/processed/`

### Saídas
- CSVs de split:
  - `train_df_15k.csv`
  - `val_df_15k.csv`
  - `test_df_15k.csv`
- Relatórios:
  - `./projeto_imagens/data/model_reports_15k/`
- Modelos:
  - `./projeto_imagens/outputs/models_15k/`

---

### 1. Carregar dados e criar splits

O notebook:
- Lê `dataset_labels.csv`
- Cria splits e salva CSVs com colunas essenciais:
  - `filepath`, `source_image`, `seed_idx`, `label`, `defeito`

**Por que salvar splits em CSV?**
- Reuso: qualquer pessoa consegue treinar exatamente o mesmo split sem reexecutar a lógica;
- Auditabilidade: fica fácil comparar runs e entender o que mudou;
- Compatibilidade: scripts e notebooks podem ler os mesmos CSVs.

---

### 2. tf.data (pipeline eficiente)

Parâmetros principais:
- `IMG_SIZE = (224, 224)`
- `BATCH_SIZE = 32`

O `tf.data` é usado para:
- Ler arquivos JPEG a partir dos paths;
- Decodificar + redimensionar;
- Alimentar a GPU/CPU com prefetch/cache quando aplicável.

**Por que tf.data?**
- Melhor performance e paralelismo que loops Python;
- Padroniza a entrada do modelo;
- Facilita aumento de escala (16k, 100k, etc.).

---

### 3. Escolha dos modelos para tuning

Há uma lista (ajustável) no notebook:

```python
TUNE_MODELS = ["resnet50", "effnetb0", "effnetv2b0", "convnext_tiny"]  # ajuste aqui para seus top2
```

O comentário indica que a intenção é escolher **apenas os 2 melhores** do baseline (notebook 04) e tunar esses dois.

O notebook registra as funções `build_model` via:

- `from projeto_imagens.src import ...`
- `MODEL_REGISTRY = { "resnet50": train_resnet50.build_model, ... }`

---

### 4. Métricas e seleção de threshold por F1

O notebook:
- Coleta probabilidades no conjunto de validação;
- Varre thresholds de 0.01 a 0.99 em `THRESH_STEPS = 400`;
- Escolhe o threshold que maximiza F1.

**Por que escolher threshold?**  
Em classificação binária com saída probabilística, `0.5` raramente é o melhor ponto.  
A escolha ideal depende do custo de FP/FN e do desbalanceamento.

---

### 5. Warmup + fine-tuning

A estratégia de treino é dividida em duas fases:

1. **warmup** (backbone congelado)
   - epochs: `EPOCHS_WARMUP = 10`
   - LR: `LR_WARMUP = 1e-3`
   - objetivo: treinar apenas o “topo” (cabeça) do modelo com estabilidade

2. **fine-tune** (backbone descongelado parcial/total)
   - epochs: `EPOCHS_FINETUNE = 20`
   - LR: `LR_FINETUNE = 1e-5`
   - objetivo: ajustar features internas ao domínio das sementes

Callbacks importantes:
- `ModelCheckpoint` (monitorando `val_pr_auc`)
- `EarlyStopping` (patience)
- `ReduceLROnPlateau` (reduz LR quando estagna)

**Por que monitorar PR AUC?**
- Novamente, é uma métrica forte quando a classe positiva é rara;
- Foca no equilíbrio precisão/recall.

---

### 6. Relatórios, ranking e inferência

Ao final, para cada modelo:
- Salva JSON de métricas e matriz de confusão
- Salva o `.keras` “best checkpoint”
- Ranqueia os modelos em um dataframe
- Permite inferência de uma imagem (mesmo estilo do notebook 04)

---

# Como rodar (passo a passo)

## 1) Preparar ambiente
Exemplo (conda):

```bash
conda create -n sementes python=3.10 -y
conda activate sementes
pip install -U pip
pip install numpy pandas matplotlib scikit-learn opencv-python tensorflow keras
```

> Ajuste `tensorflow` para sua plataforma (CPU/GPU/Mac).

## 2) Preencher dados
- Coloque as imagens “grandes” em `./projeto_imagens/data/raw/`
- Garanta que o CSV `labels_sementes_long.csv` está em `./projeto_imagens/data/labels/`

## 3) Executar na ordem
1. `01_criacao_diretorios.ipynb`
2. `03_pipeline_trat_imagem.ipynb`
3. `04_classificador.ipynb`
4. `05_train_tune_16k.ipynb`

---

# Checagens rápidas (sanity checks)

Antes de treinar, vale conferir:

- **quantidade de sementes** em `processed/`  
  Deve ser aproximadamente: `num_imagens * 25` (descontando falhas/slots vazios).

- **distribuição da classe**:
  - `df_data_labels.defeito.mean()` (no notebook 04)

- **arquivos faltando** (paths quebrados):
  - no notebook 05 há um check de `Path.exists()` para `filepath_abs`.

---

# Troubleshooting (problemas comuns)

### 1) Paths absolutos quebram em outras máquinas
**Sintoma**: `FileNotFoundError` em `/Users/jegydio/...`  
**Correção**: troque para paths relativos (`./projeto_imagens/...`) ou use a lógica `to_local_abs()`.

### 2) Alinhamento falha em algumas imagens (ECC não converge)
**Sintoma**: exceções no `findTransformECC` ou imagens alinhadas com artefatos.  
**Ações**:
- Verifique se o header foi removido corretamente;
- Aumente `max_iters`;
- Teste `motion="translation"` antes de `affine`;
- Valide se a imagem de referência (`001-A`) é “bem formada” e representativa.

### 3) Recortes desalinhados (sementes cortadas)
**Sintoma**: sementes ficam fora do crop ou muito próximas das bordas.  
**Ações**:
- ajuste `X0`, `Y0`, `STEP_X`, `STEP_Y`, `CELL_W`, `CELL_H`;
- Reexecute apenas a etapa 1.3 após realinhar as imagens.

### 4) Erro ao carregar modelos com preprocess_input
**Sintoma**: `Could not locate function 'preprocess_input'`  
**Correção**: use o loader “universal” (`load_model_universal`) incluído nos notebooks.

### 5) Falta de memória (GPU/CPU)
**Sintoma**: OOM durante treino.  
**Ações**:
- reduzir `BATCH_SIZE` (ex.: 16 → 8);
- reduzir `IMG_SIZE` (se possível);
- congelar mais camadas no fine-tuning;
- garantir que `prefetch` e `cache` estão bem configurados.

---

# Próximos passos (sugestões)

- **Validação cruzada por “source_image”**: evitar vazamento se múltiplas sementes da mesma imagem forem para treino e teste.
- **Augmentations específicas**: iluminação, contraste, ruído, pequenos shifts/rotations.
- **Calibração de probabilidade**: quando o score for usado como risco, calibrar pode ajudar.
- **Export de inferência**: criar um script/serviço que carrega o `.keras` e faz batch inference.

---

## Autoria
© 2026 Jones Egydio. Todos os direitos reservados.
