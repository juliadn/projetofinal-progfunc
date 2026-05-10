# Portfolio Optimizer — Dow Jones 30

Projeto 2 da disciplina de **Programação Funcional** (Insper, 2026-1).  
Professor: Fábio Ayres.

Aluna: Julia Diniz do Nascimento Zanini

---

## Contexto

Um portfolio manager quer descobrir qual é a melhor carteira de ações do índice Dow Jones 30, maximizando o **Sharpe Ratio**, métrica que mede retorno ajustado ao risco.

Como não existe fórmula fechada para os pesos ótimos com todas as restrições do problema, a solução é **força bruta**: sortear milhões de carteiras aleatórias e ficar com a melhor.

---

## Formulação do Problema

Uma carteira é um vetor de pesos `w` com as seguintes restrições:

| Restrição | Descrição |
|---|---|
| `wᵢ ≥ 0` | Long-only (sem posições vendidas) |
| `wᵢ ≤ 0.20` | Concentração máxima de 20% por ativo |
| `∑wᵢ = 1` | Pesos somam 100% |

### Métricas calculadas para cada carteira

**Retorno anualizado:**
```
μ = mean(R · w) × 252
```

**Volatilidade anualizada:**
```
σ = sqrt(wᵀ · C · w) × sqrt(252)
```

**Sharpe Ratio** (taxa livre de risco ignorada para fins de comparação):
```
SR = μ / σ
```

Onde `R` é a matriz de retornos diários (dias × ativos), `w` é o vetor de pesos e `C` é a matriz de covariância dos retornos.

---

## Escopo das Combinações

O requisito é para carteiras com **25 ou mais ativos** dos 30 disponíveis:

| Tamanho da carteira | Combinações |
|---|---|
| C(30, 25) | 142.506 |
| C(30, 26) | 27.405 |
| C(30, 27) | 4.060 |
| C(30, 28) | 435 |
| C(30, 29) | 30 |
| C(30, 30) | 1 |
| **Total** | **174.437** |

Para cada combinação: **1.000.000 de carteiras aleatórias sorteadas**.

---

## Programação Funcional

### Funções puras

As seguintes funções são puras — mesma entrada → mesma saída, sem efeitos colaterais:

| Função | Arquivo | Descrição |
|---|---|---|
| `annualized_return(w, μ)` | `portfolio.py` | Retorno anualizado da carteira |
| `annualized_volatility(w, C)` | `portfolio.py` | Volatilidade anualizada |
| `sharpe_ratio(w, μ, C)` | `portfolio.py` | Sharpe Ratio da carteira |
| `best_in_batch(W, μ, C)` | `portfolio.py` | Melhor carteira num batch vectorizado |
| `simulate_combination(args)` | `simulate.py` | Avalia 1M carteiras para uma combinação |

### Paralelismo

O pipeline de otimização é naturalmente um **map-reduce**:

```
combinações |> map(simulate_combination) |> reduce(max por sharpe)
```

- **`multiprocessing.Pool`** distribui as 174.437 combinações entre os processos
- Cada processo avalia uma combinação de forma completamente independente
- Ausência de estado compartilhado entre processos — sem locks, sem condições de corrida
- Dados de retorno são enviados uma única vez via `initializer`, não por chamada

---

## Estrutura do Projeto

```
portfolio-optimizer/
├── src/
│   ├── data.py          # Download via yfinance, fallback para CSV
│   ├── portfolio.py     # Funções puras: Sharpe, retorno, volatilidade
│   ├── simulate.py      # Simulação paralela com multiprocessing.Pool
│   └── main.py          # Entrypoint: CLI, orquestração, backtest, benchmark
├── results/
│   ├── best_partial.json          # Melhor resultado parcial (gerado em runtime)
│   ├── best_portfolio.json        # Resultado final
│   ├── best_portfolio_with_backtest.json  # Resultado com backtest Q1 2025
│   └── benchmark.json             # Comparação serial vs paralelo
├── dow30_returns.csv    # Retornos H2 2025 (fallback local)
├── requirements.txt
└── README.md
```

### Descrição dos módulos

**`src/portfolio.py` — núcleo funcional puro**

Contém exclusivamente funções puras: recebem dados, calculam e retornam um valor. Não fazem I/O, não modificam estado, não têm efeitos colaterais. São as funções que o enunciado exige que sejam puras, pois são chamadas dentro do pipeline paralelo.

**`src/simulate.py` — simulação paralela**

Contém `simulate_combination`, a função worker paralelizada. É pura no sentido funcional: dado o mesmo `(combo, n_simulations, seed)`, sempre retorna o mesmo resultado, sem efeitos colaterais. A matriz de retornos é enviada uma única vez a cada processo via `initializer` (read-only), evitando serialização repetida. O pipeline segue o padrão map-reduce:
```
combinações |> map(simulate_combination) |> reduce(max por sharpe)
```

**`src/data.py` — fronteira com o mundo externo**

Responsável pelo I/O de dados: busca retornos via `yfinance` (H2 2025 e Q1 2025) com fallback para o CSV local. É intencionalmente impuro — em programação funcional, o I/O é isolado na borda do sistema para que o núcleo de cálculo permaneça puro.

**`src/main.py` — orquestração**

Entrypoint que conecta todas as peças: carrega dados, executa a otimização paralela, salva checkpoints, roda o backtest e o benchmark. Também é impuro por necessidade (salva arquivos, imprime progresso), mas delega todo o cálculo para as funções puras dos outros módulos.

---

## Instalação

**Requisitos:** Python 3.11+

```bash
# Criar e ativar ambiente virtual
python3 -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Instalar dependências
pip install -r requirements.txt
```

---

## Como Executar

### Execução completa (recomendado)

```bash
# Baixa dados via yfinance e roda todas as 174.437 combinações
python src/main.py
```

### Com dados locais (sem API)

```bash
python src/main.py --use-local-data
```

### Controlar número de workers

```bash
python src/main.py --workers 8
```

### Benchmark: serial vs paralelo

Roda 100 combinações × 5 repetições cada modo e salva `results/benchmark.json`:

```bash
python src/main.py --benchmark
python src/main.py --benchmark --benchmark-combos 200
```

### Pular backtest

```bash
python src/main.py --skip-backtest
```

### Ver progresso de uma execução em andamento

```bash
cat results/best_partial.json
```

---

## Itens Opcionais Implementados

- **Dados via API** (`yfinance`): coleta automática dos retornos do H2 2025 e Q1 2025 (+0.5)
- **Backtest Q1 2025**: avalia a melhor carteira encontrada no período fora da amostra (+0.5)
- **Benchmark serial vs paralelo**: executa 5 vezes cada modo e reporta speedup (+0.5)

---

## Resultados

### Melhor carteira encontrada (H2 2025)

Foram avaliadas **174.437 combinações × 1.000.000 simulações** em **~7,5 horas** (10 workers, MacBook Air M5).

| Métrica | Valor |
|---|---|
| Sharpe Ratio | **4.8515** |
| Retorno anualizado | **39.23%** |
| Volatilidade anualizada | **8.09%** |
| Número de ativos | **25** |

**Ativos selecionados:** AAPL, AXP, BA, CAT, CRM, CSCO, CVX, DIS, GS, HD, HON, IBM, JNJ, KO, MCD, MMM, MRK, MSFT, NKE, NVDA, PG, SHW, TRV, VZ, WMT

**Pesos da carteira:**

| Ativo | Peso |
|---|---|
| WMT | 17.99% |
| JNJ | 17.71% |
| CAT | 11.37% |
| NVDA | 9.96% |
| AAPL | 7.42% |
| KO | 7.26% |
| CVX | 6.20% |
| MRK | 5.10% |
| BA | 2.65% |
| MCD | 2.54% |
| MMM | 2.44% |
| NKE | 1.20% |
| PG | 1.17% |
| IBM | 1.11% |
| GS | 1.05% |
| HON | 1.03% |
| AXP | 0.75% |
| MSFT | 0.66% |
| SHW | 0.65% |
| CRM | 0.61% |
| HD | 0.38% |
| VZ | 0.37% |
| DIS | 0.18% |
| TRV | 0.16% |
| CSCO | 0.03% |

---

### Validação no Q1 2025 (out-of-sample)

A melhor carteira encontrada no H2 2025 foi avaliada no Q1 2025 — período que ela nunca "viu" durante a otimização.

| Métrica | Treinamento (H2 2025) | Backtest (Q1 2025) |
|---|---|---|
| Sharpe Ratio | 4.8515 | -0.0100 |
| Retorno anualizado | 39.23% | -0.13% |
| Volatilidade anualizada | 8.09% | 12.64% |

O resultado negativo no backtest é esperado e revela um fenômeno clássico em otimização de carteiras: **overfitting histórico**. Uma carteira otimizada para maximizar o Sharpe em um período específico tende a capturar padrões que não se repetem. O Q1 2025 foi particularmente adverso para o mercado americano (tensões tarifárias, volatilidade elevada), o que amplifica a queda de desempenho.

---

### Comparação serial vs paralelo

Benchmark executado sobre 100 combinações × 1.000.000 simulações × 5 repetições, em MacBook Air M5 com 10 workers.

| Modo | Tempo médio | Desvio padrão |
|---|---|---|
| Serial (1 processo) | 69.48s | 0.44s |
| Paralelo (10 workers) | 10.59s | 0.12s |
| **Speedup** | **6.56x** | — |

O speedup de 6.56x com 10 workers (eficiência de ~65%) é resultado do overhead inerente ao `multiprocessing`: criação de processos, serialização de dados e sincronização. Para tarefas computacionalmente pesadas como esta (1M simulações por combinação), o ganho real é expressivo.
