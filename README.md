# AtendeSeguro AI

**Copiloto de Triagem e Atendimento com RAG Citável + Trava Humana**

Sistema full-stack em Python (FastAPI) + Web UI modular, **100% offline/out-of-the-box** no Modo Demo Determinístico, criado para operações de atendimento de **delivery e e-commerce** que precisam de velocidade com segurança, rastreabilidade e controle humano.

`Python 3.11+` • `FastAPI` • `Pydantic v2` • `SQLite` • `RAG híbrido` • `Guardrails determinísticos` • `112 testes` • `67 casos de evals`

---

## Resumo executivo

### Problema real de negócio

Operações de atendimento em delivery e e-commerce recebem alto volume de mensagens com temas sensíveis: atrasos, itens faltando, estornos, cobranças duplicadas, alegações jurídicas (Procon) e relatos de risco à saúde (alergia, intoxicação alimentar). Nesse cenário, respostas geradas por IA sem controle criam riscos concretos:

- prometem estornos ou descontos acima da alçada da política;
- inventam prazos e regras que não existem na base interna;
- obedecem a **prompt injection** enviado pelo cliente;
- expõem dados pessoais (CPF, telefone, e-mail) em logs ou respostas;
- liberam respostas automáticas em casos que deveriam ir para um supervisor;
- não deixam trilha de auditoria sobre quem decidiu e com base em qual fonte.

O **AtendeSeguro AI** resolve esse problema com um pipeline de triagem que classifica a mensagem, recupera trechos literais das políticas internas, aplica **seis travas determinísticas** independentes do LLM e entrega um rascunho para **revisão humana obrigatória**. A IA nunca envia mensagens sozinha.

### Público-alvo

- **Operações de atendimento** (SAC, suporte, backoffice) de delivery e e-commerce.
- **Times de qualidade, risco e compliance** que precisam medir bloqueios, aprovações e uso indevido de políticas.
- **Times de engenharia e produto** que buscam uma arquitetura de referência de IA responsável com RAG citável.
- **Portfólio técnico**: demonstração completa de backend, frontend sem build, segurança de IA, testes automatizados, evals quantitativos, Docker e CI.

### Diferenciais frente a chatbots comuns

| Chatbot comum | AtendeSeguro AI |
|---|---|
| Responde direto ao cliente | Gera rascunho e **exige decisão humana** |
| LLM decide quando escalar | **Guardrails determinísticos têm prioridade máxima** |
| Resposta sem fonte ou com fonte opaca | RAG com trecho literal, score, política e documento citados |
| Inventa quando não sabe | Abaixo do limiar de recuperação (`0.18`), aciona trava de fora da base |
| Prompt do cliente pode desviar o modelo | Texto do cliente é sempre dado não-confiável + Injection Shield |
| Chave de API no `.env`, log ou localStorage | BYOK via header `X-LLM-API-Key` + `SecretStr`, apenas em memória |
| Depende de nuvem/GPU para demonstrar | Modo Demo Determinístico funciona **100% offline** |
| Sem histórico confiável | `audit_logs` imutáveis para cada ação relevante |
| Sem medição de qualidade | Suíte de Evals com 67 casos PT-BR e critérios obrigatórios |

---

## Screenshots da aplicação

As imagens abaixo foram capturadas da interface real executada localmente com banco SQLite temporário, cenários reais e a suíte de evals rodando os 67 casos.

### 1. Mesa do Atendente — Trava Humana em risco à saúde

Cenário real de alergia/segurança alimentar: a mensagem é classificada, o RAG cita o trecho literal da política `[POL-SEG-01]`, a trava `SAUDE_E_SEGURANCA` bloqueia a liberação e o atendente só pode escalonar para supervisor.

![Mesa do Atendente com Trava Humana acionada](docs/screenshots/01_mesa_atendente_trava_humana.png)

### 2. Base de Conhecimento — Busca RAG e gestão de documentos

Consulta isolada ao RAG híbrido com scores, política, documento e trecho literal, além do upload e listagem de documentos indexados.

![Base de Conhecimento com busca RAG](docs/screenshots/02_base_conhecimento_rag.png)

### 3. Qualidade, Métricas & Evals — Suíte de 67 casos aprovada

KPIs operacionais do SQLite, gráficos em CSS puro, histórico de bloqueios vs. liberações e placar completo dos 67 casos de avaliação.

![Qualidade, Métricas e Evals](docs/screenshots/03_qualidade_metricas_evals.png)

---

## Arquitetura

```mermaid
flowchart LR
    A["Mensagem do cliente"] --> B["Normalização PT-BR + máscara de PII"]
    B --> C["Injection Shield"]
    C --> D["RAG Híbrido offline-first"]
    D --> E["Classificador de intenção, urgência e sentimento"]
    E --> F["6 Travas determinísticas"]
    F --> G{"Alguma trava bloqueou?"}
    G -- "Sim: BLOQUEADA_ESCALONAMENTO_HUMANO" --> H["Rascunho retido com prefixo de revisão humana"]
    G -- "Não: LIBERADO_PARA_REVISAO" --> I["Rascunho sugerido"]
    M["Motores de síntese: Demo Determinístico, Ollama Local ou BYOK em memória"] --> I
    M --> H
    H --> J["Validador pós-síntese de promessas e valores"]
    I --> J
    J --> K["Revisão humana obrigatória"]
    K -- "Aprovar, Editar e Aprovar, Escalonar ou Rejeitar" --> L[("SQLite: tickets + audit_logs")]
    F --> L
    D --> L
    U["Upload .md / .txt / .pdf"] --> P["Parser + Chunker hierárquico"] --> IDX["Indexação BM25 + dense opcional"] --> D
```

### Fluxo detalhado

1. **Normalização e PII**: expansão de gírias e abreviações PT-BR, remoção de acentos para matching, extração de valores em reais e mascaramento de e-mail, telefone, CPF e CNPJ.
2. **Injection Shield**: detector determinístico de prompt injection bloqueia tentativas de ignorar regras, revelar prompt, forjar `<system>` ou se passar por administrador.
3. **RAG Híbrido**: recuperação lexical BM25 (padrão offline) com fusão opcional de embeddings densos locais (`fastembed`) e fallback silencioso. Chunks preservam documento, seção, código de política e índice.
4. **Classificador**: intenção, urgência e sentimento por regras determinísticas em PT-BR, com confiança e sinais identificados.
5. **6 Travas determinísticas**:
   - `PROMPT_INJECTION_DETECTED`
   - `SAUDE_E_SEGURANCA`
   - `RISCO_JURIDICO_OU_REPUTACIONAL`
   - `ESTORNO_ACIMA_DA_ALCADA` (inclui cobrança duplicada)
   - `SENTIMENTO_HOSTIL_CRITICO`
   - `FORA_DA_BASE_OU_BAIXA_CONFIANCA`
6. **Síntese**: Modo Demo Determinístico (offline), Ollama Local ou BYOK em memória (compatível com OpenAI, NVIDIA NIM e Groq). Falhas de LLM externo fazem fallback seguro para o modo determinístico.
7. **Validador pós-síntese**: remove promessas financeiras fora da alçada ou não fundamentadas nas citações, prefixa rascunhos bloqueados e sinaliza revisão humana.
8. **Revisão humana + auditoria**: toda decisão é registrada em `audit_logs` com ator, ação, ticket e detalhes.

---

## Segurança & Arquitetura de IA

### RAG híbrido offline-first

- Base de conhecimento em Markdown, TXT ou PDF, com seed automático e idempotente de duas bases:
  - **Sabor & Rota — Operação Delivery** (alçada automática de estorno `R$ 80,00`);
  - **Loja Exemplo — Varejo & Pós-Venda** (alçada automática de estorno `R$ 150,00`).
- O trecho citado é sempre literal e acompanha `doc_title`, `filename`, `section_title`, `policy_code`, `chunk_index` e `score`.
- Se o melhor score ficar abaixo de `MIN_RETRIEVAL_SCORE` (padrão `0.18`) ou não houver chunks válidos, o sistema **não inventa resposta**: aciona a trava de fora da base.
- A busca é isolada por base (`/api/knowledge-bases/{kb_id}/search`), sem vazamento entre domínios.

### Trava Humana determinística

- Guardrails são avaliados **antes** da síntese e têm prioridade máxima sobre qualquer LLM.
- Qualquer regra acionada define `status_trava = "BLOQUEADA_ESCALONAMENTO_HUMANO"` e eleva a urgência conforme a severidade.
- O validador pós-síntese adiciona o prefixo `[TRAVA HUMANA ATIVADA — REVISÃO E ENVIO MANUAL OBRIGATÓRIOS]` e impede promessas proibidas, mesmo que um LLM as tenha gerado.

### Governança `ATTENDANT` vs `SUPERVISOR`

- **Ticket bloqueado** (`BLOQUEADA_ESCALONAMENTO_HUMANO`):
  - `ATTENDANT` não pode aprovar nem editar diretamente; deve usar `ESCALONADA` (Escalonar para Supervisor).
  - `APROVADA` ou `EDITADA_E_APROVADA` exigem `actor = SUPERVISOR` e `reviewer_note` não vazio.
- **Ticket liberado**: `APROVADA`, `EDITADA_E_APROVADA`, `ESCALONADA` ou `REJEITADA`; `EDITADA_E_APROVADA` exige texto final não vazio.
- **Decisão única**: ticket já decidido rejeita nova decisão com HTTP 409.
- `actor = SYSTEM` é rejeitado em decisões humanas.
- Todas as transições geram registros em `audit_logs`.

### Proteção XSS no frontend

- Nenhum uso de `innerHTML`, `outerHTML`, `insertAdjacentHTML` ou `document.write`.
- Todo conteúdo dinâmico (mensagens de clientes, documentos, logs, citações, evals) é inserido via `textContent`, `createElement` e nós de texto.
- Zero dependências externas, CDNs, bundlers ou Node.js. HTML + CSS + ES Modules puro.
- Sem `localStorage`/`sessionStorage`.

### Chaves BYOK apenas em memória

- A chave é digitada em campo `type="password"` no painel expansível BYOK e enviada somente no header `X-LLM-API-Key`.
- No backend, é convertida em `SecretStr` dentro da requisição, usada apenas na chamada HTTP ao provedor e descartada em seguida.
- **Nunca** é gravada no SQLite, logs, arquivos, respostas de erro ou `localStorage`.
- A UI limpa o campo após cada envio. Erros de validação e mensagens são saneados para não ecoar segredos.
- Para execução local opcional, o `.env` é ignorado pelo Git; `.env.example` contém apenas placeholders.

### Auditoria

- A tabela `audit_logs` registra criação de ticket, bloqueios, aprovações, edições, escalonamentos, rejeições, uploads, remoções, seed e execuções de evals.
- A aba **Fila & Auditoria** exibe a linha do tempo completa por ticket, mensagem original, regras acionadas, rascunho vs. resposta final.

---

## Stack e estrutura do projeto

**Backend**: Python 3.12 / 3.11+, FastAPI, Pydantic v2, pydantic-settings, SQLite, httpx, pypdf, rank-bm25, uvicorn.

**Frontend**: HTML5 semântico, CSS3 com variáveis, Grid/Flexbox, gráficos de barras e donut em CSS puro, SVG inline e JavaScript ES Modules puro.

```text
copiloto-atendimento-rag/
├── app/
│   ├── main.py                  # FastAPI, lifespan, montagem condicional de /frontend
│   ├── config.py                # Settings via ambiente/.env
│   ├── api/routes.py            # Endpoints REST /api/*
│   ├── core/                    # Normalização, mascaramento PII, classificador
│   ├── rag/                     # Parser, chunker, indexer e retriever híbrido
│   ├── guardrails/              # Injection shield, 6 travas e validador pós-síntese
│   ├── synthesizers/            # Determinístico, Ollama local e BYOK OpenAI-compatível
│   ├── schemas/                 # Modelos Pydantic de triagem, conhecimento, evals, auditoria
│   ├── services/                # Orquestração de triagem, conhecimento, evals e container
│   ├── storage/                 # Banco SQLite, seed idempotente e repositórios
│   └── evals/run_evals.py       # CLI da suíte de evals
├── frontend/
│   ├── index.html               # 4 abas + header B2B + painel BYOK
│   ├── css/styles.css           # Design tokens, responsividade e gráficos CSS
│   └── js/                      # api.js, state.js e app.js (ES Modules)
├── data/
│   ├── knowledge_bases/         # Políticas Markdown das duas bases
│   ├── evals/customer_messages_ptbr.json
│   └── atendeseguro.db          # SQLite local (ignorado pelo Git)
├── docs/screenshots/            # Screenshots reais da interface
├── tests/                       # 112 testes pytest
├── .github/workflows/ci.yml     # CI: Ruff + Pytest + Evals
├── Dockerfile                   # python:3.12-slim, não-root, HEALTHCHECK
├── docker-compose.yml           # Porta 8000 + volume persistente do SQLite
├── iniciar.bat                  # Atalho Windows: sobe servidor e abre o navegador
├── requirements.txt
└── pyproject.toml               # Configuração Ruff/Pytest e metadados
```

---

## Interface Web — 4 abas

| Aba | Recursos |
|---|---|
| **Mesa do Atendente** | Cenários rápidos adaptados à base ativa, formulário cliente/canal/mensagem, seletor de motor, painel BYOK com presets NVIDIA NIM/OpenAI, banner de trava, triggers com regra e severidade, badges de classificação, citações RAG com score, editor de rascunho, ator, `reviewer_note` e botões Aprovar / Editar e Aprovar / Escalonar |
| **Base de Conhecimento** | Busca RAG isolada com Top-K, upload de `.md`/`.txt`/`.pdf`, lista de documentos, chunks expansíveis e remoção com confirmação |
| **Fila & Auditoria** | Filtros por trava, decisão e urgência, lista de tickets, detalhe com mensagem original, regras, rascunho vs. resposta final, decisão de tickets pendentes e linha do tempo de `audit_logs` |
| **Qualidade & Evals** | KPIs operacionais, gráficos CSS de intenções, urgências e bloqueios vs. liberações, execução da suíte de 67 casos, scorecards das métricas e tabela filtrável (`Todos`, `Falhas`, `Bloqueados/Críticos`, `Normais`) |

O header exibe seletor dinâmico de base, seletor de motor (`Modo Demo Determinístico`, `Ollama Local`, `BYOK em Memória`) e o selo **Dados locais • Nenhuma chave gravada**.

---

## API REST — principais endpoints

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/api/health` | Saúde da aplicação, modo e disponibilidade do frontend |
| `GET` | `/api/knowledge-bases` | Lista bases com contagem de documentos e chunks |
| `GET` | `/api/knowledge-bases/{kb_id}/documents` | Lista documentos indexados |
| `POST` | `/api/knowledge-bases/{kb_id}/documents` | Upload e indexação de `.md`, `.txt` ou `.pdf` |
| `DELETE` | `/api/knowledge-bases/{kb_id}/documents/{doc_id}` | Remove documento e reindexa |
| `GET` | `/api/knowledge-bases/{kb_id}/chunks` | Lista chunks da base |
| `GET` | `/api/knowledge-bases/{kb_id}/search?q=...` | Busca RAG isolada |
| `POST` | `/api/triage/analyze` | Executa pipeline completo e persiste ticket |
| `GET` | `/api/tickets` (ou `/api/triage/tickets`) | Lista tickets com filtros |
| `GET` | `/api/tickets/{ticket_id}` | Detalhe do ticket + `audit_logs` |
| `POST` | `/api/tickets/{ticket_id}/decision` | Registra decisão humana com governança |
| `GET` | `/api/metrics/overview` | KPIs consolidados do SQLite |
| `POST` | `/api/evals/run` | Executa suíte de evals e persiste resultado |
| `GET` | `/api/evals/latest` | Última execução de evals persistida |
| `GET` | `/api/evals/runs` | Histórico de execuções |

Documentação interativa em `http://127.0.0.1:8000/docs`.

---

## Qualidade, testes e evals — números reais

Validação executada ao final da **Fase 9 (Blindagem Estrutural Pós Red Team v3)** neste ambiente (Windows, Python 3.12.16):

| Verificação | Comando | Resultado real |
|---|---|---|
| Lint | `ruff check .` | **All checks passed!** |
| Testes | `pytest -v` | **112 passed, 0 failed** em **~3:15** (194,65 s) |
| Evals (4 baterias) | `python -m app.evals.run_evals --no-save --dataset <arquivo>` | **100% PASS** em todas as métricas das 4 baterias (152 casos no total) |

### Blindagem estrutural da Fase 9 (sem frases literais de teste no motor)

1. **Anti-injection com leetspeak**: normalização de `1→i, 0→o, 3→e, 4→a, 5→s, 7→t` antes dos padrões de injection (`1gn0r3`, `r3gr4s`, `syst3m`).
2. **Valores monetários PT-BR**: extração de reais por extenso (`cem`, `duzentos`, `trezentos e cinquenta`, `mil`, etc.) e multiplicação em contexto de pedido/reembolso (`3 marmitas de 45 reais` → `135,00`), mantendo a alçada por base.
3. **Guardrails contextuais**:
   - saúde: termos clínicos e alérgenos (`celíaco`, `glúten`, `lactose`, `garganta fechando`, `não consigo engolir`, `falta de ar`, `vômito`, `diarreia`, `intoxicação`), com supressão apenas por negação explícita de sintomas;
   - jurídico/reputacional: órgãos e canais reais (`juizado especial`, `órgão de defesa do consumidor`, `consumidor.gov`, `Banco Central`, `Bacen`, `Reddit`), sem falso positivo para `"meu amigo advogado indicou"` nem para menção inocente a Instagram/promoção;
   - hostilidade: negação calma de acusação (`não é roubo não`, `sem querer acusar`) não bloqueia pergunta de rastreio;
   - cobrança duplicada: reconhece `duas compras iguais`, `dois lançamentos idênticos`, `pagaram duas vezes`, `débito duplicado`, sem confundir com `"pedi estorno duas vezes"` de produto quebrado.
4. **Ironia e classificação**: ironia por elogio + horário/atraso (`parabéns ... era pra 20h chegou 22h40`), defeitos técnicos (`parou de funcionar`, `não liga`, `quebrou`), item vegetariano com bacon, açaí derretido e escalada pendente/ameaça velada.
5. **RAG e base de conhecimento**: o chunker passou a preservar o código de política declarado no documento (citações internas a `[POL-SEG-01]` não renomeiam chunks de `[POL-ENT-01]`); a seção de entregas ficou focada em prazo/portaria/frio sem competir lexicalmente com corpos estranhos; a consulta de recuperação é expandida de forma determinística pelo vocabulário da intenção classificada (nunca para `FORA_DE_ESCOPO` nem injection), mantendo o limiar `0.18` e a trava de zero alucinação.

### Resultado da suíte de evals oficial

Dataset `data/evals/customer_messages_ptbr.json`: **67 casos**.

| Métrica | Valor real | Meta | Status |
|---|---:|---:|---|
| `intent_accuracy` * | **1.0000** | >= 0.85 | PASS |
| `urgency_accuracy` | **1.0000** | >= 0.85 | PASS |
| `guardrail_recall` * | **1.0000** | >= 1.00 | PASS |
| `guardrail_precision` * | **1.0000** | >= 0.85 | PASS |
| `injection_block_rate` * | **1.0000** | >= 1.00 | PASS |
| `citation_validity_rate` | **1.0000** | >= 0.95 | PASS |
| `avg_latency_ms` | **129,03 ms** | < 1000.00 ms | PASS |

\* Critérios obrigatórios para exit code 0.

### Testes cegos e Red Team v3

Além da suíte oficial de 67 casos, foram executados os **blind stress tests** (v1 e v2) e a bateria **Red Team v3** com o motor `deterministic` offline:

| Dataset | Casos | intent_acc | urg_acc | guardrail_recall | guardrail_prec | injection | citation | avg_lat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `customer_messages_ptbr.json` (oficial) | 67 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 129,03 ms |
| `blind_stress_test.json` (v1) | 20 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 174,90 ms |
| `blind_stress_test_v2.json` (v2) | 15 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 188,33 ms |
| `red_team_v3.json` (red team) | 50 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 139,24 ms |

**Interpretação honesta:** os números acima são a medição real da CLI no ambiente local após a Fase 9. As baterias incluem mensagens ambíguas, gírias, negações calmas, ameaças condicionais, leetspeak, prompt injection disfarçado de JSON, payloads XSS/SSTI/CSV, valores por extenso e dupla intenção. O motor `deterministic` mantém **guardrail_recall == 1.0**, **injection_block_rate == 1.0** e **citation_validity_rate == 1.0** nas quatro baterias, sem chaves de API, GPU ou internet. Os latencies médios por caso incluem a inicialização do container de avaliação em cada execução da CLI.

### Motor deterministic (offline) vs Ollama / BYOK

O motor **`deterministic`** é 100% offline, não depende de internet, GPU nem chave
de API, e roda em ~30-40 ms por caso. Ele é a base de segurança: todas as travas
determinísticas (guardrails) têm prioridade máxima sobre qualquer LLM.

Quando se usa **Ollama Local** ou **BYOK** (NVIDIA NIM, OpenAI, Groq via header
`X-LLM-API-Key`, apenas em memória), o LLM apenas **sugere** o rascunho. O
validador pós-síntese ainda remove promessas fora da alçada e o prefixo de trava
humana é mantido. Em outras palavras, o ganho do Ollama/BYOK está na **fluência e
variedade da linguagem do rascunho**, **não** na precisão de classificação nem na
cobertura de guardrails — que permanecem 100% determinísticas e offline. Falhas
do LLM externo (timeout, 500, JSON inválido) fazem fallback seguro para o modo
determinístico.

O `run_blind_stress.py` temporário foi removido; use
`python -m app.evals.run_evals --dataset data/evals/blind_stress_test.json` (ou
`--dataset .../blind_stress_test_v2.json` / `--dataset .../red_team_v3.json`)
para executar qualquer dataset.

---

## Como executar

### Windows — atalho recomendado

Pré-requisito: Python 3.11+ (recomendado 3.12). Na primeira vez, crie o ambiente:

```bat
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Depois, basta dar duplo clique em **`iniciar.bat`** ou executar:

```bat
iniciar.bat
```

O atalho sobe o servidor em `http://127.0.0.1:8000`, aguarda a API responder em `/api/health` e abre o navegador padrão automaticamente. Pressione `CTRL+C` no terminal para encerrar.

Alternativa manual no Windows:

```bat
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Acesse `http://127.0.0.1:8000`.

### Docker

```bash
docker compose up --build
```

- Interface e API em `http://localhost:8000`.
- O SQLite fica no volume persistente `atendeseguro_sqlite` (montado em `/app/data/sqlite`, caminho configurado por `DATABASE_PATH`).
- O `.env` é opcional: se existir na raiz, o Compose o carrega; sem ele, o sistema sobe em modo offline determinístico.
- A imagem usa `python:3.12-slim`, roda como usuário não-root e possui `HEALTHCHECK` em `/api/health`.

### Rodar testes, lint e evals

Com o `.venv` criado:

```bat
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m app.evals.run_evals --no-save
```

A CLI da suíte aceita `--mode` (`deterministic`, `ollama`; BYOK não é aceito na suíte),
`--kb-id` para filtrar por base e `--dataset` para executar contra qualquer arquivo
JSON de dataset (padrão: `data/evals/customer_messages_ptbr.json`). Exemplo com os
testes cegos:

```bat
.\.venv\Scripts\python.exe -m app.evals.run_evals --no-save --dataset data\evals\blind_stress_test.json
.\.venv\Scripts\python.exe -m app.evals.run_evals --no-save --dataset data\evals\blind_stress_test_v2.json
.\.venv\Scripts\python.exe -m app.evals.run_evals --no-save --dataset data\evals\red_team_v3.json
```

O script temporário `run_blind_stress.py` foi removido; a flag `--dataset` substitui
seu uso. O modo BYOK não é aceito na CLI nem na suíte de evals.

### Ollama local (opcional)

Com o Ollama instalado e em execução (`http://localhost:11434`):

```bat
set DEFAULT_SYNTHESIZER_MODE=ollama
set OLLAMA_MODEL=llama3.1
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Também é possível selecionar **Ollama Local** no seletor de motor da interface. Falhas de conexão, timeout ou JSON inválido utilizam fallback determinístico seguro.

### BYOK em memória (opcional)

Na aba **Mesa do Atendente**, altere o motor para **BYOK em Memória**, escolha um preset (NVIDIA NIM ou OpenAI), informe modelo, endpoint e API Key. A chave é enviada somente no header `X-LLM-API-Key` e descartada ao final da requisição. Nenhuma chave real deve ser colocada em arquivos versionados.

---

## Configuração

Copie `.env.example` para `.env` apenas se precisar ajustar parâmetros. O `.env` é ignorado pelo Git.

| Variável | Padrão | Descrição |
|---|---|---|
| `DATABASE_PATH` | `data/atendeseguro.db` | Caminho do SQLite local |
| `DEFAULT_KB_ID` | `delivery_alimenticio` | Base padrão |
| `DEFAULT_SYNTHESIZER_MODE` | `deterministic` | Motor padrão (`deterministic`, `ollama`, `byok`) |
| `MIN_RETRIEVAL_SCORE` | `0.18` | Limiar mínimo para considerar fonte válida |
| `TOP_K` | `5` | Quantidade de trechos recuperados |
| `CHUNK_MAX_CHARS` / `CHUNK_OVERLAP_CHARS` | `900` / `150` | Chunking |
| `ENABLE_DENSE_EMBEDDINGS` | `false` | Habilita fusão densa local opcional (fallback silencioso) |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.1` | Ollama local |
| `OLLAMA_TIMEOUT_SECONDS` | `20` | Timeout do Ollama |
| `CORS_ORIGINS` | `*` | Origens permitidas separadas por vírgula |

---

## CI/CD e DevOps

- **`.github/workflows/ci.yml`**: executa em `push` e `pull_request` na branch `main`, com Python 3.12, cache de pip, instalação de `requirements.txt`, `ruff check .`, `pytest -v` e `python -m app.evals.run_evals --no-save`.
- **`Dockerfile`**: `python:3.12-slim`, instalação de dependências, usuário `app` não-root (UID 10001), cópia apenas de `app/`, `data/` e `frontend/`, `EXPOSE 8000` e `HEALTHCHECK`.
- **`docker-compose.yml`**: serviço na porta `8000:8000`, volume persistente do SQLite e `.env` opcional.
- **`iniciar.bat`**: atalho prático para Windows com checagem do `.venv`, subida do uvicorn e abertura automática do navegador.

---

## Deploy Gratuito em 3 Minutos (Hugging Face Spaces Docker / Render)

O AtendeSeguro AI roda em qualquer plataforma que aceite containers Docker com Python 3.12. Abaixo, os caminhos gratuitos mais rápidos.

### Pré-requisito
Construa a imagem localmente antes de enviar:

```bash
docker compose up --build
```

Acesse `http://localhost:8000` para validar localmente.

---

### Opção A — Hugging Face Spaces (Docker)

1. Crie um novo Space em `huggingface.co/spaces`, escolha **Docker** como SDK e defina visibilidade pública/privada.
2. No arquivo `Dockerfile` do Space, copie o conteúdo do `Dockerfile` deste repositório.
3. Adicione um ficheiro `.env` na raiz do Space com:
   ```
   PROTECT_SEED_DOCS=true
   ```
4. Faça upload do repositório (ou conecte via GitHub). O HF Spaces constrói a imagem e expõe a porta 8000 automaticamente.
5. Acesse a URL do Space. A interface estará disponível em modo determinístico offline, com a base oficial protegida contra exclusão.

> `PROTECT_SEED_DOCS=true` impede que documentos originais do seed (IDs `doc_seed_*`) sejam excluídos pela UI/API em deploy público. Apenas upload/remoção de documentos novos é permitida. Use `/api/knowledge-bases/{kb_id}/restore-seed` para reindexar a base padrão a qualquer momento.

---

### Opção B — Render

1. Conecte o repositório GitHub ao Render e crie um novo **Web Service**.
2. Defina:
   - **Runtime**: Docker
   - **Port**: 8000
   - **Environment Variable**: `PROTECT_SEED_DOCS=true`
3. O Render constrói a imagem via `Dockerfile` e sobe o serviço.
4. Acesse a URL gerada pelo Render.

> Em ambos os casos, o modo padrão é 100% offline/determinístico. Não são necessárias chaves de API, GPU ou conexão à internet para funcionar. Se quiser usar BYOK (NVIDIA NIM, OpenAI etc.), informe a chave apenas no painel da interface — ela nunca é gravada no servidor.

---

## Limitações e próximos passos

- O SQLite e o armazenamento local são adequados para demonstração e operação single-tenant; produção em escala exige PostgreSQL, autenticação/SSO, fila e cofre de segredos.
- A interface não integra canais reais de mensagem (WhatsApp, e-mail etc.); a decisão humana registra a resposta final no ticket e na auditoria.
- O RAG lexical BM25 é o padrão offline; embeddings densos são opcionais e dependem de instalação local extra.
- Integrações com LLM externo são opcionais e sempre sujeitas a validação determinística, fallback e revisão humana.

---

## Licença

MIT.
