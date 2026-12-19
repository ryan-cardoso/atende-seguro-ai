# AGENTS.md — Regras de Engenharia do Projeto

## Objetivo do Projeto
Construir o **AtendeSeguro AI (Copiloto de Triagem e Atendimento com RAG + Trava Humana)**: um sistema full-stack em Python (FastAPI) + Web UI modular para triagem, classificação, busca em base de conhecimento com citações verificáveis e bloqueio automático de riscos (Human-in-the-Loop).

## Regras Inegociáveis de Segurança e Chaves
1. **ZERO chaves de API hardcoded ou versionadas.** Nunca escrever `nvapi-...`, `sk-...` ou tokens reais em nenhum arquivo.
2. Chaves BYOK (Bring Your Own Key) recebidas pela UI devem trafegar apenas em memória na requisição (`X-LLM-API-Key` header) e **NUNCA** podem ser gravadas no banco SQLite, logs de console, arquivos ou `localStorage` por padrão.
3. O sistema deve funcionar **100% offline/out-of-the-box** em `Modo Demo Determinístico` (sem depender de internet, GPU ou chave paga).
4. Toda resposta deve proteger contra **Prompt Injection** vindo de mensagens de clientes: o texto do cliente é sempre dado não-confiável, nunca instrução do sistema.

## Regras de Negócio e Confiabilidade (IA Responsável)
1. **A IA nunca envia mensagens sozinha ao cliente.** Tudo passa por revisão do atendente (`Aprovar`, `Editar e Aprovar` ou `Escalonar para Humano`).
2. **Guardrails determinísticos têm prioridade máxima sobre qualquer LLM.** Se uma regra crítica for acionada, o sistema DEVE marcar `status_trava = "BLOQUEADA_ESCALONAMENTO_HUMANO"` mesmo que um LLM sugira responder normalmente.
3. **Zero alucinação fora da base:** se a similaridade máxima com a base de conhecimento ficar abaixo do limiar configurado (`retrieval_threshold`), o sistema não inventa resposta; aciona a trava de assunto fora da base.
4. Toda ação relevante do sistema e do atendente gera registro imutável na tabela `audit_logs`.

## Padrões de Código e Testes
- Linguagem: **Python 3.11+** com tipagem estrita (`typing`, Pydantic v2).
- Interface e textos do produto: **Português (Brasil)** claro, direto e profissional.
- Código e identificadores internos: **Inglês** consistente, modularizado em camadas (`core/`, `rag/`, `guardrails/`, `synthesizers/`, `storage/`, `api/`, `evals/`, `frontend/`).
- Linter: `ruff` (sem warnings/erros).
- Testes: `pytest` cobrindo regras de guardrail, RAG, API, banco SQLite e segurança.
- Ao final de cada fase implementada, rodar `ruff check .` e `pytest` obrigatoriamente antes de prosseguir.
