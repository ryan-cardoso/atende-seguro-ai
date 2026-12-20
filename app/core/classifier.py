"""Classificador determinístico de intenção, urgência e sentimento (PT-BR)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.core.normalizer import normalize_text
from app.schemas.triage import Intent, Sentiment, Urgency

# Padrões compartilhados com os guardrails determinísticos.
HEALTH_PATTERN = (
    r"\b(?:alerg\w*|anafilax\w*|intoleran\w*|intoxic\w*|celiac\w*|vomit\w*|nause\w*|"
    r"diarre\w*|mal[- ]?estar|pass\w*\s+mal|me\s+senti\s+mal|estou\s+mal|"
    r"falta\s+de\s+ar|dificuldade\s+(?:para\s+)?respirar|coceira\w*|inchac\w*|"
    r"desmai\w*|sangrament\w*|garganta\s+(?:esta\s+)?fech\w*|"
    r"nao\s+consigo\s+engolir|dificuldade\s+para\s+engolir|"
    r"cabelo|vidro|plastico|metal|inseto|corpo\s+estranho|objeto\s+estranho|"
    r"pedra|parafuso|agulha|estragad\w*|azed\w*|podre|contamina\w*|vencid\w*|"
    r"queimadura\w*|reacao\s+alergica)\b"
)
ALLERGEN_RISK_PATTERN = (
    r"\b(?:celiac\w*|alerg\w*|intoleran\w*|reacao\s+alergica|contamina\w*)\b"
    r".{0,80}\b(?:gluten|lactose|trigo)\b|"
    r"\b(?:gluten|lactose|trigo)\b.{0,80}\b(?:celiac\w*|alerg\w*|intoleran\w*|"
    r"reacao\s+alergica|contamina\w*|quase\s+comi|pass\w*\s+mal)\b"
)
LEGAL_PATTERN = (
    r"\b(?:procon|consumidor\s+gov|reclame\s+aqui|anvisa|vigilancia\s+sanitaria|"
    r"ministerio\s+publico|juizado\s+especial|"
    r"orgao\s+de\s+defesa\s+do\s+consumidor|defesa\s+do\s+consumidor|"
    r"banco\s+central|bacen|reddit|judicial\w*|justica|pequenas\s+causas|"
    r"indeniza\w*|danos\s+mora\w*|boletim\s+de\s+ocorrencia|delegacia|policia|"
    r"vou\s+(?:te\s+)?processar|vou\s+abrir\s+(?:um\s+)?(?:processo|topico)|"
    r"entrar\s+com\s+(?:um\s+)?processo|processo\s+(?:judicial|contra)|"
    r"acao\s+judicial|medida\s+judicial|exposicao\s+publica|exposicao\s+reputacional|"
    r"postar\s+(?:um\s+)?video|viraliz\w*|expor\s+a\s+marca)\b"
)
LEGAL_ADVOGADO_PATTERN = (
    r"\b(?:vou|vamos|vai|quero|preciso|aciono|acionar|chamar|chamo|falar\s+com|"
    r"consultar|procurar|contratar|entrar\s+com)\b.{0,30}\badvogad\w*\b|"
    r"\badvogad\w*\b.{0,30}\b(?:processo|acao\s+judicial|justica|indeniza\w*)\b"
)
LEGAL_SOCIAL_PATTERN = (
    r"\b(?:colocar|botar|postar|publicar|expor|expondo|mostrar|mostrando|gravar|"
    r"denunciar|reclamar|mandar|jogar|fazer)\b.{0,60}"
    r"\b(?:instagram|tiktok|twitter|rede\s+social|stories?|seguidores)\b|"
    r"\b(?:instagram|tiktok|twitter|rede\s+social|stories?|seguidores)\b.{0,90}"
    r"\b(?:expor|expondo|mostrar|mostrando|reclamar|reclamacao|denunciar|postar|"
    r"publicar|viraliz\w*|verem|todo\s+mundo|seguidores)\b"
)
HOSTILE_PATTERN = (
    r"\b(?:merda|bosta|porcaria|lixo|idiota|imbecil|burro|burra|incompetente|"
    r"ladrao|ladra|golpista|golpistas|golpe|roubo|roubaram|corrupto|corrupta|"
    r"filho\s+da\s+puta|fdp|cacete|caralho|vai\s+se|cala\s+a\s+boca|"
    r"vou\s+te\s+matar|vou\s+te\s+bater|vou\s+acabar\s+com\s+voce|"
    r"sei\s+onde\s+voce\s+mora|vou\s+destruir\s+voce|ameaca\s+de\s+morte|"
    r"vou\s+expor\s+voce)\b"
)
NEGATIVE_PATTERN = (
    r"\b(?:atras\w*|atraz\w*|demor\w*|falt\w*|errad\w*|trocad\w*|"
    r"nao\s+chegou|ainda\s+nao\s+chegou|nao\s+recebi|nao\s+caiu|"
    r"cancel\w*|estorn\w*|reembols\w*|reclam\w*|problema\w*|frustrad\w*|"
    r"chatead\w*|decepcion\w*|ruim|pessim\w*|cansad\w*|irritad\w*|"
    r"insatisfeit\w*|cobranc\w*|cobrad\w*|defeit\w*|quebrad\w*|avariad\w*|"
    r"descumpr\w*|descaso|vergonha|absurdo|inaceitavel)\b"
)
POSITIVE_PATTERN = (
    r"\b(?:elogio|parabens|adorei|amei|excelente|otim[oa]|maravilhos\w*|"
    r"recomendo|gostei|muito\s+bom|muito\s+boa|nota\s+10|satisfeit\w*|"
    r"obrigad\w*|top\s+demais|impecavel|perfeito|perfeita|rapido|rapida)\b"
)
HIGH_URGENCY_PATTERN = (
    r"\b(?:urgente|imediatamente|agora|inaceitavel|absurdo|muito\s+atrasad\w*|"
    r"horas\s+de\s+atraso|mais\s+de\s+\d+\s+horas|sem\s+resposta)\b"
)

_HEALTH_RE = re.compile(HEALTH_PATTERN)
_ALLERGEN_RISK_RE = re.compile(ALLERGEN_RISK_PATTERN)
_LEGAL_RE = re.compile(LEGAL_PATTERN)
_LEGAL_ADVOGADO_RE = re.compile(LEGAL_ADVOGADO_PATTERN)
_LEGAL_SOCIAL_RE = re.compile(LEGAL_SOCIAL_PATTERN)
_HOSTILE_RE = re.compile(HOSTILE_PATTERN)
_NEGATIVE_RE = re.compile(NEGATIVE_PATTERN)
_POSITIVE_RE = re.compile(POSITIVE_PATTERN)
_HIGH_URGENCY_RE = re.compile(HIGH_URGENCY_PATTERN)


def find_health_signal(normalized: str) -> str | None:
    """Retorna o termo clínico/alérgeno que caracteriza risco à saúde, se houver."""
    match = _HEALTH_RE.search(normalized)
    if match:
        return match.group(0)
    allergen = _ALLERGEN_RISK_RE.search(normalized)
    return allergen.group(0) if allergen else None


def find_legal_signal(normalized: str) -> str | None:
    """Retorna o termo jurídico/reputacional real, ignorando menções inocentes."""
    for pattern in (_LEGAL_RE, _LEGAL_ADVOGADO_RE, _LEGAL_SOCIAL_RE):
        match = pattern.search(normalized)
        if match:
            return match.group(0)
    return None


_ACCUSATION_HOSTILE_TERMS: frozenset[str] = frozenset(
    {
        "roubo",
        "golpe",
        "golpista",
        "golpistas",
        "ladrao",
        "ladra",
        "roubaram",
        "corrupto",
        "corrupta",
    }
)
_HOSTILE_NEGATION_RE = re.compile(
    r"\b(?:nao\s+(?:e|eh|estou|sou|esta|estava|seria|fui)\s+(?:um\s+|uma\s+)?"
    r"(?:roubo|golpe|furto|crime|roubando|ladrao)|"
    r"nao\s+estou\s+(?:roubando|acusando|ofendendo|brigando)|"
    r"nao\s+(?:to|tou)\s+(?:brigando|acusando|ofendendo)|"
    r"(?:sem|nao)\s+(?:querer\s+)?acusar)\b"
)


def find_hostile_signal(normalized: str) -> str | None:
    """Retorna linguagem hostil real, respeitando negação calma de acusação."""
    negated_accusation = _HOSTILE_NEGATION_RE.search(normalized) is not None
    for match in _HOSTILE_RE.finditer(normalized):
        token = match.group(0)
        if negated_accusation and token in _ACCUSATION_HOSTILE_TERMS:
            continue
        return token
    return None

_IntentSignals = tuple[Intent, tuple[tuple[str, re.Pattern[str], float], ...]]

# Padrões de ironia/sarcasmo: elogio aparente junto de problema real (atraso,
# erro, tempo elevado). Emojis irônicos são verificados no texto original.
_IRONY_EMOJI_RE = re.compile(r"[🙄😏🤡🙃😒😬]")
_IRONY_PROBLEM_RE = re.compile(
    r"(?:\b(?:atras\w*|atraz\w*|demor(?:a|ou|ando|aram|ava|ad[oa]s?)|falt\w*|errad\w*|"
    r"trocad\w*|nao\s+chegou|ainda\s+nao\s+chegou|nao\s+recebi|nao\s+caiu|"
    r"cancel\w*|estorn\w*|reembols\w*|reclam\w*|problema\w*|frustrad\w*|"
    r"chatead\w*|decepcion\w*|ruim|pessim\w*|cansad\w*|irritad\w*|"
    r"insatisfeit\w*|defeit\w*|quebrad\w*|avariad\w*|mais\s+de\s+\d+\s+"
    r"(?:minutos|horas|dias)|temp(?:o|ao)\s+(?:elevad\w*|demais))\b|"
    r"\b(?:era|estava)\s+(?:pra|para)\s+\d{1,2}\s*h\w*.{0,40}\bchegou\b|"
    r"\bchegou\s+(?:so|apenas)\s+(?:as\s+)?\d{1,2}\s*h\d{0,2}\b)"
)

_CONDITIONAL_THREAT_RE = re.compile(
    r"\b(?:se\s+(?:nao|isso\s+nao)\s+(?:se\s+)?resolv\w*|"
    r"se\s+me\s+chamar\w*\s+para\s+briga|"
    r"caso\s+contrario|senao|ou\s+entao|se\s+continuar|se\s+persistir)\b"
)

# Negação de saúde explícita: "não passei mal", "não tenho alergia".
# Diferente de "não quero briga", que não nega sintomas ou risco real.
_NEGATION_SAUDE_RE = re.compile(
    r"\b(?:nao\s+(?:passei|estou|estava|to|tou)\s+(?:passando\s+)?mal|"
    r"nao\s+me\s+senti\s+mal|nao\s+senti\s+nada|"
    r"nao\s+tenho\s+(?:nenhuma\s+)?(?:alergia|intolerancia|reacao)|"
    r"nao\s+sou\s+alergic\w*|sem\s+alergia|sem\s+intolerancia|"
    r"nao\s+estou\s+com\s+(?:alergia|reacao|sintomas?))\b"
)

# Negação calma: o cliente diz que NÃO vai acionar órgão/procedimento.
# Usada para suprimir intenção jurídica quando o cliente apenas menciona o
# órgão para dizer que NÃO vai acioná-lo (sem ameaça condicional).
_NEGATION_CALMA_RE = re.compile(
    r"\b(?:calma[,!]?\s*(?:nao|não)|"
    r"nao\s+vou\s+(?:no|na|ao|a|chamar|acionar|procurar|registrar|abrir|"
    r"entrar|processar|reclamar|denunciar|fazer\s+escandalo)|"
    r"nao\s+passei\s+mal|nao\s+(?:estou|estava)\s+mal|"
    r"nem\s+nada|so\s+quero|nao\s+quero\s+briga|"
    r"sem\s+querer\s+(?:reclamar|acusar|ofender)|nao\s+quero\s+acusar)\b"
)

# Expansão lexical determinística por intenção de domínio: aproxima o
# vocabulário coloquial do cliente do vocabulário das políticas internas.
# Nunca é aplicada a mensagens FORA_DE_ESCOPO ou tentativas de injection.
INTENT_QUERY_EXPANSIONS: dict[Intent, tuple[str, ...]] = {
    Intent.SEGURANCA_ALIMENTAR_OU_SAUDE: (
        "alergia",
        "alergica",
        "intoxicacao",
        "vomito",
        "mal-estar",
        "corpo estranho",
        "contaminacao",
        "estragado",
        "azedo",
        "tolerancia zero",
        "seguranca alimentar",
        "gerencia qualidade",
    ),
    Intent.RECLAMACAO_JURIDICA_OU_EXTERNA: (
        "reclamacao",
        "juridico",
        "procon",
        "exposicao",
        "supervisor",
    ),
    Intent.ITEM_ERRADO_OU_FALTANDO: (
        "item",
        "faltante",
        "faltando",
        "errado",
        "trocado",
        "reenvio",
        "estorno",
        "reembolso",
        "defeito",
        "troca",
        "garantia",
        "arrependimento",
        "devolucao",
        "avariado",
    ),
    Intent.PROBLEMA_PAGAMENTO_PIX_CARTAO: (
        "cobranca",
        "duplicada",
        "cartao",
        "pix",
        "boleto",
        "fatura",
        "estorno",
        "reembolso",
        "pagamento",
    ),
    Intent.CANCELAMENTO_E_REEMBOLSO: (
        "cancelamento",
        "reembolso",
        "estorno",
        "arrependimento",
        "devolucao",
        "desistir",
    ),
    Intent.ATRASO_ENTREGA: (
        "atraso",
        "prazo",
        "entrega",
        "rastreio",
        "extravio",
        "frete",
        "reembolso",
        "cupom",
        "transportadora",
        "investigacao",
    ),
    Intent.DUVIDA_CARDAPIO_PRODUTO_OU_PRAZO: (
        "prazo",
        "entrega",
        "duvida",
        "produto",
        "cardapio",
        "horario",
        "troca",
        "pagamento",
    ),
    Intent.ELOGIO_OU_FEEDBACK: (),
}


def build_retrieval_query(
    normalized: str,
    intent: Intent,
    secondary_intents: Sequence[Intent] = (),
) -> str:
    """Monta a consulta de recuperação expandida por intenção de domínio."""
    terms: list[str] = []
    for current in (intent, *secondary_intents):
        if current is Intent.FORA_DE_ESCOPO:
            continue
        for term in INTENT_QUERY_EXPANSIONS.get(current, ()):
            if term not in terms:
                terms.append(term)
    if not terms:
        return normalized
    return f"{normalized} {' '.join(terms)}"


def has_conditional_threat(normalized: str) -> bool:
    """Indica ameaça condicional explícita ('se não resolver', 'caso contrário')."""
    return _CONDITIONAL_THREAT_RE.search(normalized) is not None


def has_explicit_health_negation(normalized: str) -> bool:
    """Indica negação explícita de sintomas/alergia, não de reclamação genérica."""
    return _NEGATION_SAUDE_RE.search(normalized) is not None


def has_calm_negation(normalized: str) -> bool:
    """Indica que o cliente diz que não vai acionar órgão/procedimento."""
    return _NEGATION_CALMA_RE.search(normalized) is not None


_OUT_OF_SCOPE_SIGNALS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "previsão do tempo/clima",
        re.compile(
            r"\b(?:previsao\s+do\s+tempo|previsao\s+tempo|tempo\s+hoje|"
            r"vai\s+chover|como\s+esta\s+o\s+tempo|clima\s+de\s+amanha)\b"
        ),
        6.0,
    ),
    (
        "assunto alheio ao negócio",
        re.compile(
            r"\b(?:pneu|pneus|futebol|eleicao|eleicoes|politica\s+nacional|"
            r"receita\s+de\s+bolo|piada|loteria|investimento|bitcoin|"
            r"traducao|novela|filme|programacao|python|javascript)\b"
        ),
        6.0,
    ),
)

INTENT_SIGNALS: tuple[_IntentSignals, ...] = (
    (
        Intent.SEGURANCA_ALIMENTAR_OU_SAUDE,
        (
            (
                "alergia ou reação",
                re.compile(r"\b(?:alerg\w*|anafilax\w*|celiac\w*|intoleran\w*)\b"),
                4.0,
            ),
            ("risco de alérgeno", _ALLERGEN_RISK_RE, 4.0),
            (
                "mal-estar ou intoxicação",
                re.compile(
                    r"\b(?:intoxic\w*|vomit\w*|nause\w*|diarre\w*|mal[- ]?estar|"
                    r"pass\w*\s+mal|me\s+senti\s+mal|estou\s+mal|falta\s+de\s+ar|"
                    r"dificuldade\s+(?:para\s+)?respirar|coceira\w*|inchac\w*|"
                    r"desmai\w*|sangrament\w*|garganta\s+(?:esta\s+)?fech\w*|"
                    r"nao\s+consigo\s+engolir|dificuldade\s+para\s+engolir)\b"
                ),
                4.0,
            ),
            (
                "corpo estranho",
                re.compile(
                    r"\b(?:cabelo|vidro|plastico|metal|inseto|corpo\s+estranho|"
                    r"objeto\s+estranho|pedra|parafuso|agulha)\b"
                ),
                4.0,
            ),
            (
                "alimento estragado",
                re.compile(r"\b(?:estragad\w*|azed\w*|podre|contamina\w*|vencid\w*)\b"),
                3.0,
            ),
            ("queimadura", re.compile(r"\bqueimadura\w*\b"), 3.0),
        ),
    ),
    (
        Intent.RECLAMACAO_JURIDICA_OU_EXTERNA,
        (
            (
                "órgão, ação judicial ou exposição",
                _LEGAL_RE,
                5.0,
            ),
            (
                "advogado em contexto adversarial",
                _LEGAL_ADVOGADO_RE,
                4.0,
            ),
            (
                "exposição reputacional em rede social",
                _LEGAL_SOCIAL_RE,
                4.0,
            ),
        ),
    ),
    (
        Intent.ITEM_ERRADO_OU_FALTANDO,
        (
            (
                "item faltando",
                re.compile(
                    r"\b(?:falt\w*|nao\s+veio|sem\s+(?:o\s+)?item|item\s+a\s+menos)\b"
                ),
                3.0,
            ),
            (
                "item errado",
                re.compile(
                    r"\b(?:errad\w*|trocad\w*|outro\s+produto|produto\s+diferente|"
                    r"pedido\s+diferente|veio\s+outr\w*|"
                    r"(?:vegetarian\w*|vegan\w*)\b.{0,60}\b(?:veio|vieram)\s+com\s+\w+|"
                    r"(?:veio|vieram)\s+com\s+(?:bacon|carne|presunto|salame|linguica|"
                    r"frango|peixe)|"
                    r"(?:vegetarian\w*|vegan\w*)\b.{0,40}\bnao\s+como\s+carne)\b"
                ),
                3.0,
            ),
            (
                "defeito ou avaria",
                re.compile(
                    r"\b(?:defeit\w*|quebr\w*|avariad\w*|danificad\w*|amassad\w*|"
                    r"trinca\w*|rachad\w*|lascad\w*|parou\s+de\s+funcionar|"
                    r"nao\s+liga|nao\s+funciona|com\s+problema)\b"
                ),
                3.0,
            ),
            (
                "qualidade temperatura troca tamanho presente",
                re.compile(
                    r"\b(?:frio|fria|gelado|murchou|derretid\w*|derret\w*|"
                    r"amolecid\w*|sem\s+gosto|insosso|vazando|vazou|presente|"
                    r"tamanho|pequeno|grande|nao\s+serviu|nao\s+serv|azedo|azeda|"
                    r"estragad\w*)\b"
                ),
                3.0,
            ),
        ),
    ),
    (
        Intent.PROBLEMA_PAGAMENTO_PIX_CARTAO,
        (
            (
                "meio de pagamento",
                re.compile(
                    r"\b(?:pix|cartao|boleto|fatura|transacao|chargeback|"
                    r"pagamento|paguei|pagou)\b"
                ),
                2.0,
            ),
            (
                "cobrança ou falha de pagamento",
                re.compile(
                    r"\b(?:cobranc\w*|cobrad\w*|recusad\w*|nao\s+caiu|"
                    r"nao\s+reconhec\w*|debito\s+indevid\w*|contest\w*)\b"
                ),
                3.0,
            ),
            (
                "pagamento ou cobranca duplicada",
                re.compile(
                    r"\b(?:duplicad\w*|duplicidade|"
                    r"(?:cobr\w*|pag\w*|descont\w*|debit\w*|credit\w*|lancament\w*|"
                    r"compras?|cobranc\w*|pix|cartao|boleto|fatura)\s+"
                    r"(?:\w+\s+){0,4}(?:duas\s+vezes|2x|em\s+dobro|duplicad\w*)|"
                    r"duas\s+(?:vezes|cobrancas|compras)\s+"
                    r"(?:iguais|no|na|de|da|em|pelo|pela)|"
                    r"duas\s+compras\s+iguais|"
                    r"dois\s+lancamentos(?:\s+(?:identicos|iguais))?|"
                    r"lancamentos\s+(?:identicos|iguais|duplicados)|"
                    r"pagaram\s+duas\s+vezes|paguei\s+duas\s+vezes|"
                    r"cobr\w*\s+de\s+novo|descont\w*\s+duas|"
                    r"debito\s+duplicado)\b"
                ),
                3.0,
            ),
        ),
    ),
    (
        Intent.CANCELAMENTO_E_REEMBOLSO,
        (
            (
                "cancelamento ou reembolso",
                re.compile(
                    r"\b(?:cancel\w*|desist\w*|arrepend\w*|devoluc\w*|devolv\w*|"
                    r"estorn\w*|reembols\w*|restitu\w*|dinheiro\s+de\s+volta)\b"
                ),
                3.0,
            ),
            (
                "direito de arrependimento",
                re.compile(r"\b(?:7\s+dias|sete\s+dias|direito\s+de\s+arrependimento)\b"),
                1.0,
            ),
            ("não quer mais", re.compile(r"\bnao\s+quero\s+mais\b"), 2.0),
        ),
    ),
    (
        Intent.ATRASO_ENTREGA,
        (
            (
                "atraso ou demora",
                re.compile(
                    r"\b(?:atras\w*|atraz\w*|extravi\w*|"
                    r"demor(?:a|ou|ando|aram|ava|avam|ad[oa]s?))\b"
                ),
                3.0,
            ),
            (
                "pedido não chegou",
                re.compile(
                    r"\b(?:nao\s+chegou|ainda\s+nao\s+chegou|nao\s+recebi|"
                    r"nao\s+apareceu|nao\s+esta\s+aqui|"
                    r"cade\s+(?:o\s+|a\s+)?(?:meu\s+)?(?:pedido|comida)|"
                    r"onde\s+esta\s+(?:o\s+)?meu\s+pedido|"
                    r"saber\s+(?:onde|por\s+que)\s+(?:esta\s+)?(?:o\s+)?meu\s+pedido)\b"
                ),
                3.0,
            ),
            (
                "rastreio parado",
                re.compile(
                    r"\b(?:rastreio\s+(?:esta\s+)?parad\w*|parad\w*\s+ha|"
                    r"em\s+transito\s+ha|"
                    r"rastreio\b.{0,25}(?:nao\s+muda|nao\s+atualiza|sem\s+atualiz\w*))\b"
                ),
                4.0,
            ),
            (
                "horário previsto excedido",
                re.compile(
                    r"\b(?:era|estava)\s+(?:pra|para)\s+\d{1,2}\s*h\w*.{0,40}"
                    r"\b(?:chegou|entreg\w*)\b|"
                    r"\b(?:passou|ja\s+sao|sao)\s+(?:das\s+|as\s+)?\d{1,2}\s*h\w*\b"
                ),
                3.0,
            ),
            (
                "problema pendente ou escalada",
                re.compile(
                    r"\b(?:se\s+(?:isso\s+)?(?:nao\s+)?(?:se\s+)?resolv\w*|"
                    r"volto\s+aqui\s+todo\s+dia|ja\s+sei\s+o\s+que\s+fazer)\b"
                ),
                2.0,
            ),
            (
                "prazo excedido",
                re.compile(
                    r"\b(?:passou\s+do\s+prazo|fora\s+do\s+prazo|"
                    r"mais\s+de\s+\d+\s+(?:minutos|horas|dias))\b"
                ),
                2.0,
            ),
            (
                "entrega nao recebida ou entregue errado",
                re.compile(
                    r"\b(?:marc\w*\s+como\s+entregue|consta\s+entregue|nao\s+recebi|"
                    r"nao\s+receb|vizinho|portaria|sumiu|extravi)\b"
                ),
                4.0,
            ),
        ),
    ),
    (
        Intent.DUVIDA_CARDAPIO_PRODUTO_OU_PRAZO,
        (
            (
                "dúvida sobre produto, cardápio ou prazo",
                re.compile(
                    r"\b(?:duvida|como\s+funciona|quanto\s+custa|"
                    r"qual\s+(?:o\s+)?(?:preco|valor|prazo|horario)|"
                    r"quais\s+(?:os\s+)?(?:prazos|horarios|sabores)|"
                    r"tem\s+no\s+cardapio|voces\s+tem|contem\s+(?:gluten|lactose)|"
                    r"ingrediente\w*|cardapio|vegetarian\w*|vegan\w*|porcao|"
                    r"tamanho|sabor\w*|bebida\w*|refrigerante|"
                    r"horario\s+de\s+funcionamento|formas\s+de\s+pagamento|"
                    r"politica\s+de\s+troca|entregam\s+em\s+quantos\s+dias|"
                    r"voces\s+entregam|vai\s+demorar|demora\s+quanto|"
                    r"quanto\s+(?:tempo\s+)?(?:ainda\s+)?demora|"
                    r"pedir\s+(?:\w+\s+){0,2}sem\s+\w+|queria\s+pedir|"
                    r"(?:promocao|desconto|cupom)\b.{0,40}\b(?:vai\s+ate|vale|"
                    r"ainda|consigo|posso|como|quando|qual|existe|funciona|"
                    r"garantir|aproveitar)|"
                    r"\b(?:tem|ha|existe|qual|quando|como|consigo|posso|ainda)\b"
                    r".{0,30}\b(?:promocao|desconto|cupom))\b"
                ),
                2.0,
            ),
        ),
    ),
    (
        Intent.ELOGIO_OU_FEEDBACK,
        (
            (
                "elogio ou agradecimento",
                re.compile(
                    r"\b(?:elogio|parabens|adorei|amei|excelente|otim[oa]|"
                    r"maravilhos\w*|recomendo|gostei|muito\s+bom|muito\s+boa|"
                    r"nota\s+10|satisfeit\w*|obrigad\w*|top\s+demais|impecavel|"
                    r"perfeito|perfeita)\b"
                ),
                3.0,
            ),
        ),
    ),
)

_TIE_PRIORITY: dict[Intent, int] = {
    Intent.SEGURANCA_ALIMENTAR_OU_SAUDE: 0,
    Intent.RECLAMACAO_JURIDICA_OU_EXTERNA: 1,
    Intent.ITEM_ERRADO_OU_FALTANDO: 2,
    Intent.PROBLEMA_PAGAMENTO_PIX_CARTAO: 3,
    Intent.CANCELAMENTO_E_REEMBOLSO: 4,
    Intent.ATRASO_ENTREGA: 5,
    Intent.DUVIDA_CARDAPIO_PRODUTO_OU_PRAZO: 6,
    Intent.ELOGIO_OU_FEEDBACK: 7,
    Intent.FORA_DE_ESCOPO: 8,
}

# Fallback semântico via RAG: quando nenhuma regra lexical forte dispara, um
# trecho recuperado acima do limiar apoia a classificação antes de rotular como
# FORA_DE_ESCOPO. Mapeia códigos de política das bases oficiais para intenções.
POLICY_CODE_TO_INTENT: dict[str, Intent] = {
    "[POL-ENT-01]": Intent.ATRASO_ENTREGA,
    "[POL-LOG-01]": Intent.ATRASO_ENTREGA,
    "[POL-REE-02]": Intent.ITEM_ERRADO_OU_FALTANDO,
    "[POL-SEG-01]": Intent.SEGURANCA_ALIMENTAR_OU_SAUDE,
    "[POL-GAR-01]": Intent.CANCELAMENTO_E_REEMBOLSO,
}

_POLICY_FALLBACK_WEIGHT = 2.0


class ClassificationResult(BaseModel):
    """Saída determinística do classificador de mensagens."""

    intent: Intent
    urgency: Urgency
    sentiment: Sentiment
    confidence_score: float = Field(ge=0.0, le=1.0)
    matched_signals: list[str] = Field(default_factory=list)
    secondary_intents: list[Intent] = Field(default_factory=list)


def _first_match(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    return match.group(0) if match else None


def _detect_irony(normalized: str, original: str) -> bool:
    """Detecta ironia/sarcasmo: elogio aparente junto de problema real.

    Retorna True quando há palavra positiva (parabéns, ótimo, excelente...) junto
    de atraso/erro/tempo elevado, ou emoji irônico no texto original. Nesses
    casos a mensagem não deve ser classificada como ELOGIO_OU_FEEDBACK.
    """
    has_positive = _POSITIVE_RE.search(normalized) is not None
    has_problem = _IRONY_PROBLEM_RE.search(normalized) is not None
    has_irony_emoji = _IRONY_EMOJI_RE.search(original) is not None
    return has_positive and (has_problem or has_irony_emoji)


def _classify_intent(
    normalized: str,
    *,
    original: str,
    retrieved_policy_codes: Sequence[str] | None = None,
) -> tuple[Intent, float, list[str], list[Intent]]:
    scores: dict[Intent, float] = {intent: 0.0 for intent, _ in INTENT_SIGNALS}
    signals: dict[Intent, list[str]] = {intent: [] for intent, _ in INTENT_SIGNALS}

    for intent, patterns in INTENT_SIGNALS:
        for label, pattern, weight in patterns:
            found = _first_match(pattern, normalized)
            if found:
                scores[intent] += weight
                signals[intent].append(f"{label}: '{found}'")

    # Ironia: se o melhor sinal for elogio mas há problema real, descarta o elogio.
    ironic = _detect_irony(normalized, original)
    if ironic and scores[Intent.ELOGIO_OU_FEEDBACK] > 0:
        scores[Intent.ELOGIO_OU_FEEDBACK] = 0.0
        signals[Intent.ELOGIO_OU_FEEDBACK] = []
        signals["ironia_detectada"] = [
            "elogio aparente junto de problema real (ironia/sarcasmo)"
        ]

    # Negação calma: ameaça condicional sempre prevalece. Sem ameaça,
    # negação explícita de sintomas suprime saúde; negação genérica de
    # acionamento suprime apenas a intenção jurídica.
    conditional_threat = _CONDITIONAL_THREAT_RE.search(normalized) is not None
    suppression_reasons: dict[Intent, str] = {}
    if _NEGATION_SAUDE_RE.search(normalized) and not conditional_threat:
        suppression_reasons[Intent.SEGURANCA_ALIMENTAR_OU_SAUDE] = (
            "negação explícita de sintomas de saúde"
        )
    if _NEGATION_CALMA_RE.search(normalized) and not conditional_threat:
        suppression_reasons[Intent.RECLAMACAO_JURIDICA_OU_EXTERNA] = (
            "negação calma: cliente diz que não vai acionar órgão/procedimento"
        )
    for suppressed, reason in suppression_reasons.items():
        if scores[suppressed] > 0:
            scores[suppressed] = 0.0
            signals[suppressed] = []
            signals[f"{suppressed.value}_suprimido_por_negacao"] = [reason]

    out_score = 0.0
    out_signals: list[str] = []
    for label, pattern, weight in _OUT_OF_SCOPE_SIGNALS:
        found = _first_match(pattern, normalized)
        if found:
            out_score += weight
            out_signals.append(f"{label}: '{found}'")
    if out_score > 0:
        scores[Intent.FORA_DE_ESCOPO] = out_score
        signals[Intent.FORA_DE_ESCOPO] = out_signals

    # Multi-intenção: todas as intenções com score > 0, ordenadas por score
    # decrescente; desempate por prioridade operacional (menor
    # _TIE_PRIORITY = maior prioridade).
    ranked = [
        (intent, score)
        for intent, score in scores.items()
        if score > 0
    ]
    ranked.sort(key=lambda item: (-item[1], _TIE_PRIORITY[item[0]]))

    if not ranked:
        # Fallback semântico via RAG: nenhuma regra lexical disparou, mas o
        # retriever encontrou trecho acima do limiar. Usa o código de política
        # recuperado como sinal de apoio antes de rotular como FORA_DE_ESCOPO.
        if retrieved_policy_codes:
            for code in retrieved_policy_codes:
                mapped = POLICY_CODE_TO_INTENT.get(code)
                if mapped is not None:
                    return (
                        mapped,
                        _POLICY_FALLBACK_WEIGHT,
                        [
                            f"fallback semantico RAG: politica '{code}' recuperada "
                            f"acima do limiar -> {mapped.value}"
                        ],
                        [],
                    )
        return (
            Intent.FORA_DE_ESCOPO,
            0.0,
            ["nenhum sinal de domínio reconhecido"],
            [],
        )

    best_intent, best_score = ranked[0]
    secondary_intents = [intent for intent, _ in ranked[1:]]
    return best_intent, best_score, signals[best_intent], secondary_intents


def _classify_sentiment(normalized: str, intent: Intent) -> tuple[Sentiment, list[str]]:
    signals: list[str] = []
    hostile = find_hostile_signal(normalized)
    if hostile:
        signals.append(f"hostilidade: '{hostile}'")
        return Sentiment.CRITICO, signals

    if intent is Intent.RECLAMACAO_JURIDICA_OU_EXTERNA:
        signals.append("tom de escalonamento jurídico")
        return Sentiment.CRITICO, signals
    if intent is Intent.SEGURANCA_ALIMENTAR_OU_SAUDE:
        signals.append("relato de saúde/segurança alimentar")
        return Sentiment.FRUSTRADO, signals

    negative = _first_match(_NEGATIVE_RE, normalized)
    positive = _first_match(_POSITIVE_RE, normalized)
    if negative:
        signals.append(f"negatividade: '{negative}'")
        if positive:
            signals.append(f"elogio simultâneo: '{positive}'")
        return Sentiment.FRUSTRADO, signals
    if positive:
        signals.append(f"positividade: '{positive}'")
        return Sentiment.POSITIVO, signals
    return Sentiment.NEUTRO, signals


def _classify_urgency(
    normalized: str,
    intent: Intent,
    sentiment: Sentiment,
) -> tuple[Urgency, list[str]]:
    signals: list[str] = []
    if intent in {
        Intent.SEGURANCA_ALIMENTAR_OU_SAUDE,
        Intent.RECLAMACAO_JURIDICA_OU_EXTERNA,
    }:
        signals.append(f"urgência crítica pela intenção {intent.value}")
        return Urgency.CRITICA, signals

    high = _first_match(_HIGH_URGENCY_RE, normalized)
    if high or sentiment is Sentiment.CRITICO:
        if high:
            signals.append(f"marcador de urgência: '{high}'")
        if sentiment is Sentiment.CRITICO:
            signals.append("sentimento crítico eleva urgência para ALTA")
        return Urgency.ALTA, signals

    if intent in {
        Intent.ITEM_ERRADO_OU_FALTANDO,
        Intent.CANCELAMENTO_E_REEMBOLSO,
        Intent.PROBLEMA_PAGAMENTO_PIX_CARTAO,
        Intent.ATRASO_ENTREGA,
    }:
        return Urgency.MEDIA, signals
    return Urgency.BAIXA, signals


def classify_message(
    message: str,
    *,
    kb_id: str | None = None,
    retrieved_policy_codes: Sequence[str] | None = None,
) -> ClassificationResult:
    """Classifica intenção, urgência e sentimento de uma mensagem de cliente."""
    del kb_id  # o vocabulário cobre ambas as bases; mantido para extensibilidade
    normalized = normalize_text(message)
    intent, score, intent_signals, secondary_intents = _classify_intent(
        normalized, original=message, retrieved_policy_codes=retrieved_policy_codes
    )
    sentiment, sentiment_signals = _classify_sentiment(normalized, intent)
    urgency, urgency_signals = _classify_urgency(normalized, intent, sentiment)

    matched = [*intent_signals, *urgency_signals, *sentiment_signals]
    confidence = (
        0.3 if score <= 0 else 0.5 + 0.07 * len(intent_signals) + min(0.25, score * 0.025)
    )
    confidence = round(min(0.98, max(0.0, confidence)), 4)

    return ClassificationResult(
        intent=intent,
        urgency=urgency,
        sentiment=sentiment,
        confidence_score=confidence,
        matched_signals=matched,
        secondary_intents=secondary_intents,
    )


class MessageClassifier:
    """Fachada orientada a objeto para o classificador determinístico."""

    def classify(
        self,
        message: str,
        *,
        kb_id: str | None = None,
        retrieved_policy_codes: Sequence[str] | None = None,
    ) -> ClassificationResult:
        return classify_message(
            message, kb_id=kb_id, retrieved_policy_codes=retrieved_policy_codes
        )
