"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from itertools import combinations, pairwise

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

LOCAL_CONTEXT_LIMIT = 8000
NOT_FOUND = "В базе знаний не найдено."
_LOCAL_SEARCH_PROMPT = (
    "Ответь пользователю одной строкой на русском по пронумерованным фактам. Верни запрошенное "
    "значение: код, название или список таких значений. Для ответа соедини строки по общим "
    "сущностям. Используй точные коды и названия.\n"
    "Что означают отношения:\n"
    "BELONGS_TO — модель входит в линейку.\n"
    "HAS_PART — модель содержит деталь с данным артикулом.\n"
    "IS_A — деталь относится к указанному виду узлов.\n"
    "INDICATES — код ошибки указывает на неисправный узел.\n"
    "FIXED_BY — ошибку устраняют по указанному регламенту.\n"
    "REPLACED_BY — старая деталь заменена новой; для актуальной иди до конца цепочки.\n"
    "SUPPLIED_BY — поставщик указан справа от артикула.\n"
    "FAILED — у модели зафиксирован отказ узла. Строка без веса не сообщает число отказов.\n"
    "Учитывай, о чём спросили. Например, единственная строка «A1 -REPLACED_BY-> B2» даёт артикул "
    f"замены B2. На вопрос о её поставщике ответ ровно «{NOT_FOUND}».\n"
    f"Если для ответа не хватает факта, верни «{NOT_FOUND}». Для сравнения по частоте "
    "нужны числа случаев. Пиши только результат без заголовка, цитирования и объяснения."
)

_GLOBAL_MAP_PROMPT = (
    "Ты отбираешь отрывки для поиска. Вопрос относится к одной из многих сводок или к нескольким. "
    "Для чужой сводки верни {\"answer\":\"\",\"score\":0}. Не объясняй, чего в ней нет."
    "\nЕсли в сводке есть подходящие сведения, заполни поле answer цитатой на русском. Цитируй "
    "достаточно текста, чтобы другой человек понял, о каком объекте идёт речь и что про него "
    "установлено. Для вопроса о частоте нужны название узла, линейка или модели и наблюдения; "
    "возьми целый абзац с наблюдениями и предложение с их привязкой. Для вопроса о коде возьми "
    "строку с самим кодом и связанным с ним значением. Не переноси названия из вопроса в цитату."
    "\nПоле score — полезность цитаты: 8–10 только при прямом подтверждении ответа для нужных "
    "объектов; 1–4 для доказанной части ответа; 0 для постороннего отрывка, даже о похожей "
    "неисправности. Выведи только JSON."
)

_GLOBAL_CHAIN_INSTRUCTION = (
    "Собери доказательство целиком: начни с объекта вопроса и процитируй каждое звено "
    "до результата. Если две строки говорят об одном коде или артикуле и вместе отвечают "
    "на вопрос, в answer нужны обе строки. Если цепочка неполная, оставь её подтверждённые "
    "звенья с их точными участниками. Пропусти сведения о других объектах и сообщения об "
    "отсутствии данных. Полной считается только цепочка для точно названной модели или "
    "линейки, если они заданы. Если в цитате нельзя проследить такую привязку, даже верный "
    "код ошибки сам по себе не даёт прямого ответа. Не оценивай такой фрагмент выше 4. "
)

_GLOBAL_REDUCE_PROMPT = (
    "Ты отвечаешь пользователю по выдержкам из нескольких сводок. Верни краткий результат на "
    "русском. Найди нужное значение в выдержках. Для прямого вопроса достаточно одной "
    "подтверждающей строки или одного названия нужного типа. Для вопроса о частоте назови тот узел "
    "или модель, для которых приведено наибольшее число упоминаний в запрошенной группе. Если "
    "несколько делят максимум, укажи равенство в пределах приведённых данных. Не подменяй частоту "
    "отказов количеством артикулов."
    "\nДля ответа по цепочке соедини сведения о том же самом объекте. Соблюдай привязку к запрошенной "
    "модели или линейке; сходство артикулов или названий такой привязки не доказывает. Если "
    f"подтверждения запрошенного результата нет, верни только «{NOT_FOUND}»"
)


def _local_edges(graph: nx.DiGraph, anchors: list[str]) -> set[tuple[str, str]]:
    undirected = graph.to_undirected(as_view=True)
    if len(anchors) == 1:
        neighbours = nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2)
        return set(graph.subgraph(neighbours).edges)

    edges: set[tuple[str, str]] = set()
    for start, end in combinations(anchors, 2):
        for path in nx.all_simple_paths(undirected, start, end, cutoff=3):
            for source, target in pairwise(path):
                if graph.has_edge(source, target):
                    edges.add((source, target))
                if graph.has_edge(target, source):
                    edges.add((target, source))

    # Замены направлены от старой детали к новой, в том числе за пределами путей между опорами.
    pending = {node for edge in edges for node in edge if node.startswith("Part:")}
    visited: set[str] = set()
    while pending:
        part = pending.pop()
        visited.add(part)
        for replacement, attrs in graph[part].items():
            if attrs["type"] == "REPLACED_BY":
                edges.add((part, replacement))
                if replacement not in visited:
                    pending.add(replacement)
    return edges


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    code_nodes = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(node not in graph for node in code_nodes):
        return Answer(NOT_FOUND, refused=True)

    name_nodes = (f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary))
    anchors = list(dict.fromkeys(code_nodes + [node for node in name_nodes if node in graph]))
    if not anchors:
        return Answer(NOT_FOUND, refused=True)

    facts: list[str] = []
    lines: list[str] = []
    sources: set[str] = set()
    context_length = 0
    for source, target in sorted(_local_edges(graph, anchors)):
        attrs = graph[source][target]
        source_name = graph.nodes[source]["name"]
        target_name = graph.nodes[target]["name"]
        relation = attrs["type"]
        fact = f"{source_name} -{relation}-> {target_name}"
        line = f"{len(lines) + 1}. {fact}"
        new_length = context_length + len(line) + bool(lines)
        if new_length > LOCAL_CONTEXT_LIMIT:
            continue
        facts.append(fact)
        lines.append(line)
        context_length = new_length
        sources.update(chunk_id.partition("#")[0] for chunk_id in attrs["sources"])

    if not facts:
        return Answer(NOT_FOUND, refused=True)

    context = "\n".join(lines)
    response = llm.chat(
        [
            {
                "role": "system",
                "content": _LOCAL_SEARCH_PROMPT,
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nФакты:\n{context}"},
        ]
    )
    text = response.content.strip()
    if not text or NOT_FOUND.rstrip(".").casefold() in text.casefold():
        return Answer(NOT_FOUND, sources=sorted(sources), facts=facts, refused=True)
    return Answer(text, sources=sorted(sources), facts=facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    partial_answers: list[str] = []
    sources: set[str] = set()
    named_types = {kind for kind, _ in find_names(question, kb.vocabulary)}
    # Если в вопросе названа только линейка, собираем выдержки для обзора её моделей.
    line_overview = named_types == {"ProductLine"} and not find_codes(question)
    chain_instruction = "" if line_overview else _GLOBAL_CHAIN_INSTRUCTION
    for community in kb.communities:
        response = llm.chat(
            [
                {"role": "system", "content": _GLOBAL_MAP_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Вопрос: {question}\n\nТекст сводки:\n{community.summary}\n\n"
                        f"Отбери из текста свидетельства для вопроса «{question}». "
                        f"{chain_instruction}"
                        "Если подходящих свидетельств нет, верни пустую строку и 0."
                    ),
                },
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            partial = json.loads(response.content)
        except json.JSONDecodeError:
            continue

        if not isinstance(partial, dict):
            continue
        text = partial.get("answer")
        score = partial.get("score")
        if not isinstance(text, str) or not text.strip() or type(score) is not int or not 1 <= score <= 10:
            continue
        partial_answers.append(text.strip())

        # Сводка опирается на внутренние связи сообщества и может упоминать узлы без таких связей.
        subgraph = kb.graph.subgraph(community.nodes)
        for _, _, attrs in subgraph.edges(data=True):
            sources.update(chunk.partition("#")[0] for chunk in attrs.get("sources", ()))
        for node in nx.isolates(subgraph):
            sources.update(chunk.partition("#")[0] for chunk in subgraph.nodes[node].get("sources", ()))

    if not partial_answers:
        return Answer(NOT_FOUND, refused=True)

    context = "\n".join(f"{index}. {text}" for index, text in enumerate(partial_answers, start=1))
    response = llm.chat(
        [
            {"role": "system", "content": _GLOBAL_REDUCE_PROMPT},
            {"role": "user", "content": f"Вопрос: {question}\n\nЧастичные ответы:\n{context}"},
        ]
    )
    text = response.content.strip()
    if not text or NOT_FOUND.rstrip(".").casefold() in text.casefold():
        return Answer(NOT_FOUND, refused=True)
    return Answer(text, sources=sorted(sources))
