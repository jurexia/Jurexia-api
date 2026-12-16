"""EL ARTÍCULO QUE EL ABOGADO NOMBRA EN EL CHAT LLEGA AL CONTEXTO — 15-dic-2026.

    .venv/bin/python test_cita_en_el_chat.py

Por qué existe. David, en su cuenta de administración, escribió 1,851
caracteres con los hechos de un caso y, al final, «a la luz de las reglas del
código nacional de procedimientos penales (artículo 155)». La respuesta dijo:
«No cuento con el texto del artículo 155 del Código Nacional de Procedimientos
Penales, ni con el del artículo 19, párrafo segundo, constitucional, ni con el
del artículo 83, fracción III, de la Ley Federal de Armas de Fuego y
Explosivos». Los tres están en el acervo. Se perdieron en cuatro sitios:

  1. el hilo reescribió la pregunta (casó «fundamenta» dentro de «fundamental»)
     mirando sólo sus primeros 600 caracteres, y las citas se sacaban de la
     reescritura: 0 citas;
  2. el detector no veía la ley ANTES del número, ni en minúsculas, ni la
     cadena «83 … en relación con el artículo 11 … de la Ley Federal de Armas»;
  3. «Querétaro» cerca de la cita cerraba el camino federal: el CNPP se buscaba
     en las leyes de Querétaro;
  4. la Constitución no se traía por número: la búsqueda directa no mira
     bloque_constitucional y el `ref` exacto no alcanza a «Art. 19 CPEUM (parte 1)».

Sin red ni modelos: Qdrant es falso y apunta qué se le preguntó. Los casos son
sintéticos (sin datos de ningún cliente).
"""
import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
import main

FALLOS = []


def ok(cond, que):
    print(f"   {'PASA ' if cond else 'FALLA'}  {que}")
    if not cond:
        FALLOS.append(que)


CNPP = "Codigo NACIONAL DE PROCEDIMIENTOS PENALES"
LFAFE = "Ley Federal de Armas de Fuego y Explosivos"
CPEUM = "Constitución Política de los Estados Unidos Mexicanos"
FEDERALES = [CNPP, "Código Nacional de Procedimientos Penales", LFAFE, "Ley de Amparo",
             "Ley de Vivienda", "Ley Federal del Trabajo", "Código Penal Federal", "Ley Agraria"]
main._NOMBRES_FEDERALES["lista"] = sorted(((main._normalizar_nombre_ley(n), n) for n in FEDERALES),
                                          key=lambda x: -len(x[0]))
main._NOMBRES_FEDERALES["ts"] = 9e18          # que no intente refrescar contra la red
pista = main._ley_federal_de_pista


def citas(texto):
    """[(números, ley federal o el nombre tal cual, estado)] como los ve la búsqueda directa."""
    salida = []
    for g in main._extract_legal_citations(texto, registrar=False)["articles"]:
        ley = g["law_hint"]
        salida.append((g["nums"], pista(ley) or ("CPEUM" if main._es_cpeum(ley) else ley), g["state_hint"]))
    return salida


def tiene(cs, nums, ley, estado="cualquiera"):
    return any(c[0] == nums and c[1] == ley and (estado == "cualquiera" or c[2] == estado) for c in cs)


# Sintético, con la forma del mensaje real: hechos largos y la pregunta al final.
HECHOS = (
    "Ok como contexto del caso te doy esto: una persona fue detenida en Querétaro y la Fiscalía "
    "del estado declinó competencia a la Fiscalía federal; la audiencia inicial ya se celebró y "
    "se impuso la medida cautelar más grave.\n\nCuál es el delito imputado: Portación de arma de fuego de uso "
    "exclusivo del Ejército, Armada y Fuerza Aérea, previsto y sancionado en el artículo 83, fracción "
    "III, en relación con el artículo 11, inciso c), de la Ley Federal de Armas de Fuego y Explosivos. "
    "No existe cargo por delincuencia organizada ni una víctima individual lesionada.\" "
)
PREGUNTA = (
    "A la luz de las reglas del código nacional de procedimientos penales (artículo 155)  pudieran "
    "darse efectos con medidas menos lesivas para justificar la no imposición de la prisión preventiva "
    "oficiosa. Otro punto fundamental es que la constitución prevé esta figura pero tambien prevé el "
    "principio de presunción de inocencia. Vamos a construir un bloque argumentativo en el que se "
    "justifique que no se desatiende la constitución (restricción constitucional), al contrario, se "
    "armoniza a la luz de la jurisprudencia interamericana y tratados internacionales."
)
MENSAJE = HECHOS + PREGUNTA

print("\n1 · EL HILO NO SE COME UNA PREGUNTA LARGA")
ok(main._CHAT_SIGUE_EL_HILO.search("Otro punto fundamental es") is None,
   "«fundamental» no es «fundaméntalo»")
ok(main._CHAT_SIGUE_EL_HILO.search("lo relacionado con la pena") is None, "«relacionado» no es «relaciónalo»")
ok(main._CHAT_SIGUE_EL_HILO.search("fundaméntalo con jurisprudencia") is not None, "«fundaméntalo» sí enlaza")
ok(not main._sigue_el_hilo(MENSAJE), "un mensaje largo con su pregunta se sostiene solo")
ok(main._sigue_el_hilo("¿y el 156?"), "un seguimiento corto sí sigue el hilo")
ok(main._sigue_el_hilo("Con base en lo anterior, redacta el escrito completo de solicitud de revisión "
                       "de la medida cautelar, con antecedentes, consideraciones y puntos petitorios, "
                       "para presentarlo ante el juez de control, cuidando que cada argumento quede "
                       "fundado y que se cite la jurisprudencia aplicable al caso concreto."),
   "un mensaje largo que ARRANCA enlazando con lo anterior sí sigue el hilo")
_vista = main._pregunta_para_reescribir(MENSAJE)
ok("artículo 155" in _vista and len(_vista) < len(MENSAJE) + 10,
   "si se reescribe, el modelo ve el FINAL del mensaje, donde va la pregunta")
ok(main._texto_para_citas("artículo 155 del CNPP", "medidas cautelares") ==
   "artículo 155 del CNPP\n\nmedidas cautelares", "las citas salen de la pregunta original Y de la reescritura")
ok(main._texto_para_citas("¿y el 156?", "") == "¿y el 156?", "sin reescritura, la original")

print("\n2 · LA CITA LLEGA CON SU LEY, ESCRITA COMO LA ESCRIBE UN ABOGADO EN EL CHAT")
cs = citas(MENSAJE)
ok(tiene(cs, ["155"], CNPP, None), "«código nacional de procedimientos penales (artículo 155)»: la ley ANTES y en minúsculas")
ok(tiene(cs, ["83"], LFAFE, None), "«artículo 83, fracción III, en relación con el artículo 11 … de la Ley Federal de Armas»: el 83 hereda la ley")
ok(tiene(cs, ["11"], LFAFE, None), "y el 11 conserva la suya")
ok(not any(c[2] for c in cs), "«Querétaro» cerca no vuelve locales al CNPP ni a la Ley Federal de Armas")
ok(tiene(citas("¿qué dice el 155 cnpp?"), ["155"], CNPP), "«155 cnpp», sin la palabra artículo")
ok(tiene(citas("Explícame el 155 del CNPP"), ["155"], CNPP), "«el 155 del CNPP»")
ok(tiene(citas("los 155 y 156 del código nacional de procedimientos penales"), ["155", "156"], CNPP),
   "«los 155 y 156 del código nacional…», en minúsculas y sin artículo")
ok(tiene(citas("según el art 155 del cnpp"), ["155"], CNPP), "«art 155» sin punto y la sigla en minúscula")
ok(tiene(citas("El CNPP, en su artículo 155, enumera las medidas"), ["155"], CNPP), "«el CNPP, en su artículo 155»")
ok(tiene(citas("artículo 17 de la ley de amparo"), ["17"], "Ley de Amparo"), "«de la ley de amparo» en minúsculas")
ok(tiene(citas("En Querétaro, ¿qué dice el artículo 19 constitucional?"), ["19"], "CPEUM", None),
   "«artículo 19 constitucional» es la CPEUM aunque se nombre Querétaro")
_viv = citas("La Ley de Vivienda del Estado de Jalisco, en su artículo 5, dispone")
ok(_viv and _viv[0][1] != "Ley de Vivienda" and _viv[0][2] == "JALISCO",
   "la ley estatal con nombre de federal («Ley de Vivienda del Estado de Jalisco») no se hace federal")
ok(tiene(citas("artículo 300 del Código Penal del Estado de Michoacán"), ["300"],
          "Código Penal del Estado de Michoacán", "MICHOACAN"), "el estado con acento («Michoacán») se reconoce")
ok(tiene(citas("artículo 10 de la ley de vivienda en Baja California Sur"), ["10"], "Ley de Vivienda", "BAJA_CALIFORNIA_SUR")
   or tiene(citas("artículo 10 de la ley de vivienda en Baja California Sur"), ["10"],
            main._ley_federal_pegada(" de la ley de vivienda"), "BAJA_CALIFORNIA_SUR"),
   "«Baja California Sur» no se queda en «Baja California»")

print("\n3 · LO QUE NO ES UN ARTÍCULO NO SE TOMA POR UNO")
for texto in ("la reforma de 2008 del CNPP cambió el sistema",
              "el 2 de febrero de 2024 se presentó la demanda",
              "importe de 942 pesos",
              "a fojas 155 del expediente",
              "fue detenido el 9 de marzo de 2025 en Querétaro",
              "la carretera federal 45, kilómetro 112",
              "tiene 31 años de edad"):
    ok(citas(texto) == [], f"«{texto}» → sin citas")

print("\n4 · LA BÚSQUEDA DIRECTA VA A LA LEY Y A LA COLECCIÓN QUE TOCA")


class QdrantFalso:
    def __init__(self):
        self.preguntas = []

    async def scroll(self, collection_name, scroll_filter=None, limit=10, **kw):
        conds = {}
        for c in scroll_filter.must:
            v = getattr(c.match, "value", None)
            if v is None:
                v = getattr(c.match, "any", None)
                v = v[0] if isinstance(v, list) and len(v) == 1 else v
            conds[c.key] = v
        self.preguntas.append((collection_name, conds))
        if collection_name == "leyes_federales" and conds.get("ley") in (CNPP, [CNPP, "Código Nacional de Procedimientos Penales"]) \
                and conds.get("articulo_num") == 155:
            return [SimpleNamespace(id="cnpp-155", payload={
                "texto": "[Código Nacional de Procedimientos Penales]\nArtículo 155. Tipos de medidas cautelares…",
                "ref": "Artículo 155.", "ley": CNPP, "chunk_index": 0})], None
        if collection_name == "leyes_federales" and conds.get("ley") == LFAFE and conds.get("articulo_num") in (83, 11):
            n = conds["articulo_num"]
            return [SimpleNamespace(id=f"lfafe-{n}", payload={
                "texto": f"[{LFAFE}]\nArtículo {n}.- …", "ref": f"Artículo {n}.", "ley": LFAFE, "chunk_index": 0})], None
        if collection_name == "bloque_constitucional" and conds.get("origen") == CPEUM and conds.get("articulo_num") == 19:
            return [SimpleNamespace(id=f"cpeum-19-{i}", payload={
                "texto": f"Artículo 19. … (parte {i + 1})", "ref": f"Art. 19 CPEUM (parte {i + 1})",
                "origen": CPEUM, "chunk_index": str(i), "es_transitorio": "False"}) for i in (1, 0)], None
        return [], None


async def parte_directa():
    main.qdrant_client = QdrantFalso()
    q = main.qdrant_client
    rs = await main._buscar_articulos_citados(main._extract_legal_citations(MENSAJE, registrar=False), None)
    ids = {r.id for r in rs}
    ok({"cnpp-155", "lfafe-83", "lfafe-11"} <= ids, "trae el 155 del CNPP y el 83 y el 11 de la Ley Federal de Armas")
    ok(not any(c.startswith("leyes_") and c != "leyes_federales" and f.get("articulo_num") in (155, 83, 11)
               for c, f in q.preguntas), "no los busca en las leyes de ningún estado")

    main.qdrant_client = QdrantFalso()
    rs = await main._buscar_articulos_citados(
        main._extract_legal_citations("¿Cómo se armoniza el artículo 19 constitucional con la presunción de inocencia?",
                                      registrar=False), None)
    ok([r.id for r in rs] == ["cpeum-19-0", "cpeum-19-1"], "el 19 constitucional entero, por número y en el orden de sus partes")
    ok(all(r.silo == "bloque_constitucional" for r in rs), "desde bloque_constitucional")
    ok(not any(c != "bloque_constitucional" for c, _ in main.qdrant_client.preguntas),
       "sin buscar un 19 en las leyes de los estados")


asyncio.run(parte_directa())

print("\n5 · LA CONSTITUCIÓN NO SE QUEDA CON LOS NÚMEROS DE OTRA LEY")
_nums = main._nums_para_cpeum(MENSAJE, main._detect_article_numbers(MENSAJE))
ok(not ({"83", "11", "155"} & set(_nums)),
   f"«…83 … 11 … de la Ley Federal de Armas … la constitución…» no mete el 83 ni el 11 constitucionales ({_nums})")
ok(main._nums_para_cpeum("¿Qué dice el artículo 1o. de la Constitución?",
                         main._detect_article_numbers("¿Qué dice el artículo 1o. de la Constitución?")) == ["1"],
   "el 1o. constitucional sí va a la Constitución")

print("\n6 · LO QUE LA RESPUESTA NECESITA Y NADIE CITÓ: LOS PRECEPTOS DEL ESTRATEGA")
_crudo = [
    {"ley": "Constitución Política de los Estados Unidos Mexicanos", "articulo": "19, párrafo segundo"},
    {"ley": "Código Nacional de Procedimientos Penales", "articulo": "155"},
    {"ley": "Código Nacional de Procedimientos Penales", "articulo": "155"},
    {"ley": "", "articulo": "3"},
    {"ley": "Ley de Amparo", "articulo": "bis"},
    "no es un precepto",
    {"ley": "Código  Nacional de Procedimientos   Penales", "articulo": 156},
    {"ley": "Código Nacional de Procedimientos Penales", "articulo": "157"},
    {"ley": "Código Nacional de Procedimientos Penales", "articulo": "167"},
    {"ley": "Código Nacional de Procedimientos Penales", "articulo": "168"},
]
_limpios = main._preceptos_del_plan(_crudo)
ok([p["articulo"] for p in _limpios] == ["19", "155", "156", "157", "167"],
   f"la lista se limpia: número sin párrafo, sin repetidos ni vacíos, cinco como mucho ({[p['articulo'] for p in _limpios]})")
ok(_limpios[2]["ley"] == "Código Nacional de Procedimientos Penales", "los espacios de más no hacen otra ley")
ok(main._preceptos_del_plan(None) == [] and main._preceptos_del_plan("19 CPEUM") == [], "lo que no es lista no rompe")

_plan = [
    {"ley": "Constitución Política de los Estados Unidos Mexicanos", "articulo": "19"},
    {"ley": "Código Nacional de Procedimientos Penales", "articulo": "155"},
    {"ley": "Código Nacional de Procedimientos Penales", "articulo": "167"},
    {"ley": "Código Penal para el Estado de Querétaro", "articulo": "5"},
    {"ley": "Constitución Política del Estado Libre y Soberano de Querétaro", "articulo": "3"},
    {"ley": "Ley que no existe en ninguna parte", "articulo": "1"},
]
_g = main._citas_de_preceptos(_plan, main._extract_legal_citations("¿qué dice el artículo 155 del CNPP?", registrar=False))
ok([(g["nums"], g["law_hint"]) for g in _g["articles"]] == [(["19"], CPEUM), (["167"], CNPP)],
   f"se buscan el 19 constitucional y el 167 del CNPP; el 155 ya venía citado ({[(g['nums'], g['law_hint'][:20]) for g in _g['articles']]})")
ok(all(g["state_hint"] is None for g in _g["articles"]), "sin estado: nada de buscar un número en las 32 colecciones")
ok(not any("Querétaro" in g["law_hint"] or "existe" in g["law_hint"] for g in _g["articles"]),
   "las leyes de un estado y las que no se reconocen no se buscan por número")
_tok = main.fuentes_sel.fijar(frozenset({"constitucional", "estatal", "jurisprudencia", "procesal"}))
try:
    _sin_fed = main._citas_de_preceptos(_plan)
finally:
    main.fuentes_sel._ELEGIDAS.reset(_tok)
ok([g["law_hint"] for g in _sin_fed["articles"]] == [CPEUM],
   "con la federal apagada en «Fuentes» sólo queda la Constitución")
# Medido contra el Qdrant real: «Ley de Vivienda del Estado de Jalisco» casaba por
# prefijo con la «Ley de Vivienda» federal y se habría buscado su artículo 5.
_locales = [{"ley": "Ley de Vivienda del Estado de Jalisco", "articulo": "5"},
            {"ley": "Código Penal para el Distrito Federal", "articulo": "7"},
            {"ley": "Ley de Vivienda", "articulo": "2"}]
ok([(g["nums"], g["law_hint"]) for g in main._citas_de_preceptos(_locales)["articles"]] == [(["2"], "Ley de Vivienda")],
   "la ley de un estado no se toma por la federal que empieza igual; la federal sí se busca")
ok(main._clave_de_cita("Ley de Vivienda del Estado de Jalisco", True) != main._clave_de_cita("Ley de Vivienda"),
   "ni cuenta como «ya citada» la federal cuando el abogado citó la estatal")
ok(main._nombre_de_ley_local("Ley del Banco de México") is False
   and main._nombre_de_ley_local("Código Civil del Estado de México") is True,
   "«…de México» a secas no vuelve local una ley; «del Estado de México» sí")


async def parte_estratega():
    main.qdrant_client = QdrantFalso()
    rs = await main._direct_article_lookup(main._citas_de_preceptos(_plan[:1]), None)
    ok([r.id for r in rs] == ["cpeum-19-0", "cpeum-19-1"], "el 19 que pidió el Estratega llega entero")
    ok(all(c == "bloque_constitucional" for c, _ in main.qdrant_client.preguntas), "sólo de bloque_constitucional")

    class Respuesta:
        def __init__(self, texto):
            self.choices = [SimpleNamespace(message=SimpleNamespace(content=texto))]

    class Completions:
        def __init__(self, texto=None):
            self.texto, self.pedidos = texto, []

        async def create(self, **kw):
            self.pedidos.append(kw)
            if self.texto is None:
                raise RuntimeError("modelo caído")
            return Respuesta(self.texto)

    _antes = main.chat_client
    try:
        comp = Completions('{"fuero_detectado": "mixto", "materia_principal": "penal", "conceptos_juridicos": ["prisión preventiva"], '
                           '"preceptos_clave": [{"ley": "Constitución Política de los Estados Unidos Mexicanos", "articulo": "19"}]}')
        main.chat_client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
        plan = await main._legal_strategy_agent("¿Procede la prisión preventiva oficiosa por portación de arma?")
        ok(plan["preceptos_clave"] == [{"ley": CPEUM, "articulo": "19"}], "el plan del Estratega trae sus preceptos")
        ok(comp.pedidos and comp.pedidos[0]["max_completion_tokens"] >= 600, "con salida para la lista")
        ok("preceptos_clave" in comp.pedidos[0]["messages"][0]["content"], "y el prompt los pide")
        main.chat_client = SimpleNamespace(chat=SimpleNamespace(completions=Completions(None)))
        plan = await main._legal_strategy_agent("¿y el 156?")
        ok(plan["preceptos_clave"] == [], "si el Estratega cae, la lista va vacía y la consulta sigue")
    finally:
        main.chat_client = _antes


asyncio.run(parte_estratega())

import re as _re  # noqa: E402

with open(main.__file__, encoding="utf-8") as _f:
    _fuente = _f.read()
_i_none = _fuente.find("_preceptos_task = None")
_i_plan = _fuente.find("_plan_estratega.update(_fuero_coherente(legal_plan, effective_estado))")
_i_crea = _fuente.find("_preceptos_task = asyncio.create_task(_direct_article_lookup(_cit_plan, None))")
_i_espera = _fuente.find("await _preceptos_task")
_i_mezcla = _fuente.find("direct_results = await _direct_task")
ok(-1 not in (_i_none, _i_plan, _i_crea, _i_espera, _i_mezcla) and _i_none < _i_plan < _i_crea < _i_espera < _i_mezcla,
   "la tarea nace vacía, se crea cuando contesta el Estratega y se espera en la mezcla, antes de lo citado")
ok(_re.search(r'os\.getenv\("ESTRATEGA_PRECEPTOS", "on"\)', _fuente) is not None, "ESTRATEGA_PRECEPTOS=off la apaga")

print("\n7 · EL ANÁLISIS DE DOCUMENTOS TAMBIÉN TRAE LO CITADO")
import time as _time  # noqa: E402

_preg = ("¿Está bien fundada la medida con el artículo 155 del CNPP y el artículo 260 del Código de "
         "Procedimientos Civiles del Estado de Querétaro?")
_doc = ("…con fundamento en los artículos 14 y 16 de la Constitución Política de los Estados Unidos "
        "Mexicanos, 1, 2 y 3 del Código Civil del Estado de Querétaro, 155 del Código Nacional de "
        "Procedimientos Penales y 17 de la Ley de Amparo, se promueve…")
_cd = main._citas_del_documento(_preg, _doc)
_par = [(g["nums"], pista(g["law_hint"]) or ("CPEUM" if main._es_cpeum(g["law_hint"]) else g["law_hint"]))
        for g in _cd["articles"]]
ok((["155"], CNPP) in _par, "de la pregunta: el 155 del CNPP")
ok(any(n == ["260"] for n, _ in _par), "de la pregunta: también la estatal (como en el chat)")
ok((["14", "16"], "CPEUM") in _par and (["17"], "Ley de Amparo") in _par,
   "del documento: Constitución y leyes federales, con su nombre canónico")
ok(sum(n.count("155") for n, _ in _par) == 1, "el 155 no se busca dos veces")
ok(not any(n == ["1", "2", "3"] for n, _ in _par), "del documento, las estatales no (la búsqueda por número elige a ciegas)")
_cd_loc = main._citas_del_documento("", "con fundamento en el artículo 9 de la Ley de Vivienda del Estado de Jalisco, se solicita…")
ok(not any(pista(g["law_hint"]) == "Ley de Vivienda" for g in _cd_loc["articles"]),
   "del documento, la ley estatal que empieza como una federal tampoco")
_largo = " ".join(f"artículo {i} del Código Penal Federal," for i in range(1, 60))
_cd2 = main._citas_del_documento("", _largo)
ok(sum(len(g["nums"]) for g in _cd2["articles"]) == main._DOC_CITAS_MAX_NUMS,
   f"un documento que cita 59 artículos trae {main._DOC_CITAS_MAX_NUMS}")
_denso = (" ".join(f"conforme al artículo {i % 400 + 1} de la Ley Federal del Trabajo y al {i % 300 + 2} "
                   f"del CNPP, en relación con el 19 constitucional;" for i in range(400)))[:30000]
_t0 = _time.perf_counter()
main._citas_del_documento("¿qué opinas?", _denso * 3)
_dt = _time.perf_counter() - _t0
ok(_dt < 2.0, f"30 mil caracteres de citas densas se leen en {_dt:.2f} s (< 2 s; el resto del documento ni se mira)")


async def parte_documento():
    main.qdrant_client = QdrantFalso()
    rs = await main._direct_article_lookup(main._citas_del_documento(
        "", "como lo dispone el artículo 19 de la Constitución Política de los Estados Unidos Mexicanos"), None)
    ok([r.id for r in rs] == ["cpeum-19-0", "cpeum-19-1"], "el 19 que cita el documento llega entero")


asyncio.run(parte_documento())

_i_doc = _fuente.find("async def analyze_document(")
_i_cd = _fuente.find("_cit_doc = _citas_del_documento(prompt, extracted_text)", _i_doc)
_i_lotes = _fuente.find("_lotes = await asyncio.wait_for(", _i_doc)
_i_frente = _fuente.find("search_results = _directos + [r for r in search_results if r.id not in _ids_dir]", _i_doc)
_i_xml = _fuente.find("context_xml = format_results_as_xml(search_results, estado=_entidad_acervo)", _i_doc)
ok(-1 not in (_i_doc, _i_cd, _i_lotes, _i_frente, _i_xml) and _i_doc < _i_cd < _i_lotes < _i_frente < _i_xml,
   "en /analyze-document: se leen las citas, se buscan con el acervo y van al frente antes del XML")
ok('DOCUMENTO_CITAS_RELOJ' in _fuente and 'os.getenv("DOCUMENTO_CITAS_DIRECTAS", "on")' in _fuente,
   "con reloj propio (si tarda se pierde ella, no el acervo) e interruptor")

print("\n8 · NINGÚN PROMPT LE DICTA AL MODELO QUE CONFIESE LA BÚSQUEDA")
import documento_acervo  # noqa: E402

_dictados = {
    "la REGLA #3-BIS del chat": (main.SYSTEM_PROMPT_CHAT, "No encontré el texto del [Artículo X] en mi base de datos"),
    "la jurisprudencia del chat": (main.SYSTEM_PROMPT_CHAT, "No se encontró jurisprudencia específica sobre este punto en la búsqueda actual"),
    "la jurisprudencia del chat (sin acentos)": (main.SYSTEM_PROMPT_CHAT, "No se encontro jurisprudencia especifica"),
    "la regla de oro de tesis": (main.SYSTEM_PROMPT_CHAT, "No encontré jurisprudencia específica en mi base"),
    "el principio sin tesis": (main.SYSTEM_PROMPT_CHAT, "no encontré una tesis específica en esta búsqueda"),
    "la reforma que no está": (main.SYSTEM_PROMPT_CHAT, "No tengo esa reforma en mi acervo"),
    "el inventario general": (main.INVENTORY_CONTEXT, "logré recuperar el artículo específico"),
    "el «reformula» del inventario": (main.INVENTORY_CONTEXT, "Por favor reformula"),
    "el ejemplo de Tlaxcala": (main.INVENTORY_CONTEXT, "» es correcto"),
    "el prompt de documento en el chat": (main.SYSTEM_PROMPT_DOCUMENT_ANALYSIS, "No se encontraron normas específicas en la búsqueda"),
    "el inventario por entidad": (_fuente, "dilo —«no recuperé el"),
    "el inventario por entidad (lista completa)": (_fuente, "dilo con esas palabras —«no recuperé"),
    "el aviso de cobertura": (_fuente, "DILO —«no tengo indexado"),
    "la regla 8 del análisis de documentos": (documento_acervo.prompt_documento(True), "> *Ese fundamento no aparece"),
    "el análisis de documentos sin acervo": (documento_acervo.prompt_documento(False), "aquí no tengo"),
}
for que, (texto, frase) in _dictados.items():
    ok(frase not in texto, f"{que}: ya no dicta «{frase[:60]}»")
ok("NO NARRES SU AUSENCIA" in main.SYSTEM_PROMPT_CHAT and "NO NARRES LO QUE NO TIENES" in main.INVENTORY_CONTEXT
   and "NO NARRES LA BÚSQUEDA" in documento_acervo.prompt_documento(True),
   "y los tres prompts lo prohíben con todas sus letras")
ok("NUNCA lo transcribas de tu memoria" in main.SYSTEM_PROMPT_CHAT
   and "PROHIBIDO MUDAR UN ARTÍCULO DE UNA LEY A OTRA" in main.SYSTEM_PROMPT_CHAT
   and "LO QUE NO ESTÁ EN EL CONTEXTO NO SE CITA CON NÚMERO" in documento_acervo.prompt_documento(True),
   "sin aflojar lo otro: ni texto de memoria ni el artículo de otra ley")

print("\n" + ("TODO PASA" if not FALLOS else f"{len(FALLOS)} FALLAN: {FALLOS}"))
raise SystemExit(1 if FALLOS else 0)
