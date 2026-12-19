"""El sello por cita — 19-dic-2026.

    .venv/bin/python test_sello_citas.py

Sin red, sin modelo y sin importar main (sólo se LEE su código para ver el
cableado). Cada cita de una respuesta del chat recibe un sello que pone el
SISTEMA con lo que ya está en el doc_id_map: verificada, parcial, «otra ley o
no encontrada», no vigente o no verificable (ver sello_citas.py y SELLO.md).

1. Casos reales (datos/sello_citas/casos_reales.json): 22 citas de respuestas
   del chat de diciembre, con sólo el texto necesario —el párrafo de la cita
   y el documento citado—, sin nombres ni correos. Entre ellos, los cinco
   errores de verdad que el sello debe acusar y las trampas que acusaba la
   primera versión (la «Ley Reglamentaria del artículo 105 constitucional», el
   cuadernillo de la Corte IDH, «la ley orgánica invocada», «la Ley de
   Justicia» de Nayarit, el grupo [63][109]).
2. Los cinco estados, uno por uno, con casos de laboratorio.
3. El principio: lo que NO debe acusar (y lo que sí).
4. El formato que lee la pantalla: una entrada por aparición, claves en
   minúsculas, ids reparados, SELLO_CITAS=off, nunca lanza.
5. El tiempo: milisegundos con respuestas reales; tope con las patológicas.
6. El cableado en main.py: /chat y /chat-sentencia llevan "sello" en
   CITATION_META, calculado con el texto SIN reparar.
"""
import json
import os
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
os.environ.pop("SELLO_CITAS", None)
import sello_citas as S  # noqa: E402

FALLOS = []


def ok(cond, que):
    print(f"   {'PASA ' if cond else 'FALLA'}  {que}")
    if not cond:
        FALLOS.append(que)


def uid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def ley(n, origen, ref, texto, silo="leyes_federales", **extra):
    return uid(n), dict(silo=silo, origen=origen, ref=ref, texto=texto, **extra)


def tesis(n, registro, clave, texto, instancia="Tribunales Colegiados de Circuito", **extra):
    cuerpo = f"[TIPO: TESIS AISLADA] [INSTANCIA: {instancia}] [TESIS: {clave}] [REGISTRO: {registro}]\n{texto}"
    return uid(n), dict(silo="jurisprudencia_nacional_v3", origen=f"{registro}_{clave}", ref=texto[:50],
                        texto=cuerpo, registro=registro, tesis_num=clave, **extra)


def sello_de(texto, *docs, reparados=None):
    return S.sellar(texto, dict(docs), reparados)


def veredicto(texto, *docs, cual=None, k=-1, reparados=None):
    """El veredicto de la aparición k (la última, por omisión) del id `cual`
    (el último documento, por omisión)."""
    s = sello_de(texto, *docs, reparados=reparados)
    cid = (cual or docs[-1][0]).lower()
    return s["citas"][cid][k]


# ═══════════════════════════════════════════════════════════════════ 1
print("\n1. Casos reales")
CASOS = json.loads((AQUI / "datos" / "sello_citas" / "casos_reales.json").read_text(encoding="utf-8"))
ok(len(CASOS) >= 10, f"el fixture trae {len(CASOS)} casos reales")
for caso in CASOS:
    s = S.sellar(caso["texto"], caso["docs"])
    for cid, (estado, codigo) in caso["esperado"].items():
        v = s["citas"][cid][-1]
        ok((v["e"], v["c"]) == (estado, codigo),
           f"{caso['nombre']}: {estado}/{codigo}" + ("" if (v["e"], v["c"]) == (estado, codigo)
                                                     else f" — salió {v['e']}/{v['c']}: {v['m']}"))

_reales = {c["nombre"]: c for c in CASOS}
_v = S.sellar(_reales["ley_distinta_slp"]["texto"], _reales["ley_distinta_slp"]["docs"])
_m = next(iter(_v["citas"].values()))[-1]["m"]
ok("artículo 69 del Código de Procedimientos Civiles" in _m and "artículo 3 de la Ley de Justicia Administrativa" in _m,
   "el motivo dice qué se citó y qué es el documento, con su artículo: " + _m[:110] + "…")
_v = S.sellar(_reales["errata_oficial_sic_1157"]["texto"], _reales["errata_oficial_sic_1157"]["docs"])
ok(_v["citas"]["9fdb4299-6b90-5a04-b590-02174fb265a2"][-1]["e"] == "verificada",
   "«propiedad» contra el «propidad (sic)» del texto oficial: literal (la errata es del Diario Oficial)")

# ═══════════════════════════════════════════════════════════════════ 2
print("\n2. Los cinco estados")
A1910 = ley(1, "Código Civil Federal", "Artículo 1910.",
            "[Código Civil Federal | LIBRO CUARTO]\nArtículo 1910.- El que obrando ilícitamente o contra las "
            "buenas costumbres cause daño a otro, está obligado a repararlo, a menos que demuestre que el daño se "
            "produjo como consecuencia de culpa o negligencia inexcusable de la víctima.")
v = veredicto('El artículo 1910 del Código Civil Federal dispone que "el que obrando ilícitamente o contra las '
              'buenas costumbres cause daño a otro, está obligado a repararlo" [Doc ID: ' + uid(1) + ']', A1910)
ok(v["e"] == "verificada" and v["c"] == "literal", "verificada: transcripción literal")
ok(v["m"].startswith("Verificada contra el texto oficial del acervo") and "artículo 1910" in v["m"],
   "y el motivo dice contra qué: " + v["m"])

v = veredicto("Conforme al artículo 1910 del Código Civil Federal, quien cause un daño ilícito debe repararlo "
              "[Doc ID: " + uid(1) + "]", A1910)
ok((v["e"], v["c"]) == ("verificada", "articulo"), "verificada: el artículo y la ley que nombra son los suyos")

v = veredicto('El artículo 1910 del Código Civil Federal dice que "quien actuando con dolo dañe a un tercero '
              'deberá indemnizarlo en todos los casos" [Doc ID: ' + uid(1) + ']', A1910)
ok((v["e"], v["c"]) == ("parcial", "no_encontrada"),
   "parcial: el artículo es el suyo, pero lo entrecomillado no está en su texto")

v = veredicto('El artículo 1910 del Código Civil Federal dispone que "el que obrando ilícitamente o contra las '
              'buenas costumbres cause daño a otro, quedará obligado a pagar una indemnización completa en todos '
              'los casos" [Doc ID: ' + uid(1) + ']', A1910)
ok((v["e"], v["c"]) == ("parcial", "cita_parcial") and "%" in v["m"],
   "parcial: la transcripción coincide sólo en parte (y dice cuánto)")

v = veredicto("El artículo 1916 del Código Civil Federal regula el daño moral [Doc ID: " + uid(1) + "]", A1910)
ok((v["e"], v["c"]) == ("otra", "articulo_distinto"), "otra: se cita el 1916 y el documento es el 1910")

v = veredicto("El artículo 1910 del Código Civil para el Distrito Federal obliga a reparar [Doc ID: " + uid(1) + "]",
              A1910)
ok((v["e"], v["c"]) == ("otra", "ley_distinta"),
   "otra: «Código Civil para el Distrito Federal» no es el Código Civil Federal (otro ámbito)")

v = veredicto("Esto lo dice el artículo 1910 del Código Civil Federal [Doc ID: " + uid(99) + "]", A1910, cual=uid(99))
ok((v["e"], v["c"]) == ("otra", "fuera_de_contexto"), "otra: el Doc ID no está en el contexto")

T_ABANDONADA = tesis(2, "2009817", "P. IX/2015 (10a.)",
                     "RESTRICCIONES CONSTITUCIONALES AL GOCE Y EJERCICIO DE LOS DERECHOS Y LIBERTADES. ADICIONALMENTE "
                     "A QUE SE ENCUENTREN PREVISTAS EN LA CONSTITUCIÓN, DEBEN SER RAZONABLES Y PROPORCIONALES.",
                     instancia="Pleno")
v = veredicto("El Pleno sostuvo esa regla en la tesis P. IX/2015 (10a.), registro 2009817 [Doc ID: " + uid(2) + "]",
              T_ABANDONADA)
ok(v["e"] == "no_vigente", "no vigente: la 2009817 está abandonada según la nota del Semanario")
ok("abandonada" in v["m"] and "P./J. 2/2022" in v["m"], "y el motivo dice por cuál: " + v["m"])

v = veredicto("Ese criterio orienta el análisis del caso [Doc ID: " + uid(1) + "]", A1910)
ok((v["e"], v["c"]) == ("no_verificable", "sin_datos"),
   "no verificable: la frase no transcribe ni identifica la fuente")
ok("no hubo con qué cotejarla" in v["m"], "y no lo dice como reproche")

# ═══════════════════════════════════════════════════════════════════ 3
print("\n3. El principio: acusar sólo con prueba")
CPEUM14 = ley(3, "Constitución Política del Estado Libre y Soberano de Jalisco", "Artículo 14",
              "Artículo 14. Toda persona tiene derecho a la seguridad jurídica.", silo="leyes_jalisco")
v = veredicto("Como manda el artículo 14 constitucional, nadie puede ser privado de sus derechos sin juicio "
              "[Doc ID: " + uid(3) + "]", CPEUM14)
ok(v["e"] != "otra", "«artículo 14 constitucional» con la constitución local: la lectura débil no acusa")

LA174 = ley(4, "MATERIA: amparo", "Artículo 174.",
            "[Ley de Amparo | TÍTULO SEGUNDO | CAPÍTULO II]\nArtículo 174. En la demanda de amparo principal y en "
            "su caso, en la adhesiva el quejoso deberá hacer valer todas las violaciones procesales que estime se "
            "cometieron.")
v = veredicto("El artículo 174 de la Ley de Amparo obliga a hacer valer todas las violaciones procesales "
              "[Doc ID: " + uid(4) + "]", LA174)
ok((v["e"], v["c"]) == ("verificada", "articulo") and "Ley de Amparo" in v["m"],
   "origen «MATERIA: amparo»: la ley se lee de la cabecera del texto")

CNPP = ley(5, "Código Nacional de Procedimientos Penales", "Artículo 327.",
           "[Código Nacional de Procedimientos Penales | TÍTULO VI]\nArtículo 327. Sobreseimiento. El Ministerio "
           "Público, el imputado o su Defensor podrán solicitar al Órgano jurisdiccional el sobreseimiento de una "
           "causa.\nEl sobreseimiento procederá cuando:\nI. El hecho no se cometió;\nII. El hecho cometido no "
           "constituye delito;", silo="procesal_federal")
v = veredicto("El artículo 327, fracción I, del CNPP permite el sobreseimiento [Doc ID: " + uid(5) + "]", CNPP)
ok(v["e"] == "verificada", "la sigla «CNPP» es el Código Nacional de Procedimientos Penales")
v = veredicto("El artículo 327, fracción IX, del CNPP permite el sobreseimiento [Doc ID: " + uid(5) + "]", CNPP)
ok((v["e"], v["c"]) == ("parcial", "fraccion"), "la fracción IX no está en el artículo: parcial")

CCEM = ley(6, "Código Civil del Estado de México", "Artículo 4.102",
           "Artículo 4.102.- El matrimonio debe celebrarse ante los servidores públicos que establece la ley.",
           silo="leyes_edomex")
v = veredicto("El artículo 4.102 del Código Civil del Estado de México regula la celebración [Doc ID: " + uid(6) + "]",
              CCEM)
ok(v["e"] == "verificada", "Estado de México: «4.102» se lee como número (el sello viejo leía «4102»)")
v = veredicto("El artículo 4.1 del Código Civil del Estado de México regula la celebración [Doc ID: " + uid(6) + "]",
              CCEM)
ok((v["e"], v["c"]) == ("otra", "articulo_distinto"), "y «4.1» no es «4.102»")

CPCIVIL = ley(7, "Código de Procedimientos Civiles para el Estado de Jalisco", "Artículo 1",
              "Artículo 1. Sólo puede iniciar un procedimiento judicial quien tenga interés.", silo="leyes_jalisco")
v = veredicto("El artículo 1 del Código Civil del Estado de Jalisco exige interés [Doc ID: " + uid(7) + "]", CPCIVIL)
ok((v["e"], v["c"]) == ("otra", "ley_distinta"), "código sustantivo contra código procesal de la misma materia")

v = veredicto('El artículo 1910 del Código Civil Federal no dice "conforme al artículo 2000 de este código" '
              'sino otra cosa [Doc ID: ' + uid(1) + ']', A1910)
ok(v["c"] != "articulo_distinto", "un «artículo 2000» DENTRO de las comillas no es lo que la respuesta cita")

v = veredicto("La Ley del Seguro Social obliga a reparar el daño [Doc ID: " + uid(1) + "]", A1910)
ok(v["e"] == "no_verificable", "una ley nombrada SIN artículo que no casa no acusa (medido: casi siempre es contexto)")
v = veredicto("El Código Civil Federal obliga a reparar el daño causado [Doc ID: " + uid(1) + "]", A1910)
ok((v["e"], v["c"]) == ("verificada", "ley"), "…y la que casa confirma")

LGE7 = ley(8, "Ley General de Educación", "Artículo 7.",
           "Artículo 7. Corresponde al Estado la rectoría de la educación.\nII. Inclusiva, eliminando toda forma "
           "de discriminación;\nIV. Equitativa;")
LGE146 = ley(9, "Ley General de Educación", "Artículo 146.",
             "Artículo 146. Los particulares podrán impartir educación con autorización o reconocimiento.")
txt = ("La Ley General de Educación, artículo 7, fracción II, dispone que la educación es inclusiva. Por el "
       "artículo 146 de esa ley, esto alcanza a los particulares. [Doc ID: " + uid(8) + "]")
ok((veredicto(txt, LGE7)["e"], veredicto(txt, LGE7)["c"]) == ("parcial", "otro_articulo"),
   "el 7 se nombró antes; pegado a la cita va el 146: parcial")
txt2 = txt.replace("[Doc ID: " + uid(8) + "]", "[Doc ID: " + uid(8) + "] [Doc ID: " + uid(9) + "]")
s = sello_de(txt2, LGE7, LGE146)
ok(s["citas"][uid(8)][0]["e"] == "verificada" and s["citas"][uid(9)][0]["e"] == "verificada",
   "…pero con [7][146] juntos, cada uno responde por lo suyo")

CPEUM107 = ley(10, "Constitución Política de los Estados Unidos Mexicanos", "Art. 107 CPEUM (parte 3)",
               "Artículo 107 (continúa, parte 3 de 7)\na) Contra sentencias definitivas.\nIV. En materia "
               "administrativa el amparo procede.\nV. El amparo contra sentencias definitivas.",
               silo="bloque_constitucional")
CPEUM107b = ley(11, "Constitución Política de los Estados Unidos Mexicanos", "Art. 107 CPEUM (parte 4)",
                "Artículo 107 (continúa, parte 4 de 7)\nX. Los actos reclamados podrán ser objeto de suspensión.",
                silo="bloque_constitucional")
v = veredicto("El artículo 107, fracción III, constitucional prevé el amparo directo [Doc ID: " + uid(10) + "]",
              CPEUM107)
ok(v["e"] == "verificada", "la parte 3 empieza a media fracción III (su «a)»): la III sí está")
v = veredicto("El artículo 107, fracción X, constitucional prevé la suspensión [Doc ID: " + uid(10) + "]", CPEUM107)
ok((v["e"], v["c"]) == ("parcial", "fraccion") and "viene en partes" in v["m"],
   "la fracción X no está en la parte 3: parcial, y lo dice")
s = sello_de("El artículo 107, fracción X, constitucional prevé la suspensión [Doc ID: " + uid(10) + "] [Doc ID: "
             + uid(11) + "]", CPEUM107, CPEUM107b)
ok(s["citas"][uid(10)][0]["e"] == "verificada",
   "…salvo que la parte que sí la trae vaya en el mismo grupo de citas")

v = veredicto('El artículo 107 constitucional dispone que "el amparo se seguirá siempre a instancia de parte '
              'agraviada" [Doc ID: ' + uid(10) + ']', CPEUM107)
ok((v["e"], v["c"]) == ("no_verificable", "fuera_del_fragmento"),
   "lo transcrito que no está en una PARTE del artículo no prueba nada: no verificable")

LARGO = "Artículo 90. Son obligaciones del asesor jurídico:\n" + "\n".join(
    f"{r}. Atender a la víctima en la etapa {i}." for i, r in enumerate(
        ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"], 1)) * 7
EDOMEX90 = ley(12, "Ley de Víctimas del Estado de México", "Artículo 90", LARGO, silo="leyes_edomex")
ok(len(LARGO) >= S.LARGO_PIEZA_ESTATAL, "(una pieza estatal de más de 3,000 caracteres)")
v = veredicto('El artículo 90 de la Ley de Víctimas del Estado de México obliga a "solicitar la separación '
              'inmediata del agresor" [Doc ID: ' + uid(12) + ']', EDOMEX90)
ok(v["e"] == "no_verificable", "pieza estatal larga sin marca: puede ser la primera de varias, no acusa")

FICHA = (uid(13), dict(silo="sentencias_scjn_holdings", origen="Primera Sala — Amparo Directo",
                       ref="SCJN · Primera Sala · 146-2019 · Establece_criterio",
                       texto="Para conceder la suspensión con efectos restitutorios, el juzgador debe ponderar la "
                             "apariencia del buen derecho y el interés social."))
v = veredicto('La Corte sostuvo que "el juzgador debe realizar un análisis simultáneo de los requisitos" '
              '[Doc ID: ' + uid(13) + ']', FICHA)
ok((v["e"], v["c"]) == ("no_verificable", "fuera_del_fragmento") and "ficha de la sentencia" in v["m"],
   "la ficha de una sentencia resume el criterio: lo que no está en ella no se acusa")
v = veredicto('La Corte sostuvo que "el juzgador debe ponderar la apariencia del buen derecho y el interés social" '
              '[Doc ID: ' + uid(13) + ']', FICHA)
ok(v["e"] == "verificada" and v["m"].startswith("Verificada contra la ficha de la sentencia"),
   "y lo que sí está se verifica contra la FICHA, no contra «el texto oficial»")

T_TCC = tesis(14, "2004524", "XIX.1o.A.C.5 C (10a.)",
              "MENORES DE EDAD. SU PARTICIPACIÓN EN EL PROCEDIMIENTO DEBE PREPARARSE.")
v = veredicto("Los criterios de la Suprema Corte señalan que la participación del menor debe prepararse "
              "[Doc ID: " + uid(14) + "]", T_TCC)
ok((v["e"], v["c"]) == ("parcial", "instancia") and "Tribunal Colegiado" in v["m"],
   "una tesis de Colegiado atribuida a la Suprema Corte: parcial")
v = veredicto("Un Tribunal Colegiado sostiene que la participación del menor debe prepararse "
              "[Doc ID: " + uid(14) + "]", T_TCC)
ok(v["c"] != "instancia", "…y atribuida a un Colegiado, no")
v = veredicto("El Tribunal Colegiado que conozca deberá aplicar la tesis XIX.1o.A.C.5 C [Doc ID: " + uid(14) + "]",
              T_TCC)
ok(v["e"] == "verificada", "la clave de la tesis confirma")
v = veredicto("Se invoca el criterio de registro 2004999 sobre menores [Doc ID: " + uid(14) + "]", T_TCC)
ok((v["e"], v["c"]) == ("otra", "registro_distinto"), "otro registro que el del documento: otra")

ACLARADA = tesis(15, "2020000", "I.1o.A.1 A (10a.)", "RUBRO DE PRUEBA.",
                 vigencia={"estado": "aclarada", "etiqueta": "ACLARADA"})
v = veredicto("La tesis I.1o.A.1 A (10a.) lo dice [Doc ID: " + uid(15) + "]", ACLARADA)
ok(v["e"] == "verificada", "una tesis ACLARADA corrige su texto, no su criterio: sigue vigente")
SUPERADA = tesis(16, "2020001", "I.1o.A.2 A (10a.)", "RUBRO DE PRUEBA.",
                 vigencia={"estado": "superada", "etiqueta": "SUPERADA por la 2a./J. 1/2024"})
v = veredicto("La tesis I.1o.A.2 A (10a.) lo dice [Doc ID: " + uid(16) + "]", SUPERADA)
ok(v["e"] == "no_vigente" and "superada" in v["m"], "la vigencia que viaja con el documento también cuenta")

ABROG = ley(17, "Ley Federal de Prueba", "Artículo 5.", "Artículo 5. Texto de prueba.",
            advertencia_vigencia="Ley abrogada el 1 de enero de 2020")
v = veredicto("El artículo 5 de la Ley Federal de Prueba lo dice [Doc ID: " + uid(17) + "]", ABROG)
ok((v["e"], v["c"]) == ("no_vigente", "abrogada"), "ley marcada como abrogada: no vigente")
TRANSITORIO = ley(19, "Ley Federal de Prueba", "Transitorios. Artículo Segundo.",
                  "ARTÍCULO SEGUNDO.- Queda abrogada la Ley Federal Anterior de Prueba, publicada en 1990.")
v = veredicto("El segundo transitorio de la Ley Federal de Prueba lo ordena [Doc ID: " + uid(19) + "]", TRANSITORIO)
ok(v["e"] != "no_vigente", "el transitorio que abroga OTRA ley no hace no vigente a la que lo dice: " + v["e"])

CUAD = (uid(18), dict(silo="bloque_constitucional", origen="Cuadernillo de Jurisprudencia CoIDH No. 13",
                      ref="Corte IDH, Cuadernillo de Jurisprudencia No. 13",
                      texto="[TIPO: cuadernillo] [MATERIA: constitucional]\nLa Corte ha señalado que el recurso "
                            "debe ser efectivo."))
v = veredicto("El artículo 25.1 de la Convención Americana exige un recurso efectivo [Doc ID: " + uid(18) + "]", CUAD)
ok(v["e"] != "otra", "un cuadernillo de la Corte IDH habla DEL artículo 25.1, no lo es: no acusa")

# El mismo texto en otro documento de la consulta.
LA75 = ley(19, "Ley de Amparo", "Artículo 75.", "Artículo 75. En las sentencias que se dicten en los juicios de "
           "amparo, el acto reclamado se apreciará tal como aparezca probado ante la autoridad responsable.")
v = veredicto('Se ha dicho que "el acto reclamado se apreciará tal como aparezca probado ante la autoridad '
              'responsable" [Doc ID: ' + uid(1) + ']', A1910, LA75, cual=uid(1))
ok((v["e"], v["c"]) == ("otra", "en_otro_documento") and "artículo 75 de Ley de Amparo" in v["m"],
   "la transcripción es de OTRO documento de la consulta, y nada confirma el citado: otra")

# ═══════════════════════════════════════════════════════════════════ 4
print("\n4. El formato que lee la pantalla")
txt = ("Primero [Doc ID: " + uid(1).upper() + "]. Luego el artículo 1916 del Código Civil Federal "
       "[Doc ID: " + uid(1) + "]. Y el 1910 del Código Civil Federal [Doc ID: " + uid(1) + "].")
s = sello_de(txt, A1910)
ok(set(s["citas"]) == {uid(1)}, "las claves van en minúsculas")
ok([x["e"] for x in s["citas"][uid(1)]] == ["no_verificable", "otra", "verificada"],
   "una entrada por APARICIÓN, en el orden del texto")
ok(sum(s["resumen"].values()) == 3 and s["resumen"]["otra"] == 1, "el resumen cuenta apariciones")
ok(s["v"] == S.VERSION and isinstance(s["ms"], float), "versión y milisegundos")
ok(set(s["resumen"]) == set(S.ESTADOS), "el resumen trae los cinco estados")
ok(all(set(x) == {"e", "c", "m"} for x in s["citas"][uid(1)]), "cada veredicto: estado, código y motivo")

ALUCINADO = "00000000-0000-4000-8000-00000000000x"
s = sello_de("El artículo 1910 del Código Civil Federal [Doc ID: " + ALUCINADO + "]", A1910,
             reparados={ALUCINADO: uid(1)})
ok(s["citas"][ALUCINADO][0]["e"] == "verificada",
   "un id reparado se sella contra el documento real, bajo la clave que vio la pantalla")

os.environ["SELLO_CITAS"] = "off"
ok(sello_de("El artículo 1910 [Doc ID: " + uid(1) + "]", A1910) is None, "SELLO_CITAS=off: no hay sello")
os.environ["SELLO_CITAS"] = "on"
ok(sello_de("El artículo 1910 [Doc ID: " + uid(1) + "]", A1910) is not None, "SELLO_CITAS=on: sí")
os.environ.pop("SELLO_CITAS")
ok(S.sellar("", {}) is None and S.sellar("Sin citas.", dict([A1910])) is None, "sin texto o sin citas: None")
ok(S.sellar("Algo [Doc ID: " + uid(1) + "]", None)["citas"][uid(1)][0]["c"] == "fuera_de_contexto",
   "sin doc_id_map todo queda fuera del contexto (y no lanza)")


class _Resultado:      # como SearchResult: atributos, no claves
    def __init__(self, **kw):
        self.__dict__.update(kw)


s = S.sellar("Conforme al artículo 1910 del Código Civil Federal [Doc ID: " + uid(1) + "]",
             {uid(1): _Resultado(**A1910[1], registro=None, tesis_num=None)})
ok(s["citas"][uid(1)][0]["e"] == "verificada", "lee documentos con atributos (SearchResult), no sólo dicts")
s = S.sellar("El artículo 3 [Doc ID: " + uid(20) + "] y la tesis [Doc ID: " + uid(21) + "]",
             {uid(20): {"silo": None, "texto": None, "origen": 7}, uid(21): object()})
ok(s is not None and len(s["citas"]) == 2, "documentos rotos: veredicto para cada cita, sin lanzar")
ok("SELLO POR CITA: 2 citas" in S.linea_de_registro(s), "la línea de Render: " + S.linea_de_registro(s).strip())

muchas = " ".join(f"Cita {i} [Doc ID: {uid(1)}]." for i in range(S.CITAS_MAXIMAS + 50))
s = sello_de(muchas, A1910)
ok(sum(s["resumen"].values()) == S.CITAS_MAXIMAS, f"pasadas {S.CITAS_MAXIMAS} citas, el resto no se sella")

largo = S._veredicto("otra", "ley_distinta", "Se cita la Ley " + "de la Materia y sus Anexos " * 40 + "final.")["m"]
ok(len(largo) <= S.MOTIVO_MAXIMO and largo.endswith("…") and not largo.endswith(" …"),
   f"un motivo larguísimo se corta en una palabra ({len(largo)} ≤ {S.MOTIVO_MAXIMO}, con «…»)")
ok(S._veredicto("verificada", "literal", "Corto.")["m"] == "Corto.", "el motivo corto queda tal cual")

# ═══════════════════════════════════════════════════════════════════ 5
print("\n5. El tiempo")
t0 = time.perf_counter()
for caso in CASOS:
    S.sellar(caso["texto"], caso["docs"])
dt = (time.perf_counter() - t0) * 1000 / len(CASOS)
ok(dt < 50, f"casos reales: {dt:.1f} ms por respuesta")

docs = dict([A1910, LA75, CNPP, CCEM, LGE7, LGE146, CPEUM107, CPEUM107b, EDOMEX90, T_TCC, FICHA])
parrafo = ('El artículo 1910 del Código Civil Federal dispone que "el que obrando ilícitamente cause daño a otro '
           'está obligado a repararlo" [Doc ID: {a}]. Según el artículo 327, fracción II, del CNPP '
           '[Doc ID: {b}] y la tesis XIX.1o.A.C.5 C [Doc ID: {c}], «el acto reclamado se apreciará tal como '
           'aparezca probado» [Doc ID: {d}].\n\n')
grande = "".join(parrafo.format(a=uid(1), b=uid(5), c=uid(14), d=uid(19)) for _ in range(60))
t0 = time.perf_counter()
s = S.sellar(grande, docs)
dt = (time.perf_counter() - t0) * 1000
ok(dt < 400, f"respuesta de 240 citas y 11 documentos: {dt:.0f} ms")

patologicas = {
    "comillas sin cerrar": '"' + "palabra " * 2500 + "[Doc ID: " + uid(1) + "]",
    "mil «artículo»": "artículo " * 1200 + "[Doc ID: " + uid(1) + "]",
    "mil «ley de»": "conforme a la ley de " * 600 + "[Doc ID: " + uid(1) + "]",
    "puntos suspensivos": "«" + "... " * 3000 + "» [Doc ID: " + uid(1) + "]",
    "registros": "registro digital: " * 800 + "[Doc ID: " + uid(1) + "]",
    "romanos": "fracción " + "I, " * 3000 + "[Doc ID: " + uid(1) + "]",
}
for nombre, txt in patologicas.items():
    t0 = time.perf_counter()
    s = S.sellar(txt, dict([A1910]))
    dt = (time.perf_counter() - t0) * 1000
    ok(s is not None and dt < 300, f"patológica «{nombre}» ({len(txt):,} car.): {dt:.0f} ms")

# ═══════════════════════════════════════════════════════════════════ 6
print("\n6. El cableado en main.py")
SRC = (AQUI / "main.py").read_text(encoding="utf-8")
ok(SRC.count("import sello_citas as _sc") == 2, "/chat y /chat-sentencia importan el sello")
ok(SRC.count('**({"sello": _sello_por_cita} if _sello_por_cita else {})') == 2,
   "CITATION_META lleva «sello» sólo si hay (compatible hacia atrás) en las dos rutas")
i_texto = SRC.find("_texto_del_sello = content_buffer")
i_rep = SRC.find("content_buffer = repair_hallucinated_uuids(", i_texto)
i_sello = SRC.find("_sc.sellar(_texto_del_sello, doc_id_map, uuid_repair_map, humanize_origen)")
i_val = SRC.find("validation = validate_citations(content_buffer, doc_id_map)", i_sello)
ok(0 < i_texto < i_rep < i_sello < i_val,
   "en /chat se sella el texto SIN reparar, justo después de la reparación y antes de validar")
ok("_sc.sellar(expandir_citas_doc_id(content_buffer), doc_id_map," in SRC,
   "en /chat-sentencia, con las citas agrupadas ya abiertas")

print()
if FALLOS:
    print(f"✗ {len(FALLOS)} FALLO(S):")
    for f in FALLOS:
        print("   ·", f)
    sys.exit(1)
print("✓ TODO PASA — cada cita lleva su sello, y el sello sólo acusa con prueba.")
