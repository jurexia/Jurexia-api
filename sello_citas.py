#!/usr/bin/env python3
"""EL SELLO POR CITA — cada cita de la respuesta, cotejada contra su fuente (19-dic-2026).

POR QUÉ
-------
Magnar promete «verificar cada respuesta», pero en el chat sólo enlaza la
fuente; su verificación automática —Correcto, Parcial, Incorrecto, No vigente,
Documento no encontrado, No verificado— corre únicamente sobre los documentos
que el usuario sube. Aquí cada cita del chat lleva su sello, y lo pone el
SISTEMA, no el modelo: cero llamadas, cero dólares, milisegundos, con lo que ya
está en el `doc_id_map` de la consulta.

El validador de siempre (`validate_citations`) sólo comprueba que el Doc ID
esté entre los documentos recuperados. El sello de correspondencia
(correspondencia.py) mira el par «artículo, ley» de las atribuciones en
cursiva y nada más, en modo observación. Esto mira cada cita: qué transcribe,
qué artículo, qué ley, qué registro y qué clave nombra la frase, y si la tesis
sigue vigente.

LOS CINCO ESTADOS
-----------------
  verificada      el Doc ID está en el contexto y algo de lo que la frase dice
                  de él se comprobó contra el documento: la transcripción está
                  en su texto, o el artículo y la ley que nombra son los suyos,
                  o el registro o la clave de la tesis son los suyos, o el
                  número de asunto o el párrafo de la sentencia.
  parcial         el documento es el correcto, pero la transcripción coincide
                  sólo en parte; la frase nombra una fracción, un inciso o un
                  párrafo que el fragmento no trae; pegado a la cita va otro
                  artículo; o la frase atribuye la tesis a otra instancia
                  («la Suprema Corte señala…» y la tesis es de un Colegiado).
  otra            «Otra ley o no encontrada»: el Doc ID no está en el contexto
                  (inventado y sin reparar); la frase nombra otro artículo u
                  otra ley que los del documento; la tesis se cita con un
                  registro o una clave que no son los suyos; o la transcripción
                  no está en el documento citado (y sí en otro de la consulta,
                  o en ninguno) y nada más confirma la cita.
  no_vigente      tesis abandonada, superada, interrumpida… según la nota del
                  Semanario (datos/vigencia_tesis.json, vigencia_tesis.py), o
                  ley marcada como abrogada.
  no_verificable  la fuente existe, pero la frase no la transcribe ni la
                  identifica, o lo que transcribe no se puede cotejar (ver
                  abajo): no hubo con qué. NO es un reproche.

Cuando chocan dos señales manda la más grave: otra > no_vigente > parcial >
verificada > no_verificable.

LO QUE NO ESTÁ EN EL FRAGMENTO NO PRUEBA NADA… SALVO QUE EL FRAGMENTO SEA ÍNTEGRO
-------------------------------------------------------------------------------
«La transcripción no está en el documento» sólo acusa si el documento es la
unidad oficial entera: el artículo completo, la tesis, el párrafo de la Corte
IDH. La ficha de una sentencia del acervo RESUME el criterio (no transcribe
el fallo); la «parte 3 de 7» de un artículo largo, la primera pieza sin
marca de un artículo estatal de más de 3,000 caracteres, la página de un
libro o el resumen de un caso de la Corte IDH no lo traen todo. Ahí lo que
no se encuentra queda en no_verificable, con el motivo dicho.

EL PRINCIPIO (el de correspondencia.py, y la razón de casi cada regla)
---------------------------------------------------------------------
Un sello que acusa citas buenas es peor que no tener sello: enseña al abogado
a no hacerle caso, y el sello existe para el día en que la cita SÍ está mal.
Por eso se acusa sólo con prueba positiva:

  · Un número de artículo sólo acusa si está en la ETIQUETA de la cita —lo
    que va pegado al [Doc ID], en la misma oración y a pocos caracteres— y
    ningún otro artículo nombrado ahí coincide. Lo que se dice tres oraciones
    antes sólo puede confirmar, nunca acusar.
  · Dos leyes son «otra» sólo si hay una diferencia que no admite lectura
    benévola: otra entidad, federal contra local, código sustantivo contra
    adjetivo, reglamento contra ley, o ninguna palabra en común. «CNPP» y
    «Código Nacional de Procedimientos Penales» no se parecen y son la misma.
  · Lo que va dentro de comillas es texto de la fuente, no de la respuesta:
    un «artículo 35» transcrito no es lo que la respuesta cita.
  · Si algo confirma la cita (la transcripción es literal, el registro es el
    suyo), un identificador que no casa en otra parte de la frase no acusa:
    casi siempre habla de otra fuente.

Y la numeración del Estado de México («artículo 4.102», «7.580», «5.3 Bis»)
se lee como número, no como dígitos sueltos: el sello de correspondencia
convertía «4.102» en «4102» y acusó 31 de 31 citas en producción
(medido el 19-dic-2026 sobre 296 respuestas reales). Tampoco se toma por ley
el «MATERIA: amparo» que algunas fuentes traen como origen: el nombre de la
ley está en la cabecera del texto («[Ley de Amparo | TÍTULO …]»).

CÓMO LO LEE LA PANTALLA
-----------------------
Viaja dentro de CITATION_META, en la clave "sello" (compatible hacia atrás: la
pantalla que no la conoce la ignora):

    "sello": {
      "v": 1,
      "citas": {"<id tal como se escribió, en minúsculas>":
                   [{"e": "verificada", "c": "articulo", "m": "…"}, …]},
      "resumen": {"verificada": 7, "parcial": 1, "otra": 0, …},
      "ms": 2.4
    }

Una entrada por APARICIÓN del id, en el orden del texto: la ficha [N] número
k de ese id lee la entrada k. Las claves son los ids TAL COMO LOS ESCRIBIÓ EL
MODELO —antes de repararlos—, porque así llegaron a la pantalla por el stream
(los alias de reparación de CITATION_META.sources existen por lo mismo).

SELLO_CITAS=off lo apaga sin desplegar (la clave "sello" deja de viajar y la
pantalla queda como antes). Nada de aquí lanza: si algo falla, `sellar`
devuelve None y la respuesta sale sin sello.
"""
from __future__ import annotations

import os
import re
import time
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import vigencia_tesis as _vig
except Exception:  # pragma: no cover — sin el índice, sin sello de vigencia
    _vig = None

try:
    from correspondencia import SIGLAS as _SIGLAS_CORRESP, sigla_de as _sigla_de
except Exception:  # pragma: no cover
    _SIGLAS_CORRESP, _sigla_de = {}, (lambda s: "")


VERSION = 1
ESTADOS = ("verificada", "parcial", "otra", "no_vigente", "no_verificable")
_GRAVEDAD = {"otra": 4, "no_vigente": 3, "parcial": 2, "verificada": 1, "no_verificable": 0}

# ── Umbrales (calibrados sobre 296 respuestas reales, ver SELLO.md) ─────────
# Cobertura = qué parte de los trigramas de palabras de la transcripción está
# en el texto del documento (sin tildes, sin mayúsculas, sin puntuación). Una
# transcripción literal da 1.0; la que el modelo «moderniza» o acorta sin
# puntos suspensivos baja a 0.8-0.9; una paráfrasis entre comillas, por
# debajo de 0.4.
UMBRAL_LITERAL = 0.85
UMBRAL_PARCIAL = 0.40
# Menos palabras que esto entre comillas es un término («plazo razonable»),
# no una transcripción.
PALABRAS_MIN_TRANSCRIPCION = 6
# La etiqueta de una cita: lo que va pegado al [Doc ID]. Sólo lo que está a
# esta distancia (sin contar la transcripción) puede ACUSAR.
DISTANCIA_ETIQUETA = 260
# Hasta dónde se mira hacia atrás para CONFIRMAR.
VENTANA_MAXIMA = 1500
# Respuestas monstruo: pasado esto, el resto de las citas no se sella.
CITAS_MAXIMAS = 400
# El motivo viaja en el `title` de la ficha y arriba del visor: corto. Los de
# hoy rondan 110 caracteres (máximo medido: 212), pero llevan nombres de ley y
# referencias de la metadata; pasado esto se corta en una palabra, con «…».
MOTIVO_MAXIMO = 400

_JURIS = ("jurisprudencia_nacional", "jurisprudencia_nacional_v2", "jurisprudencia_nacional_v3")

DOC_ID = re.compile(r'\[Doc ID:\s{0,8}+([^\]\s]{1,200}+)\]', re.IGNORECASE)


def activo() -> bool:
    """SELLO_CITAS=off (o 0, no, false) lo apaga sin desplegar."""
    return os.getenv("SELLO_CITAS", "on").strip().lower() not in ("off", "0", "no", "false")


# ═══════════════════════════════════════════════════════════════ texto plano

def _sin_tildes(s: str) -> str:
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def plano(s: str) -> str:
    """Minúsculas, sin tildes, todo lo que no sea letra o dígito → espacio."""
    return re.sub(r"[^a-z0-9]+", " ", _sin_tildes((s or "").lower())).strip()


def _trigramas(palabras: Sequence[str]) -> List[Tuple[str, str, str]]:
    return [(palabras[i], palabras[i + 1], palabras[i + 2]) for i in range(len(palabras) - 2)]


# ═══════════════════════════════════════════════════════════════ la fuente

def _campo(doc: Any, k: str) -> Any:
    if doc is None:
        return None
    if isinstance(doc, dict):
        return doc.get(k)
    return getattr(doc, k, None)


_NUM = r"\d{1,4}(?:\.\d{1,4}){0,2}"
# Encabezado de artículo DENTRO del fragmento: al principio de una línea o tras
# un punto, y seguido de su puntuación de encabezado («Artículo 152.-»,
# «ART. 2896.-», «Artículo 37 (Reglas…)»). La referencia en el cuerpo —«del
# artículo 35 de este código»— no lo es.
_RE_ART_ENCABEZADO = re.compile(
    rf"(?:^|\n|[.;]\s{{1,3}})[ \t>*_\[]*(?:ART[ÍI]CULO|Art[íi]culo|ART\.|Art\.)\s{{0,3}}({_NUM})"
    rf"\s{{0,2}}(?:o\.|°|º)?\s{{0,3}}(?:\.\s{{0,2}}-|\.-|\.|-|–|—|\(|:|\n|bis\b|ter\b|Bis\b|BIS\b)")
_RE_ART_REF = re.compile(rf"(?i)\b(?:art[íi]culo|art\.?|numeral)\s{{0,3}}({_NUM})")
_RE_NUM_INICIAL = re.compile(rf"^\s*(?:\[[^\]\n]{{0,300}}\]\s*)*({_NUM})\s?(?:o\.|°|º)?\s?\.?\s?[-–—]")
_RE_ART_CUERPO = re.compile(rf"(?i)\bart[íi]culos?\s{{0,3}}({_NUM})")
_RE_PARTE = re.compile(r"(?i)\bparte\s+\d+\s+de\s+\d+|\(\s*parte\s+\d+\s*\)")
# Los artículos largos de las leyes estatales se trocean en piezas de ~3,500
# caracteres; las siguientes dicen «(continúa, parte 2 de 4)», la PRIMERA no
# dice nada. Un fragmento estatal así de largo puede ser esa primera pieza.
LARGO_PIEZA_ESTATAL = 3000
_RE_TIPO_LEY = re.compile(
    r"(?i)\b(?:ley|c[óo]digo|constituci[óo]n|reglamento|decreto|estatuto|convenci[óo]n|convenio|pacto|"
    r"tratado|acuerdo|protocolo|declaraci[óo]n|norma|nom-)")
# La cabecera «[Ley de Amparo | TÍTULO …]», detrás de las cajas [MATERIA: …] y [TIPO: …].
_RE_ENCABEZADO_LEY = re.compile(r"^\s*(?:\[(?:MATERIA|TIPO):[^\]\n]{0,80}\]\s*)*\[([^\]|\n]{4,200})")
_RE_NOM = re.compile(r"(?i)\bNOM-\d{3}-[A-Z0-9]{2,8}-\d{4}")


class _Fuente:
    """Lo que el sello necesita saber de un documento, leído una vez."""

    def __init__(self, doc: Any, humanizar: Optional[Callable[[Any], Any]] = None):
        self.doc = doc
        self.silo = str(_campo(doc, "silo") or "")
        self.texto = str(_campo(doc, "texto") or "")
        self.ref = str(_campo(doc, "ref") or "")
        origen = _campo(doc, "origen")
        try:
            origen = humanizar(origen) if (humanizar and origen) else origen
        except Exception:
            pass
        self.origen = str(origen or "")
        self.registro = str(_campo(doc, "registro") or "").strip()
        self.clave = str(_campo(doc, "tesis_num") or "").strip()
        self.clase = self._clase()
        self._plano: Optional[str] = None
        self._tri: Optional[Set[Tuple[str, str, str]]] = None
        self._arts: Optional[Set[str]] = None
        self._ley: Optional[str] = None
        self._voc: Optional[Set[str]] = None
        self._voc_idx: Optional[Dict[Tuple[str, int], List[str]]] = None

    def _clase(self) -> str:
        s = self.silo
        if s in _JURIS or s.startswith("jurisprudencia"):
            return "tesis"
        cabeza = self.origen + " " + self.ref + " " + self.texto[:80]
        if s == "bloque_constitucional" and re.search(r"(?i)cuadernillo|\[TIPO:\s*cuadernillo", cabeza):
            # Los cuadernillos de la Corte IDH viven con la Constitución pero no
            # son normas: hablan DEL artículo 25.1 de la Convención, no lo son.
            return "cuadernillo"
        if s == "bloque_constitucional" and re.search(
                r"(?i)\[TIPO:\s*sentencia_cidh|^\s*CoIDH,\s*Caso|Corte IDH\.[^|\n]{0,120}\bresumen\b", cabeza):
            # El resumen de un caso de la Corte IDH, troceado («parte 5 de 10»).
            return "resumen"
        if (s.startswith("leyes_") or s in ("bloque_constitucional", "procesal_federal", "normas_oficiales")):
            return "ley"
        if s.startswith("sentencias") or "holding" in s or s.startswith("precedente"):
            return "sentencia"
        if s in ("coidh", "doctrina", "boveda"):
            return s
        if self.registro and self.clave:
            return "tesis"
        return "otro"

    # ── texto ──
    @property
    def plano(self) -> str:
        if self._plano is None:
            # «propidad (sic)»: la errata es del texto oficial; el «sic» no se transcribe.
            self._plano = " " + plano(re.sub(r"(?i)\(\s*sic\s*\)", " ", self.texto)) + " "
        return self._plano

    @property
    def vocabulario(self) -> Set[str]:
        if self._voc is None:
            self._voc = set(self.plano.split())
        return self._voc

    def parecidas(self, x: str) -> List[str]:
        """Las palabras del documento con la misma inicial y ±1 de largo: las
        únicas que pueden estar a una letra de `x`."""
        if self._voc_idx is None:
            idx: Dict[Tuple[str, int], List[str]] = {}
            for v in self.vocabulario:
                idx.setdefault((v[:1], len(v)), []).append(v)
            self._voc_idx = idx
        return [v for d in (-1, 0, 1) for v in self._voc_idx.get((x[:1], len(x) + d), ())]

    @property
    def integro(self) -> bool:
        """¿El fragmento es la unidad oficial entera (el artículo, la tesis, el
        párrafo de la sentencia de la Corte IDH)? Sólo entonces «no está en su
        texto» prueba algo. La ficha de una sentencia resume el criterio, la
        página de un libro o la parte 3 de 7 de un artículo no lo traen todo."""
        if self.clase == "ley":
            return self.completo
        return self.clase in ("tesis", "coidh")

    @property
    def trigramas(self) -> Set[Tuple[str, str, str]]:
        if self._tri is None:
            self._tri = set(_trigramas(self.plano.split()))
        return self._tri

    # ── artículos que ES el fragmento ──
    @property
    def articulos(self) -> Set[str]:
        if self._arts is None:
            arts: Set[str] = set()
            for m in _RE_ART_REF.finditer(self.ref):
                arts.add(_base(m.group(1)))
            for m in _RE_ART_ENCABEZADO.finditer(self.texto[:20000]):
                arts.add(_base(m.group(1)))
            m = _RE_NUM_INICIAL.match(self.texto)
            if m:
                arts.add(_base(m.group(1)))
            self._arts = {a for a in arts if a}
        return self._arts

    def menciona_articulo(self, n: str) -> bool:
        return any(_base(m.group(1)) == n for m in _RE_ART_CUERPO.finditer(self.texto[:20000]))

    @property
    def es_parte(self) -> bool:
        return bool(_RE_PARTE.search(self.ref) or _RE_PARTE.search(self.texto[:200]))

    @property
    def completo(self) -> bool:
        """¿El fragmento trae el artículo entero? No si dice ser una parte, ni si
        es una pieza estatal tan larga que puede ser la primera de varias."""
        if self.es_parte:
            return False
        estatal = self.silo.startswith("leyes_") and self.silo != "leyes_federales"
        return not (estatal and len(self.texto) >= LARGO_PIEZA_ESTATAL)

    # ── la ley que ES el fragmento ──
    @property
    def ley(self) -> str:
        if self._ley is None:
            self._ley = _ley_del_documento(self)
        return self._ley

    def nom(self) -> str:
        m = _RE_NOM.search(self.origen) or _RE_NOM.search(self.ref)
        return m.group(0).upper() if m else ""

    # ── lo que se enseña en un motivo ──
    def rotulo(self, tope: int = 90) -> str:
        if self.clase == "tesis":
            partes = [p for p in (self.clave, f"registro {self.registro}" if self.registro else "") if p]
            r = "tesis " + ", ".join(partes) if partes else (self.ref or "otra tesis")
        elif self.clase == "ley" and self.ley:
            arts = sorted(self.articulos, key=_orden_num)
            r = (f"artículo {arts[0]} de " if len(arts) == 1 else "") + self.ley
        else:
            r = self.ref or self.origen or "otro documento"
        r = re.sub(r"\s+", " ", r).strip()
        return r if len(r) <= tope else r[:tope - 1].rstrip(" ,;") + "…"

    def vigencia(self) -> Optional[Dict[str, Any]]:
        if self.clase != "tesis" or _vig is None:
            return None
        try:
            v = _campo(self.doc, "vigencia")
            if isinstance(v, dict) and v.get("estado"):
                # El marcador de CITATION_META trae «etiqueta»; el del índice no.
                return v
            return _vig.de(self.registro) if self.registro else None
        except Exception:
            return None


def _ley_del_documento(f: _Fuente) -> str:
    """El nombre de la ley del fragmento. El origen manda, salvo cuando es un
    marcador («MATERIA: amparo») o no nombra ninguna ley: entonces, la cabecera
    del texto («[Ley de Amparo | TÍTULO …]»)."""
    if f.clase != "ley":
        return ""
    o = re.sub(r"\.(txt|json)$", "", f.origen.strip(), flags=re.I)
    if f.silo == "normas_oficiales":
        return f.nom() or o
    m = _RE_ENCABEZADO_LEY.match(f.texto or "")
    cabecera = m.group(1).strip() if (m and _RE_TIPO_LEY.search(m.group(1))) else ""
    if o and not o.upper().startswith("MATERIA:") and _RE_TIPO_LEY.search(o):
        # «Ley Reglamentaria de las Fracciones I y II del Artículo» es el
        # origen cortado; la cabecera trae el nombre entero.
        if cabecera and len(cabecera) > len(o) and plano(cabecera).startswith(plano(o)):
            return cabecera
        return o
    return cabecera


def _base(n: str) -> str:
    """«4.102» → «4.102»; «0037» → «37». El sufijo (Bis, -C) no entra: un
    sufijo distinto no se acusa."""
    n = (n or "").strip().rstrip(".")
    partes = n.split(".")
    partes[0] = partes[0].lstrip("0") or "0"
    return ".".join(partes)


def _contiene(mayor: str, menor: str) -> bool:
    """«14.4» contiene a «14.4.1»; «13» a «13.1» (párrafo de un tratado).
    «4.1» NO contiene a «4.102»: se compara por tramos, no por caracteres."""
    a, b = mayor.split("."), menor.split(".")
    return len(a) < len(b) and b[:len(a)] == a


def _orden_num(n: str) -> Tuple[float, ...]:
    try:
        return tuple(float(x) for x in n.split("."))
    except Exception:
        return (1e9,)


# ═══════════════════════════════════════════════════════════════ las leyes

_SIGLAS = dict(_SIGLAS_CORRESP)
_SIGLAS.update({
    "cpf": "codigo penal federal",
    "cfpc": "codigo federal de procedimientos civiles",
    "lfpc": "ley federal de proteccion al consumidor",
    "lgra": "ley general de responsabilidades administrativas",
    "lgdnna": "ley general de los derechos de ninas ninos y adolescentes",
    "lgamvlv": "ley general de acceso de las mujeres a una vida libre de violencia",
    "lfta": "ley federal de transparencia y acceso a la informacion publica",
    "lgimh": "ley general para la igualdad entre mujeres y hombres",
    "cpcdmx": "codigo de procedimientos civiles para la ciudad de mexico",
})

_ENTIDADES = (
    ("baja california sur", "baja california sur"), ("baja california", "baja california"),
    ("ciudad de mexico", "ciudad de mexico"), ("distrito federal", "ciudad de mexico"),
    ("cdmx", "ciudad de mexico"), ("estado de mexico", "estado de mexico"),
    ("edomex", "estado de mexico"), ("aguascalientes", "aguascalientes"), ("campeche", "campeche"),
    ("chiapas", "chiapas"), ("chihuahua", "chihuahua"), ("coahuila", "coahuila"), ("colima", "colima"),
    ("durango", "durango"), ("guanajuato", "guanajuato"), ("guerrero", "guerrero"),
    ("hidalgo", "hidalgo"), ("jalisco", "jalisco"), ("michoacan", "michoacan"), ("morelos", "morelos"),
    ("nayarit", "nayarit"), ("nuevo leon", "nuevo leon"), ("oaxaca", "oaxaca"), ("puebla", "puebla"),
    ("queretaro", "queretaro"), ("quintana roo", "quintana roo"), ("san luis potosi", "san luis potosi"),
    ("sinaloa", "sinaloa"), ("sonora", "sonora"), ("tabasco", "tabasco"), ("tamaulipas", "tamaulipas"),
    ("tlaxcala", "tlaxcala"), ("veracruz", "veracruz"), ("yucatan", "yucatan"), ("zacatecas", "zacatecas"),
)
# Palabras que acompañan al nombre de una entidad y no dicen de qué ley se habla.
_PALABRAS_ENTIDAD = {w for e, _ in _ENTIDADES for w in e.split()} | {
    "zaragoza", "ocampo", "ignacio", "llave", "libre", "soberano", "mexico", "ciudad"}

_VACIAS = {"de", "del", "la", "el", "los", "las", "para", "en", "y", "e", "o", "a", "al", "por",
           "sobre", "con", "estado", "estados", "libre", "soberano", "republica", "mexicanos",
           "mexicana", "unidos", "politica", "articulo", "articulos", "art", "fraccion", "parrafo",
           "inciso", "bis", "ter", "vigente", "aplicable", "materia", "reglamentaria", "propio",
           "presente", "dicho", "dicha", "mismo", "misma"}
_AMBITO_PALABRAS = {"federal", "federales", "nacional", "nacionales", "general", "generales",
                    "local", "locales", "estatal", "estatales", "federacion", "entidad", "fuero", "comun"}
_TIPOS = ("codigo", "ley", "constitucion", "reglamento", "decreto", "estatuto", "convencion",
          "convenio", "pacto", "tratado", "acuerdo", "protocolo", "declaracion", "norma", "nom")

_MARCA_FEDERAL = re.compile(r"\b(?<!distrito\s)(federal(es)?|nacional(es)?|de\s+la\s+federacion|"
                            r"estados\s+unidos\s+mexicanos)\b")
_MARCA_LOCAL = re.compile(r"\b(local(es)?|estatal(es)?|del\s+estado|para\s+el\s+estado|de\s+la\s+entidad|"
                          r"distrito\s+federal|ciudad\s+de\s+mexico|cdmx|del\s+fuero\s+comun)\b")

_CPEUM = "constitucion politica de los estados unidos mexicanos"
# «Ley Orgánica», «ley reglamentaria», «código procesal»: dicen qué clase de
# ley es, no cuál. Un nombre que sólo tiene esto no se compara.
_GENERICAS = {"organica", "reglamentaria", "especial", "secundaria", "procesal", "adjetiva",
              "sustantiva", "respectiva", "correspondiente", "materia", "aplicable", "vigente"}


def _singular(w: str) -> str:
    if len(w) > 5 and w.endswith("es") and w[-3] in "lrndz":
        return w[:-2]
    if len(w) > 4 and w.endswith("s"):
        return w[:-1]
    return w


class _Ley:
    """Rasgos de un nombre de ley: tipo, núcleo, entidad y ámbito."""

    def __init__(self, nombre: str, silo: str = "", debil: bool = False):
        self.nombre = re.sub(r"\s+", " ", nombre or "").strip()
        self.debil = debil
        p = plano(self.nombre)
        p = " ".join(_SIGLAS.get(w, w) for w in p.split())
        if re.fullmatch(r"(constitucion|carta magna|constitucion federal|constitucion general"
                        r"(?: de la republica)?)", p):
            p = _CPEUM
        self.p = p
        palabras = p.split()
        self.tipos = [w for w in palabras if w in _TIPOS]
        self.principal = self.tipos[0] if self.tipos else ""
        self.entidad = _entidad(p) or _entidad_del_silo(silo)
        amb = "indefinido"
        f, l = bool(_MARCA_FEDERAL.search(p)), bool(_MARCA_LOCAL.search(p))
        if f and not l:
            amb = "federal"
        elif l and not f:
            amb = "local"
        if amb == "indefinido" and silo:
            if silo.startswith("leyes_") and silo != "leyes_federales":
                amb = "local"
            elif silo in ("leyes_federales", "procesal_federal", "normas_oficiales"):
                amb = "federal"
            elif silo == "bloque_constitucional" and p == _CPEUM:
                amb = "federal"
        self.ambito = amb
        self.nucleo = {_singular(w) for w in palabras
                       if w not in _VACIAS and w not in _TIPOS and w not in _PALABRAS_ENTIDAD
                       and w not in _AMBITO_PALABRAS and len(w) > 2 and not w.isdigit()}
        self.procesal = bool({"procedimiento", "procesal", "proceso", "enjuiciamiento"} & self.nucleo)
        self.distintivo = {w for w in self.nucleo if w not in _GENERICAS}

    def vacia(self) -> bool:
        return not self.principal and not self.nucleo and not self.entidad


def _entidad(p: str) -> Optional[str]:
    for e, canon in _ENTIDADES:
        if re.search(rf"\b{e}\b", p):
            return canon
    return None


def _entidad_del_silo(silo: str) -> Optional[str]:
    if not silo.startswith("leyes_") or silo == "leyes_federales":
        return None
    s = silo[len("leyes_"):].replace("_", " ")
    return {"edomex": "estado de mexico", "cdmx": "ciudad de mexico"}.get(s, _entidad(s))


def comparar_leyes(citada: "_Ley", real: "_Ley") -> Tuple[str, str]:
    """('misma' | 'distinta' | '?', por qué). 'distinta' sólo con prueba."""
    if citada.vacia() or real.vacia():
        return "?", "sin nombre que comparar"
    if citada.debil:
        # «artículo 14 constitucional»: se da por la Constitución federal si
        # el documento lo es; si no, no se acusa por una lectura supuesta.
        return ("misma", "") if (real.principal == "constitucion" and real.ambito != "local") else ("?", "débil")
    # 1. Entidad: la prueba más limpia.
    if citada.entidad and real.entidad and citada.entidad != real.entidad:
        return "distinta", "otra entidad"
    # 2. Federal contra local («Código Civil Federal» no es el del Distrito Federal).
    if (not citada.debil and citada.ambito != "indefinido" and real.ambito != "indefinido"
            and citada.ambito != real.ambito):
        return "distinta", "otro ámbito"
    # 3. Reglamento o constitución contra lo demás.
    for t in ("reglamento", "constitucion"):
        if citada.principal and real.principal and (citada.principal == t) != (real.principal == t):
            if not citada.debil:
                return "distinta", f"{t} contra {real.principal if citada.principal == t else citada.principal}"
    # 4. Tipo distinto y nada en común.
    if (citada.tipos and real.tipos and not (set(citada.tipos) & set(real.tipos))
            and not (citada.nucleo & real.nucleo)):
        return "distinta", "otro instrumento"
    # 5. Núcleo disjunto (salvo que la palabra citada sea la sigla del real).
    if citada.distintivo and real.nucleo and not (citada.nucleo & real.nucleo):
        ini = _sigla_de(real.nombre) or ""
        if any(len(w) >= 4 and (w in ini or ini.startswith(w[:5])) for w in citada.nucleo):
            return "?", "parece una sigla"
        return "distinta", "nada en común"
    # 6. Código sustantivo contra código procesal de la misma materia
    #    («Código Civil» no es el «Código de Procedimientos Civiles»).
    if (citada.principal == real.principal == "codigo" and citada.procesal != real.procesal
            and (citada.nucleo & real.nucleo) & {"civil", "penal", "familiar", "mercantil", "fiscal"}):
        return "distinta", "código sustantivo contra procesal"
    # La misma: lo que la cita dice cabe entero en el nombre del documento.
    if (citada.nucleo <= real.nucleo
            and (not citada.principal or citada.principal == real.principal)
            and (not citada.entidad or citada.entidad == real.entidad)
            and (citada.ambito == "indefinido" or citada.ambito == real.ambito)
            and (citada.nucleo or citada.principal in ("constitucion",) or citada.entidad)):
        return "misma", ""
    return "?", "sin prueba en ningún sentido"


# ═══════════════════════════════════════════════════════════════ menciones

_CONECTORES_LEY = {"de", "del", "la", "el", "los", "las", "y", "e", "para", "por", "sobre", "en",
                   "al", "a", "con", "sin", "su", "sus"}
_LEXICO_LEY = {"codigo", "ley", "civil", "civiles", "penal", "penales", "federal", "local", "locales",
               "estatal", "nacional", "general", "procedimientos", "procesal", "familiar", "familiares",
               "mercantil", "comercio", "trabajo", "amparo", "fiscal", "constitucion", "politica",
               "agraria", "administrativo", "administrativa", "administrativos", "electoral", "vigente",
               "aplicable", "organica", "reglamento", "notarial", "registral", "estado", "federacion"}
_ANAFORA = {"este", "esta", "dicho", "dicha", "ese", "esa", "mismo", "misma", "propio", "propia",
            "aquel", "aquella", "citado", "citada", "referido", "referida", "invocado", "invocada",
            "indicado", "indicada", "mencionado", "mencionada", "tal", "ambos", "ambas"}
_RE_INICIO_LEY = re.compile(
    r"(?i)(?:ley|c[óo]digo|codigo|constituci[óo]n|reglamento|decreto|estatuto|convenci[óo]n|convenio|pacto|"
    r"tratado|acuerdo|protocolo|declaraci[óo]n|carta\s+magna|norma\s+oficial)\b")
_RE_SIGLA = re.compile(r"\b(" + "|".join(sorted((s.upper() for s in _SIGLAS), key=len, reverse=True))
                       + r")\b")
# Con su frontera: sin ella, «fracción II, LFPCA» leía también la fracción «L».
_ROMANO = r"(?-i:[IVXLC]{1,7})(?![A-Za-zÁÉÍÓÚáéíóúÑñ])"
_ORDINAL = (r"(?:primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa]|quint[oa]|sext[oa]|s[ée]ptim[oa]|"
            r"octav[oa]|noven[oa]|d[ée]cim[oa](?:\s+primer[oa]?|\s+segund[oa]|\s+tercer[oa]?)?|"
            r"[uú]ltim[oa]|pen[uú]ltim[oa])")
_ORDINALES = {"primero": 1, "primer": 1, "primera": 1, "segundo": 2, "segunda": 2, "tercero": 3,
              "tercer": 3, "tercera": 3, "cuarto": 4, "cuarta": 4, "quinto": 5, "quinta": 5,
              "sexto": 6, "sexta": 6, "septimo": 7, "septima": 7, "octavo": 8, "octava": 8,
              "noveno": 9, "novena": 9, "decimo": 10, "decima": 10}
# Lo que puede haber entre el número y el nombre de la ley: «, fracción II, del».
_RE_INTERMEDIO = re.compile(
    rf"(?i)(?:\s+|,|;|\(|\)|\by\b|\be\b|\bo\b|"
    rf"\bfracci[oó]n(?:es)?\b|\bfracc?\.|\bfr\.|\bp[áa]rrafos?\b|\bp[áa]rrs?\.|\bincisos?\b|\binc\.|"
    rf"\bapartados?\b|\bap\.|\bbases?\b|\bnumerales?\b|\b{_ORDINAL}\b|\b{_ROMANO}\b|\b[a-z]\)|"
    rf"\b\d{{1,3}}\b|\bbis\b|\bter\b|\bde\s+la\b|\bdel\b|\bde\s+los\b|\bde\s+las\b|\bde\b|"
    rf"\ben\s+relaci[oó]n\s+con\b|\bambos\b)")
_RE_FRACCION = re.compile(rf"(?i)\bfracci[oó]n(?:es)?\s+({_ROMANO}(?:\s*(?:,|y|e|a)\s*{_ROMANO})*)")
_RE_FRACC_ABREV = re.compile(rf"(?i)\b(?:fracc?\.|fr\.)\s*({_ROMANO})")
_RE_INCISO = re.compile(r"(?i)\bincisos?\s+([a-z])\)")
_RE_PARRAFO = re.compile(rf"(?i)\b({_ORDINAL})\s+p[áa]rrafo|\bp[áa]rrafo\s+({_ORDINAL})\b")

_LISTA_NUM = (rf"({_NUM}(?:\s?(?:o\.|°|º))?(?:\s?-\s?[A-Za-z]\b|\s+(?:bis|ter|qu[áa]ter|quinquies)\b)?"
              rf"(?:\s{{0,2}}(?:,|y|e|o|al|a|-|–)\s{{0,2}}{_NUM}(?:\s?(?:o\.|°|º))?"
              rf"(?:\s?-\s?[A-Za-z]\b|\s+(?:bis|ter|qu[áa]ter|quinquies)\b)?){{0,12}})")
_RE_ARTICULO = re.compile(rf"(?i)\b(?:art[íi]culos?|arts?\.|numerales?)\s{{0,3}}{_LISTA_NUM}")
# «el 16», «los 14 y 16»: sólo confirman, y sólo detrás de un «artículo».
_RE_NUM_SUELTO = re.compile(
    rf"(?i)\b(?:el|del|al|los|las|y|e|y\s+el|y\s+del)\s+({_NUM})(?:\s?(?:o\.|°|º))?\b"
    r"(?!\s*(?:%|por\s+ciento|d[ií]as|meses|a[ñn]os|horas|semanas|veces|salarios|unidades|pesos|"
    r"de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)))")


class _Mencion:
    __slots__ = ("ini", "fin", "nums", "rangos", "ley", "fracciones", "incisos", "parrafos", "suelta")

    def __init__(self, ini: int, fin: int):
        self.ini, self.fin = ini, fin
        self.nums: List[str] = []
        self.rangos: List[Tuple[float, float]] = []
        self.ley: Optional[_Ley] = None
        self.fracciones: List[str] = []
        self.incisos: List[str] = []
        self.parrafos: List[int] = []
        self.suelta = False

    def casa(self, arts: Set[str]) -> Optional[str]:
        for n in self.nums:
            if n in arts:
                return n
        for n in self.nums:
            for x in arts:
                if _contiene(x, n) or _contiene(n, x):
                    return x
        for a, b in self.rangos:
            for x in arts:
                try:
                    if a <= float(x) <= b:
                        return x
                except ValueError:
                    pass
        return None


def _leer_lista(lista: str) -> Tuple[List[str], List[Tuple[float, float]]]:
    nums, rangos = [], []
    piezas = re.split(r"\s{0,2}(,|\by\b|\be\b|\bo\b|\bal\b|\ba\b|-(?=\s?\d)|–)\s{0,2}", lista)
    previo, rango = None, False
    for pz in piezas:
        if pz is None:
            continue
        pz = pz.strip()
        if pz.lower() in ("al", "a", "-", "–"):
            rango = True
            continue
        if pz.lower() in (",", "y", "e", "o", ""):
            rango = False
            continue
        m = re.match(_NUM, pz)
        if not m:
            continue
        n = _base(m.group(0))
        if rango and previo is not None:
            try:
                a, b = float(previo), float(n)
                if a < b and b - a <= 400:
                    rangos.append((a, b))
            except ValueError:
                pass
        nums.append(n)
        previo, rango = n, False
    return nums, rangos


def _ley_tras(texto: str, pos: int) -> Tuple[Optional[_Ley], int]:
    """El nombre de la ley que va detrás de un número de artículo, si lo hay.
    Devuelve (ley, posición donde acaba lo leído)."""
    i, tope = pos, min(len(texto), pos + 200)
    while i < tope:
        m = _RE_INTERMEDIO.match(texto, i, tope)
        if not m or m.end() == i:
            break
        i = m.end()
    resto = texto[i:i + 160]
    # «constitucional»: el artículo es de la Constitución federal (lectura débil).
    m = re.match(r"(?i)constitucional(?:es)?\b", resto)
    if m:
        return _Ley(_CPEUM, debil=True), i + m.end()
    m = _RE_SIGLA.match(resto)
    if m:
        return _Ley(m.group(1)), i + m.end()
    m = re.match(r"(?i)(?:la|el|los|las)\s+", resto)
    if m and resto[m.end():].split(" ", 1)[0].lower().strip(",.;") in _ANAFORA:
        return None, i
    if resto.split(" ", 1)[0].lower().strip(",.;") in _ANAFORA:
        return None, i
    m = _RE_INICIO_LEY.match(resto)
    if not m:
        return None, i
    cuerpo = re.split(r"[,;:.()*\[\]\n\"“”«»]|\s(?:que|cuando|donde|si|pues|porque|mientras|"
                      r"conforme|seg[uú]n|en\s+cuanto|el\s+cual|la\s+cual|lo\s+cual)\s", resto, 1)[0]
    palabras, salida = cuerpo.split(), []
    for w in palabras[:16]:
        limpia = w.strip(".,;:()*[]«»\"'")
        if not limpia:
            continue
        pl = plano(limpia)
        if salida and limpia[0].islower() and pl not in _CONECTORES_LEY and pl not in _LEXICO_LEY:
            break
        salida.append(limpia)
    while salida and plano(salida[-1]) in _CONECTORES_LEY:
        salida.pop()
    nombre = " ".join(salida)
    if not nombre:
        return None, i
    # «la ley orgánica invocada», «el código en cita»: remite a otra mención.
    tras = plano(cuerpo[len(" ".join(palabras[:len(salida)])):])[:40].split()
    if tras and (tras[0] in _ANAFORA or tras[:2] == ["en", "cita"] or tras[0] in ("aludida", "aludido")):
        return None, i + len(cuerpo)
    ley = _Ley(nombre)
    # «la ley», «el código», «la ley de la materia», «la Ley Orgánica»: sin
    # nada que la distinga de otra.
    if not ley.distintivo and not ley.entidad and ley.principal not in ("constitucion",):
        return None, i + len(cuerpo)
    return ley, i + len(cuerpo)


def _menciones(texto: str, ini: int, fin: int, excluir: Sequence[Tuple[int, int]]) -> List[_Mencion]:
    """Los artículos que la respuesta nombra entre `ini` y `fin`, fuera de las
    transcripciones (`excluir`)."""
    salida: List[_Mencion] = []

    def dentro(p: int) -> bool:
        return any(a <= p < b for a, b in excluir)

    for m in _RE_ARTICULO.finditer(texto, ini, fin):
        if dentro(m.start()):
            continue
        # «Ley Reglamentaria del artículo 105 constitucional», «…de las
        # Fracciones I y II del Artículo 105»: es el nombre de la ley.
        if re.search(r"(?i)reglamentari[ao]s?\b[^.;:\n]{0,45}$", texto[max(ini, m.start() - 60):m.start()]):
            continue
        men = _Mencion(m.start(), m.end())
        men.nums, men.rangos = _leer_lista(m.group(1))
        men.ley, hasta = _ley_tras(texto, m.end())
        tramo = texto[m.end():min(hasta + 1, m.end() + 200)]
        for f in _RE_FRACCION.finditer(tramo):
            men.fracciones += re.findall(_ROMANO, f.group(1))
        for f in _RE_FRACC_ABREV.finditer(tramo):
            men.fracciones.append(f.group(1))
        men.incisos = [x.lower() for x in _RE_INCISO.findall(tramo)]
        for a, b in _RE_PARRAFO.findall(tramo):
            o = plano(a or b).split()[0]
            if o in _ORDINALES:
                men.parrafos.append(_ORDINALES[o])
        salida.append(men)
    if salida:
        primero = salida[0].ini
        for m in _RE_NUM_SUELTO.finditer(texto, primero, fin):
            if dentro(m.start()) or any(x.ini <= m.start() < x.fin for x in salida):
                continue
            men = _Mencion(m.start(), m.end())
            men.nums = [_base(m.group(1))]
            men.suelta = True
            men.ley, _ = _ley_tras(texto, m.end())
            salida.append(men)
    salida.sort(key=lambda x: x.ini)
    return salida


def _leyes_sueltas(texto: str, ini: int, fin: int, excluir: Sequence[Tuple[int, int]],
                   menciones: Sequence[_Mencion]) -> List[Tuple[int, _Ley]]:
    """Las leyes que la frase nombra SIN número de artículo («la Ley del Seguro
    Social atribuye…», «la LFT dispone…»), fuera de las transcripciones y de
    los nombres que ya van detrás de un artículo."""
    ocupados = list(excluir) + [(m.ini, m.fin + 200) for m in menciones if m.ley is not None]
    salida: List[Tuple[int, _Ley]] = []
    hasta = ini
    candidatos = sorted({m.start() for rx in (_RE_INICIO_LEY, _RE_SIGLA) for m in rx.finditer(texto, ini, fin)})
    for p in candidatos:
        if p < hasta or any(a <= p < b for a, b in ocupados):
            continue
        if p > 0 and (texto[p - 1].isalnum()):
            continue
        ley, h = _ley_tras(texto, p)
        hasta = max(hasta, h)
        if ley is None:
            continue
        if plano(ley.nombre) == "constitucion":
            ley = _Ley(_CPEUM, debil=True)   # «la Constitución» sola puede ser la local
        salida.append((p, ley))
    return salida


# ═══════════════════════════════════════════════════════════════ tesis

_RE_REGISTRO = re.compile(
    r"(?i)\b(?:registro(?:\s{1,4}+digital)?+|reg\.(?:\s{0,3}+digital)?+)\s{0,4}+"
    r"(?:n[uú]m(?:ero)?+\.?+\s{0,4}+)?+[:.]?+\s{0,4}+(\d{6,8})\b")
# Claves de tesis: «P./J. 2/2022», «1a. LXXIII/2013», «2a./J. 30/2007»,
# «VII.2o.C. J/15», «XV.2o.2 K», «I.7o.P.113 P», «PC.I.A. J/12 A».
_RE_CLAVE_SCJN = re.compile(
    r"(?<![A-Za-z0-9])(?:P|1a|2a|3a|4a)\.\s?(?:/\s?J\.\s?|J\.\s?)?(?:\d{1,4}|[IVXLCDM]{1,9})/\d{2,4}")
_RE_CLAVE_TCC = re.compile(
    r"(?<![A-Za-z0-9])(?:PC|PR|[IVXL]{1,5})\.(?:[A-Z0-9]{1,4}o?\.){1,5}\s?(?:J/\s?\d{1,4}|\d{1,4})"
    r"(?:\s?[A-Z]{1,2}\b)?")
_RE_EPOCA = re.compile(r"\(\s*\d{1,2}\s*a\.?\s*\)", re.I)


# Quién emitió la tesis, según la frase: sólo cuando la frase se lo ATRIBUYE
# («según criterio del Tribunal Colegiado», «la Suprema Corte señala que»).
_INSTANCIAS = (
    ("pleno_scjn", r"pleno\s+de\s+la\s+(?:suprema\s+)?corte|pleno\s+de\s+la\s+scjn"),
    ("primera", r"primera\s+sala"),
    ("segunda", r"segunda\s+sala"),
    ("pleno_rc", r"plenos?\s+regional(?:es)?|plenos?\s+de\s+circuito"),
    ("tcc", r"tribunal(?:es)?\s+colegiados?|\btcc\b"),
    ("scjn", r"suprema\s+corte|\bscjn\b|alto\s+tribunal|m[áa]ximo\s+tribunal"),
)
_RE_INSTANCIA = re.compile("|".join(f"(?P<{k}>{rx})" for k, rx in _INSTANCIAS), re.I)
_RE_AUTORIA_ANTES = re.compile(
    r"(?i)(?:criterios?|tesis|jurisprudencias?|precedentes?|seg[uú]n|conforme\s+a|de\s+acuerdo\s+con)"
    r"(?:\s+\w+){0,3}\s+(?:de\s+la|del|de\s+un|de\s+una|de|la|el)?\s*$")
_RE_AUTORIA_DESPUES = re.compile(
    r"(?i)^[^.;:\n]{0,25}?\b(?:ha\s+)?(?:sostenid[oa]|sostuvo|sostienen?|establec(?:i[óo]|en?|ido)|"
    r"resolvi[óo]|resuelto|determin(?:[óo]|ado|a)|señal(?:[óo]|ado|an?)|reconoc(?:i[óo]|ido|en?)|"
    r"consider(?:[óo]|ado|a)|interpret(?:[óo]|ado|a)|precis(?:[óo]|ado|a)|defini(?:[óo]|do)|"
    r"concluy(?:[óo]|e)|concluido|emiti[óo]|dijo|explic(?:[óo]|a)|aclar(?:[óo]|a))\b")
_NOMBRE_INSTANCIA = {"pleno_scjn": "el Pleno de la Suprema Corte", "primera": "la Primera Sala",
                     "segunda": "la Segunda Sala", "pleno_rc": "un Pleno Regional o de Circuito",
                     "tcc": "un Tribunal Colegiado", "scjn": "la Suprema Corte"}


def _instancia_de_tesis(f: "_Fuente") -> Set[str]:
    m = re.search(r"\[INSTANCIA:\s*([^\]\n]+)\]", f.texto[:600])
    i = plano(m.group(1)) if m else ""
    c = f.clave
    if "primera sala" in i or c.startswith("1a."):
        return {"scjn", "primera"}
    if "segunda sala" in i or c.startswith("2a."):
        return {"scjn", "segunda"}
    if "plenos" in i or "pleno regional" in i or "pleno de circuito" in i or c.startswith(("PC.", "PR.")):
        return {"pleno_rc"}
    if i == "pleno" or c.startswith("P."):
        return {"scjn", "pleno_scjn"}
    if "colegiado" in i or (c and re.match(r"\(?[IVXL]+", c)):
        return {"tcc"}
    return set()


def _instancias_atribuidas(texto: str, ini: int, fin: int, excluir: Sequence[Tuple[int, int]]) -> Set[str]:
    salida = set()
    for m in _RE_INSTANCIA.finditer(texto, ini, fin):
        if any(a <= m.start() < b for a, b in excluir):
            continue
        antes, despues = texto[max(ini, m.start() - 60):m.start()], texto[m.end():m.end() + 60]
        if _RE_AUTORIA_ANTES.search(antes) or _RE_AUTORIA_DESPUES.search(despues):
            salida.add(m.lastgroup)
    return salida


def _norm_clave(c: str) -> str:
    c = _RE_EPOCA.sub("", c or "")
    return re.sub(r"[\s.]+", "", c).lower()


def _rx_clave(clave: str) -> Optional["re.Pattern[str]"]:
    n = _norm_clave(clave)
    if len(n) < 4:
        return None
    return re.compile(r"(?<![A-Za-z0-9])" + r"[\s.]{0,2}".join(re.escape(ch) for ch in n)
                      + r"(?![A-Za-z0-9])", re.I)


def _claves_en(texto: str) -> List[str]:
    return [m.group(0) for rx in (_RE_CLAVE_SCJN, _RE_CLAVE_TCC) for m in rx.finditer(texto)]


# ═══════════════════════════════════════════════════════════════ transcripciones

_RE_COMILLAS = re.compile(r"“([^“”]{8,3000}?)”|«([^«»]{8,3000}?)»|\"([^\"]{8,3000}?)\"")
_RE_ELIPSIS = re.compile(r"\s*(?:\.{3}|…|\[\s*(?:\.{3}|…)\s*\]|\(\s*(?:\.{3}|…)\s*\)|\[[^\]\n]{1,40}\])\s*")
_RE_FIN_ORACION = re.compile(r"[.!?][»\"”')\]*_]{0,3}\s+[¿¡«\"“(\[*_]{0,2}[A-ZÁÉÍÓÚÑ]|\n\s*\n")


def _fragmentos(cita: str) -> List[List[str]]:
    cita = re.sub(r"(?m)^\s*>\s?", " ", cita)
    cita = cita.replace("**", " ").replace("__", " ")
    salida = []
    for trozo in _RE_ELIPSIS.split(cita):
        w = plano(trozo).split()
        if len(w) >= 3:
            salida.append(w)
    return salida


def _a_una_letra(a: str, b: str) -> bool:
    """¿Distancia de edición 1 (cambiar, quitar o poner una letra)?"""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def _corregir_erratas(w: List[str], fuente: _Fuente) -> List[str]:
    """La palabra que no está en el documento pero sí a una letra de una que
    está («propiedad» contra el «propidad» del texto oficial) se lee como ésa."""
    voc = fuente.vocabulario
    salida = []
    for x in w:
        if x in voc or len(x) < 6 or x.isdigit():
            salida.append(x)
            continue
        cand = next((v for v in fuente.parecidas(x) if _a_una_letra(x, v)), None)
        salida.append(cand or x)
    return salida


def _cobertura(frags: List[List[str]], fuente: _Fuente) -> float:
    """Qué parte de la transcripción está en el texto del documento. Primero
    el atajo: el fragmento entero como subcadena; si no, trigramas (y, si no
    alcanzan, trigramas con las erratas de una letra corregidas)."""
    total = hits = 0
    texto = fuente.plano
    for w in frags:
        n = len(w) - 2
        total += n
        if (" " + " ".join(w) + " ") in texto:
            hits += n
            continue
        tri = fuente.trigramas
        h = sum(1 for g in _trigramas(w) if g in tri)
        if h < n * UMBRAL_LITERAL and h >= n * UMBRAL_PARCIAL:
            h = max(h, sum(1 for g in _trigramas(_corregir_erratas(w, fuente)) if g in tri))
        hits += h
    return hits / total if total else 0.0


class _Transcripcion:
    __slots__ = ("ini", "fin", "frags", "palabras")

    def __init__(self, ini: int, fin: int, frags: List[List[str]]):
        self.ini, self.fin, self.frags = ini, fin, frags
        self.palabras = sum(len(f) for f in frags)


def _limpiar_hueco(h: str) -> str:
    h = re.sub(r"\*\*?[^*\n]{0,300}?\*\*?", " ", h)
    h = re.sub(r"(?<![A-Za-z0-9])_[^_\n]{0,300}_(?![A-Za-z0-9])", " ", h)
    h = re.sub(r"\([^()\n]{0,300}\)", " ", h)
    h = re.sub(r"[>\-—–]+", " ", h)
    return re.sub(r"\s+", " ", h).strip(" .,;:")


def _transcripciones(texto: str, ini: int, fin: int) -> Tuple[List[_Transcripcion], List[Tuple[int, int]]]:
    """Las transcripciones entre `ini` y `fin` que se atribuyen a la cita que
    está en `fin`, y los tramos de TODAS las comillas (para no leer artículos
    dentro de lo transcrito)."""
    atribuidas, tramos = [], []
    for m in _RE_COMILLAS.finditer(texto, ini, fin):
        tramos.append((m.start(), m.end()))
        cuerpo = next(g for g in m.groups() if g is not None)
        frags = _fragmentos(cuerpo)
        if sum(len(f) for f in frags) < PALABRAS_MIN_TRANSCRIPCION:
            continue
        crudo = texto[m.end():fin]
        hueco = _limpiar_hueco(crudo)
        # El punto que cierra la oración suele ir dentro de las comillas.
        frontera = texto[max(m.start(), m.end() - 3):fin]
        if len(hueco) <= 40 or (len(hueco) <= DISTANCIA_ETIQUETA and not _RE_FIN_ORACION.search(frontera)):
            atribuidas.append(_Transcripcion(m.start(), m.end(), frags))
    return atribuidas, tramos


# ═══════════════════════════════════════════════════════════════ el veredicto

_FEMENINOS = ("ley", "constitucion", "convencion", "declaracion", "norma", "nom", "carta")


def _el(nombre: str) -> str:
    """«la Ley de Amparo», «el Código Civil…»; con su artículo, para los motivos."""
    n = (nombre or "").strip()
    if not n or not n[0].isupper():
        return n
    primera = plano(n).split(" ", 1)[0]
    return ("la " if primera in _FEMENINOS else "el ") + n


def _del(nombre: str) -> str:
    e = _el(nombre)
    return ("del " + e[3:]) if e.startswith("el ") else ("de " + e)


def _veredicto(estado: str, codigo: str, motivo: str) -> Dict[str, str]:
    if len(motivo) > MOTIVO_MAXIMO:
        corte = motivo[:MOTIVO_MAXIMO - 1]
        motivo = (corte.rsplit(" ", 1)[0] if " " in corte else corte).rstrip(" ,;:(") + "…"
    return {"e": estado, "c": codigo, "m": motivo}


_PREFIJO_OK = "Verificada contra el texto oficial del acervo"
_SIN_DATOS = ("La fuente está en el acervo, pero la frase no la transcribe ni la identifica "
              "(artículo, registro o clave): no hubo con qué cotejarla.")
_FUERA = ("Esta cita no corresponde a ningún documento recuperado para la consulta: "
          "no la dé por buena sin revisarla.")

_ESTADO_VIG = {"abandonada": "abandonada", "interrumpida": "interrumpida", "superada": "superada",
               "sustituida": "sustituida", "modificada": "modificada", "sin_efectos": "sin efectos"}


def _motivo_vigencia(v: Dict[str, Any]) -> Optional[str]:
    est = str(v.get("estado") or "")
    if est in ("aclarada", "texto_sustituido"):
        return None                     # corrige el texto, no el criterio
    try:
        etq = v.get("etiqueta") or (_vig.etiqueta(v) if _vig else "")
    except Exception:
        etq = ""
    base = _ESTADO_VIG.get(est, est.replace("_", " ") or "sin vigencia")
    palabra = base + (" en parte" if v.get("parcial") else "")
    # «ABANDONADA por la P./J. 2/2022 (11a.), registro 2024159, desde…»: sin repetir el estado.
    resto = re.sub(rf"(?i)^\s*{re.escape(base)}(?:\s+en\s+parte)?\s*", "", str(etq or "")).strip(" .,;")
    entre = f" ({resto})" if resto else ""
    if v.get("fuente") == "curaduria":
        return (f"Esta tesis está superada en los hechos según la curaduría de Iurexia "
                f"(el Semanario no lo anota){': ' + resto if resto else ''}.")
    return f"Esta tesis aparece como {palabra} en el Semanario{entre}."


def _abrogada(f: _Fuente) -> bool:
    """Sólo lo que dice la ETIQUETA del documento (su aviso de vigencia, su
    nombre, su referencia), nunca su texto: un transitorio dice «queda
    abrogada la Ley…» de OTRA ley, y la que lo dice está vigente."""
    if f.clase != "ley":
        return False
    blob = " ".join([str(_campo(f.doc, "advertencia_vigencia") or ""), f.origen, f.ref])
    return bool(re.search(r"(?i)\babrogad[oa]\b", blob))


_VALOR_ROMANO = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _romano_a_int(r: str) -> int:
    total = 0
    for i, ch in enumerate(r):
        v = _VALOR_ROMANO.get(ch, 0)
        total += -v if i + 1 < len(r) and _VALOR_ROMANO.get(r[i + 1], 0) > v else v
    return total


_RE_ENCABEZADO_FRACCION = re.compile(
    r"(?:^|\n|[.:;,]\s{1,3}|\s{2,})[ \t>*\-•]*([IVXLC]{1,7})\s{0,2}(?:\.|-|–|—|\))")


def _fraccion_en(f: _Fuente, romano: str) -> Optional[bool]:
    """¿El fragmento trae esa fracción? None si no se puede saber.

    Un artículo largo viene en partes («Artículo 107 (continúa, parte 3 de
    7)»), y la parte puede empezar a media fracción: la 3 del 107 abre con el
    «a)» de la fracción III y su primer encabezado es el «IV.». Esa parte
    cubre de la III en adelante, aunque el «III.» esté en la parte 2."""
    t = f.texto
    if re.search(rf"(?i)\bfracci[oó]n(?:es)?\s+(?:[IVXLC]+\s*(?:,|y|e|a)\s*)*{romano}\b", t):
        return True
    encabezados = [m for m in _RE_ENCABEZADO_FRACCION.finditer(t)]
    numeros = {_romano_a_int(m.group(1)) for m in encabezados}
    buscado = _romano_a_int(romano)
    if buscado in numeros:
        return True
    if f.es_parte and re.match(r"(?i)^\s*[^\n]{0,80}\(contin[úu]a", t[:200]):
        # Una pieza que CONTINÚA el artículo (la primera empieza en su encabezado).
        cuerpo = re.sub(r"^\s*[^\n]*\(contin[úu]a[^\n]*\n", "", t[:400], flags=re.I)
        empieza_en_encabezado = bool(re.match(r"\s*[IVXLC]{1,7}\s{0,2}[.\-–—)]", cuerpo))
        if not empieza_en_encabezado:
            if not numeros:
                return None             # sólo la cola de alguna fracción: no se sabe cuál
            if buscado == min(numeros) - 1:
                return True             # la cola de la fracción anterior al primer encabezado
    return False


def _inciso_en(f: _Fuente, letra: str) -> bool:
    return bool(re.search(rf"(?:^|\s|\(){letra}\)", f.texto, re.I))


def _parrafos_de(f: _Fuente) -> int:
    lineas = [l for l in f.texto.split("\n") if l.strip() and not l.strip().startswith("[")]
    return len(lineas)


def _mismo_articulo(a: _Fuente, b: _Fuente) -> bool:
    """¿Dos fragmentos del mismo artículo de la misma ley?"""
    if a.clase != "ley" or b.clase != "ley" or not (a.articulos & b.articulos):
        return False
    if plano(a.ley) == plano(b.ley):
        return True
    return bool(a.ley and b.ley and comparar_leyes(_Ley(a.ley, a.silo), _Ley(b.ley, b.silo))[0] == "misma")


def _motivo_fuera_del_fragmento(f: _Fuente, cob: float) -> str:
    cuanto = (f"coinciden sólo en parte ({round(cob * 100)}%) con" if cob >= UMBRAL_PARCIAL
              else "no están en")
    if f.clase == "sentencia":
        return (f"Esas palabras {cuanto} la ficha de la sentencia en el acervo, que resume el criterio y no "
                f"transcribe el fallo: no hubo con qué cotejarlas. No las cite como literales sin ver la sentencia.")
    if f.clase == "ley":
        return (f"Esas palabras {cuanto} el fragmento recuperado, y el artículo viene en partes: no hubo con "
                f"qué cotejarlas. Revise el texto completo antes de citarlas como literales.")
    return (f"Esas palabras {cuanto} el fragmento recuperado ({f.rotulo(60)}), que no es la obra entera: "
            f"no hubo con qué cotejarlas.")


def _prefijo_ok(f: _Fuente) -> str:
    if f.clase == "sentencia":
        return "Verificada contra la ficha de la sentencia en el acervo"
    if f.clase == "doctrina":
        return "Verificada contra el texto de la obra en el acervo"
    if f.clase == "resumen":
        return "Verificada contra el resumen del caso en el acervo"
    if f.clase == "cuadernillo":
        return "Verificada contra el cuadernillo de jurisprudencia en el acervo"
    if f.clase == "boveda":
        return "Verificada contra el documento de su Bóveda"
    if f.clase == "otro":
        return "Verificada contra el texto del acervo"
    return _PREFIJO_OK


def _inicio_oracion(texto: str, ini: int, pos: int) -> int:
    """Dónde empieza la oración a la que se pega la cita que está en `pos`.
    Si la cita va detrás del punto («…en cualquier tiempo. [Doc ID]»), es la
    oración que ese punto cierra."""
    previo = texto[ini:pos]
    e = len(previo.rstrip(" \t\n*_>"))
    if e and previo[e - 1] in ".!?":
        e -= 1
    corte = ini
    for m in _RE_FIN_ORACION.finditer(previo, 0, e):
        corte = ini + m.start() + 1
    return corte


def _sellar_una(texto: str, pos: int, ini_ventana: int, grupo: List[Optional[_Fuente]],
                fuente: Optional[_Fuente], todas: Dict[str, _Fuente]) -> Dict[str, str]:
    """El veredicto de UNA aparición. `pos`: dónde empieza el [Doc ID] (o el
    primero de su grupo); `ini_ventana`: desde dónde se lee hacia atrás;
    `grupo`: las fuentes de las citas que van juntas con ésta («[Doc ID: a]
    [Doc ID: b]»), ya resueltas (mayúsculas, ids reparados); None si no está."""
    if fuente is None:
        return _veredicto("otra", "fuera_de_contexto", _FUERA)

    problemas: List[Tuple[str, str, str]] = []    # (estado, código, motivo)
    confirma: List[Tuple[str, str]] = []          # (código, detalle)

    # ── 1. Las transcripciones, fragmento a fragmento ─────────────────
    # Cada trozo entre puntos suspensivos se asigna al documento que lo tiene:
    # una oración puede transcribir el artículo 97 y el 138 y citarlos juntos
    # al final, y el 97 no tiene por qué contener lo del 138.
    trans, tramos = _transcripciones(texto, ini_ventana, pos)
    literal = False
    pendiente_no_encontrada = False
    pendiente_otro: Optional[_Fuente] = None
    if trans:
        hermanos = [h for h in grupo if h is not None and h is not fuente]
        propios: List[Tuple[List[str], float]] = []
        for fr in (f for t in trans for f in t.frags):
            c = _cobertura([fr], fuente)
            if c >= UMBRAL_LITERAL:
                propios.append((fr, c))
                continue
            if any(_cobertura([fr], h) >= max(UMBRAL_PARCIAL, c + 0.05) for h in hermanos):
                continue                     # es de la otra fuente del grupo
            otra = next((o for o in todas.values()
                         if o is not fuente and o.texto and _cobertura([fr], o) >= UMBRAL_LITERAL), None)
            if otra is not None and _mismo_articulo(otra, fuente):
                # El artículo largo viene en varios fragmentos («parte 2 de 2»)
                # y la cita apuntó al de al lado: el artículo y la ley son ésos.
                propios.append((fr, 1.0))
            elif otra is not None:
                pendiente_otro = pendiente_otro or otra
            else:
                propios.append((fr, c))
        peso = sum(len(fr) - 2 for fr, _ in propios)
        if peso:
            cob = sum((len(fr) - 2) * c for fr, c in propios) / peso
            if cob >= UMBRAL_LITERAL:
                literal = True
                confirma.append(("literal", "transcripción literal"))
            elif not fuente.integro:
                # La ficha de una sentencia, la parte 3 de 7 de un artículo, la
                # página de un libro: que no lo traiga no prueba que no exista.
                problemas.append(("no_verificable", "fuera_del_fragmento", _motivo_fuera_del_fragmento(fuente, cob)))
            elif cob >= UMBRAL_PARCIAL:
                problemas.append(("parcial", "cita_parcial",
                                  f"La transcripción coincide sólo en parte con el texto oficial "
                                  f"({round(cob * 100)}%): cotéjela antes de usarla como literal."))
            else:
                pendiente_no_encontrada = True
        if literal:
            pendiente_otro = None            # lo suyo está; lo otro era de otra fuente

    # ── 2. La etiqueta: lo pegado al [Doc ID], en la misma oración ────
    corte = _inicio_oracion(texto, ini_ventana, pos)
    largo_trans = sum(t.fin - t.ini for t in trans if t.ini >= corte)
    menciones = _menciones(texto, ini_ventana, pos, tramos)

    def en_etiqueta(men: _Mencion) -> bool:
        return men.ini >= corte and (pos - men.fin - largo_trans) <= DISTANCIA_ETIQUETA

    # ── 3. Leyes: artículo, ley, fracción ─────────────────────────────
    if fuente.clase == "ley":
        arts = fuente.articulos
        real = _Ley(fuente.ley, fuente.silo) if fuente.ley else None
        nom_doc = fuente.nom() if fuente.silo == "normas_oficiales" else ""
        noms = sorted({x.upper() for x in _RE_NOM.findall(texto[corte:pos])})
        if nom_doc and noms:
            if nom_doc in noms:
                confirma.append(("ley", nom_doc))
            elif not literal:
                problemas.append(("otra", "ley_distinta",
                                  f"Se cita la {noms[0]}, pero el documento es la {nom_doc}."))
        evals = []
        for men in menciones:
            n = men.casa(arts) if arts else None
            cmp_ley = comparar_leyes(men.ley, real)[0] if (men.ley and real) else "?"
            evals.append((men, n, cmp_ley, en_etiqueta(men)))
        # «Por el artículo 146 de esa ley… [Doc ID del 7] [Doc ID del 146]»: lo
        # que es de otro documento del MISMO grupo no acusa a éste.
        hermanos_ley = [h for h in grupo
                        if h is not None and h is not fuente and h.clase == "ley"]

        def de_un_hermano(men: _Mencion) -> bool:
            for h in hermanos_ley:
                if men.nums and men.casa(h.articulos) and not (
                        men.ley and h.ley and comparar_leyes(men.ley, _Ley(h.ley, h.silo))[0] == "distinta"):
                    return True
            return False

        conf = [e for e in evals if e[1] and e[2] != "distinta"]
        conf_misma_etq = [e for e in conf if e[3] and e[2] == "misma"]
        contra = [e for e in evals if e[3] and e[2] == "distinta" and not e[0].suelta and not de_un_hermano(e[0])]
        acus = [e for e in evals if e[3] and not e[1] and e[2] != "distinta" and not e[0].suelta
                and not de_un_hermano(e[0])]
        doc_arts = ", ".join(sorted(arts, key=_orden_num)[:3])
        unidad = "numeral" if fuente.silo == "normas_oficiales" else "artículo"
        if contra and not conf_misma_etq:
            men, n, _, _ = contra[-1]
            citado = (f"el {unidad} {', '.join(men.nums[:3])} {_del(men.ley.nombre)}" if men.nums
                      else _el(men.ley.nombre))
            if literal:
                problemas.append(("parcial", "ley_distinta",
                                  f"La transcripción coincide con el texto oficial, pero es {_del(fuente.ley)}, "
                                  f"no {_del(men.ley.nombre)} como dice la cita."))
            else:
                problemas.append(("otra", "ley_distinta",
                                  f"Se cita {citado}, pero el documento es "
                                  f"{('el ' + unidad + ' ' + doc_arts + ' ' + _del(fuente.ley)) if doc_arts else _el(fuente.ley)}."))
        elif conf:
            conf_etq = [e for e in conf if e[3]]
            men, n, cmp_ley, _ = (conf_misma_etq or conf_etq or conf)[-1]
            confirma.append(("articulo", f"{unidad} {n}" + (f", {fuente.ley}" if cmp_ley == "misma" else "")))
            ajenos = [x for e in acus for x in e[0].nums if not fuente.menciona_articulo(x)]
            if ajenos and not conf_etq and not literal:
                # «…Su fracción IV dice X. Por el artículo 146 de esa ley, Y [Doc ID del 7]»:
                # el 7 se nombró antes; lo que va pegado a la cita es otro artículo.
                problemas.append(("parcial", "otro_articulo",
                                  f"El documento es el {unidad} {n}, nombrado antes en el párrafo; el {ajenos[0]} "
                                  f"que la frase nombra junto a la cita no está en él."))
            if not literal:
                hermanos_art = [h for h in grupo
                                if h is not None and h is not fuente and _mismo_articulo(h, fuente)]
                faltan = [r for r in men.fracciones if _fraccion_en(fuente, r) is False
                          and not any(_fraccion_en(h, r) for h in hermanos_art)]
                incisos = [x for x in men.incisos if not _inciso_en(fuente, x)] if fuente.completo else []
                if faltan:
                    problemas.append(("parcial", "fraccion",
                                      f"El artículo {n} es el correcto, pero la fracción {faltan[0]} no está "
                                      f"en el fragmento del acervo que respalda la cita"
                                      f"{'' if fuente.completo else ' (el artículo viene en partes)'}."))
                elif incisos:
                    problemas.append(("parcial", "inciso",
                                      f"El artículo {n} es el correcto, pero el inciso {incisos[0]}) no está "
                                      f"en el fragmento del acervo que respalda la cita."))
                elif men.parrafos and fuente.completo and max(men.parrafos) > _parrafos_de(fuente):
                    problemas.append(("parcial", "parrafo",
                                      f"El artículo {n} es el correcto, pero el fragmento del acervo no "
                                      f"llega al párrafo que se cita."))
        elif acus and arts:
            men = acus[-1][0]
            citado = ", ".join(men.nums[:3]) or "otro"
            if any(fuente.menciona_articulo(x) for x in men.nums):
                problemas.append(("parcial", "mencionado",
                                  f"El documento es el {unidad} {doc_arts}; el {citado} sólo se menciona "
                                  f"en su texto."))
            elif literal:
                problemas.append(("parcial", "articulo_distinto",
                                  f"La transcripción coincide con el texto oficial, pero es del {unidad} "
                                  f"{doc_arts}, no del {citado} que se cita."))
            else:
                problemas.append(("otra", "articulo_distinto",
                                  f"Se cita el {unidad} {citado}, pero el documento es el {unidad} "
                                  f"{doc_arts}{(' ' + _del(fuente.ley)) if fuente.ley else ''}."))
        elif real is not None:
            # Sin número de artículo, la ley nombrada junto a la cita sólo puede
            # CONFIRMAR: «la Ley del Seguro Social atribuye…». Nunca acusa —medido:
            # las leyes sueltas que no casan hablan de otra cosa («conforme a la
            # Constitución y al Código», «el acuerdo reparatorio»).
            sueltas = _leyes_sueltas(texto, corte, pos, tramos, menciones)
            if any(comparar_leyes(l, real)[0] == "misma" for _, l in sueltas):
                confirma.append(("ley", fuente.ley))

    # ── 4. Tesis: registro y clave ────────────────────────────────────
    elif fuente.clase == "tesis":
        ventana, etiqueta = texto[ini_ventana:pos], texto[corte:pos]
        v = fuente.vigencia() or {}
        sustituta = {str(v.get("por_registro") or "")} - {""}
        clave_sust = _norm_clave(str(v.get("por_clave") or ""))
        regs_v = {m.group(1) for m in _RE_REGISTRO.finditer(ventana)}
        regs_e = {m.group(1) for m in _RE_REGISTRO.finditer(etiqueta)} - sustituta
        rx = _rx_clave(fuente.clave) if fuente.clave else None
        clave_ok = bool(rx and rx.search(ventana))
        reg_ok = bool(fuente.registro and fuente.registro in regs_v)
        if reg_ok:
            confirma.append(("tesis", f"registro {fuente.registro}"))
        if clave_ok:
            confirma.append(("tesis", fuente.clave))
        claves_e = [c for c in _claves_en(etiqueta)
                    if _norm_clave(c) not in (_norm_clave(fuente.clave), clave_sust)]
        if regs_e and fuente.registro and not reg_ok and not clave_ok and not literal:
            problemas.append(("otra", "registro_distinto",
                              f"Se cita el registro {sorted(regs_e)[0]}, pero el documento es la tesis de "
                              f"registro {fuente.registro}."))
        elif claves_e and fuente.clave and not clave_ok:
            if reg_ok or literal:
                problemas.append(("parcial", "clave_distinta",
                                  f"La tesis es la correcta, pero la clave citada ({claves_e[-1]}) no es la "
                                  f"suya ({fuente.clave})."))
            else:
                problemas.append(("otra", "clave_distinta",
                                  f"Se cita la tesis {claves_e[-1]}, pero el documento es la {fuente.clave}"
                                  f"{(', registro ' + fuente.registro) if fuente.registro else ''}."))
        elif not (reg_ok or clave_ok or literal):
            # «Según criterio del Tribunal Colegiado… [Doc ID de una tesis de la
            # Primera Sala]»: quién la emitió importa (obliga o no). Sólo si la
            # frase atribuye UNA instancia y ninguna tesis del grupo es de ella.
            propia = _instancia_de_tesis(fuente)
            dichas = _instancias_atribuidas(texto, corte, pos, tramos)
            if propia and len(dichas) == 1:
                dicha = next(iter(dichas))
                grupo_ok = any(dicha in _instancia_de_tesis(h) for h in grupo
                               if h is not None and h.clase == "tesis")
                if dicha not in propia and not grupo_ok:
                    de_quien = _NOMBRE_INSTANCIA["primera" if "primera" in propia else "segunda" if "segunda" in propia
                                                 else "pleno_scjn" if "pleno_scjn" in propia else next(iter(propia))]
                    problemas.append(("parcial", "instancia",
                                      f"Esta tesis es de {de_quien}, no de {_NOMBRE_INSTANCIA[dicha]} como dice la "
                                      f"frase: revise a quién se atribuye el criterio."))

    # ── 5. Sentencias y Corte IDH: lo que las identifica ──────────────
    elif fuente.clase == "sentencia":
        ident = re.sub(r"\b0+(\d)", r"\1", re.sub(r"\s?[-/]\s?", "/", fuente.ref + " " + fuente.origen))
        for m in re.finditer(r"\b(\d{1,6})\s?[/-]\s?((?:19|20)\d{2})\b", texto[corte:pos]):
            par = f"{int(m.group(1))}/{m.group(2)}"
            if re.search(rf"(?<!\d){re.escape(par)}(?!\d)", ident):
                confirma.append(("asunto", f"asunto {par}"))
                break
    elif fuente.clase == "coidh":
        par = str(_campo(fuente.doc, "parrafo") or "").strip()
        citados = re.findall(r"(?i)\bp[áa]rr(?:afos?|s?\.)\s*(\d{1,4}(?:\s*(?:,|y|a|-|–)\s*\d{1,4})*)",
                             texto[corte:pos])
        if par and citados:
            nums: Set[str] = set()
            for c in citados:
                ns, rs = _leer_lista(c)
                nums.update(ns)
                if par.isdigit() and any(a <= float(par) <= b for a, b in rs):
                    nums.add(par)
            if par in nums:
                confirma.append(("parrafo", f"párrafo {par}"))
            elif not literal and nums:
                problemas.append(("parcial", "parrafo",
                                  f"Se cita el párrafo {sorted(nums, key=_orden_num)[0]}, pero el fragmento "
                                  f"del acervo es el párrafo {par}."))

    # ── 6. La transcripción que no está en el documento citado ────────
    if pendiente_otro is not None:
        if confirma:
            problemas.append(("parcial", "en_otro_documento",
                              f"El documento es el correcto, pero la transcripción no es suya: esas palabras "
                              f"están en otro documento de la consulta ({pendiente_otro.rotulo()})."))
        else:
            problemas.append(("otra", "en_otro_documento",
                              f"La transcripción está en otro documento de la consulta "
                              f"({pendiente_otro.rotulo()}), no en el citado."))
    if pendiente_no_encontrada:
        if confirma:
            problemas.append(("parcial", "no_encontrada",
                              "El documento es el correcto, pero la transcripción no aparece en su texto "
                              "oficial: no la copie como literal."))
        else:
            problemas.append(("otra", "no_encontrada",
                              "La transcripción no aparece en el documento citado ni en los demás de la "
                              "consulta."))

    # ── 7. Vigencia ───────────────────────────────────────────────────
    v = fuente.vigencia()
    mv = _motivo_vigencia(v) if v else None
    if mv:
        problemas.append(("no_vigente", "vigencia", mv))
    elif _abrogada(fuente):
        problemas.append(("no_vigente", "abrogada", "Esta ley aparece como abrogada en el acervo."))

    if problemas:
        estado, codigo, motivo = max(problemas, key=lambda p: _GRAVEDAD[p[0]])
        return _veredicto(estado, codigo, motivo)
    if confirma:
        detalle = "; ".join(dict.fromkeys(d for _, d in confirma))
        return _veredicto("verificada", confirma[0][0], f"{_prefijo_ok(fuente)} ({detalle}).")
    return _veredicto("no_verificable", "sin_datos", _SIN_DATOS)


def _resolver(cid: str, doc_id_map: Dict[str, Any], reparados: Dict[str, str],
              minus: Dict[str, str]) -> Optional[str]:
    if cid in doc_id_map:
        return cid
    real = minus.get(cid.lower())
    if real:
        return real
    rep = reparados.get(cid) or reparados.get(cid.lower())
    if rep and (rep in doc_id_map or rep.lower() in minus):
        return rep if rep in doc_id_map else minus[rep.lower()]
    return None


def sellar(texto: str, doc_id_map: Optional[Dict[str, Any]], reparados: Optional[Dict[str, str]] = None,
           humanizar: Optional[Callable[[Any], Any]] = None) -> Optional[Dict[str, Any]]:
    """El sello de cada cita de `texto` contra los documentos de `doc_id_map`.

    `texto`: la respuesta con las citas ya en singular (expandir_citas_doc_id)
    y SIN reparar —los ids como los vio la pantalla—. `reparados`: {id
    citado: id real} de repair_hallucinated_uuids. `humanizar`: el
    humanize_origen de main, para que el origen crudo («JSON_QRO_CC_QRO»)
    se lea como ley.

    Devuelve el bloque "sello" de CITATION_META, o None si no hay citas, si
    está apagado o si algo falló. Nunca lanza."""
    t0 = time.perf_counter()
    try:
        if not activo() or not texto:
            return None
        mapa = doc_id_map or {}
        rep = reparados or {}
        minus = {str(k).lower(): k for k in mapa}
        apariciones = [(m.start(), m.end(), m.group(1)) for m in DOC_ID.finditer(texto)][:CITAS_MAXIMAS]
        if not apariciones:
            return None
        fuentes: Dict[str, _Fuente] = {}

        def fuente_de(cid: str) -> Optional[_Fuente]:
            real = _resolver(cid, mapa, rep, minus)
            if real is None:
                return None
            if real not in fuentes:
                fuentes[real] = _Fuente(mapa[real], humanizar)
            return fuentes[real]

        # Las fuentes de toda la consulta, para «la transcripción está en otro».
        todas: Dict[str, _Fuente] = {}
        for k, d in mapa.items():
            todas[k] = fuentes.get(k) or _Fuente(d, humanizar)
            fuentes.setdefault(k, todas[k])

        citas: Dict[str, List[Dict[str, str]]] = {}
        resumen = {e: 0 for e in ESTADOS}
        ini_ventana = 0
        i = 0
        while i < len(apariciones):
            # El grupo: citas seguidas, sin más que espacios, comas o «y» entre ellas.
            j = i
            while (j + 1 < len(apariciones)
                   and re.fullmatch(r"[\s,;]*(?:y|e)?[\s,;]*", texto[apariciones[j][1]:apariciones[j + 1][0]])):
                j += 1
            grupo = apariciones[i:j + 1]
            ini = max(ini_ventana, grupo[0][0] - VENTANA_MAXIMA)
            # La ventana no cruza un salto de párrafo… salvo que lo de después
            # sea sólo la atribución («— *Artículo 5, Ley X*»).
            previo = texto[ini:grupo[0][0]]
            cortes = [m.end() for m in re.finditer(r"\n[ \t>]*\n", previo)]
            elegido = None
            for k, c in reversed(list(enumerate(cortes))):
                if len(_limpiar_hueco(previo[c:])) > 60:
                    elegido = k
                    break
            if elegido is not None:
                # «El artículo 5 dispone:» + la transcripción en su párrafo:
                # el párrafo que acaba en dos puntos va con el siguiente.
                c = cortes[elegido]
                if previo[:c].rstrip(" \t\n>").endswith(":"):
                    c = cortes[elegido - 1] if elegido > 0 else 0
                ini = ini + c
            del_grupo = [fuente_de(g[2]) for g in grupo]
            for k, (a, b, cid) in enumerate(grupo):
                try:
                    ver = _sellar_una(texto, grupo[0][0], ini, del_grupo, del_grupo[k], todas)
                except Exception as e:  # una cita rara no tumba las demás
                    ver = _veredicto("no_verificable", "error", _SIN_DATOS)
                    print(f"   ⚠️ SELLO POR CITA: una cita falló ({type(e).__name__}: {e})")
                citas.setdefault(cid.lower(), []).append(ver)
                resumen[ver["e"]] += 1
            ini_ventana = grupo[-1][1]
            i = j + 1
        return {"v": VERSION, "citas": citas, "resumen": resumen,
                "ms": round((time.perf_counter() - t0) * 1000, 1)}
    except Exception as e:
        print(f"   ⚠️ SELLO POR CITA falló (no fatal): {type(e).__name__}: {e}")
        return None


def linea_de_registro(sello: Optional[Dict[str, Any]]) -> str:
    """Una línea para los registros de Render: «12 citas · 9 verificadas, …»."""
    if not sello:
        return ""
    r = sello.get("resumen") or {}
    total = sum(r.values())
    nombres = {"verificada": "verificadas", "parcial": "parciales", "otra": "otra ley o no encontradas",
               "no_vigente": "no vigentes", "no_verificable": "no verificables"}
    partes = [f"{r[e]} {nombres[e]}" for e in ESTADOS if r.get(e)]
    return f"   🔏 SELLO POR CITA: {total} citas · {', '.join(partes)} ({sello.get('ms')} ms)"
