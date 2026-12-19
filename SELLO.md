# El sello por cita (19-dic-2026)

Cada cita de una respuesta del chat lleva un sello que pone **el sistema, no el
modelo**: 0 USD, ninguna llamada a un modelo, milisegundos, y sólo con lo que ya
está en el `doc_id_map` de la consulta. Magnar enlaza la fuente en el chat y
verifica únicamente los documentos que el usuario sube; aquí se coteja cada cita
de cada respuesta.

- Código: `sello_citas.py` (módulo puro, no importa `main`).
- Pruebas: `test_sello_citas.py` con los casos reales anonimizados de
  `datos/sello_citas/casos_reales.json`.
- Interruptor: `SELLO_CITAS` (encendido por omisión; `off`, `0`, `no` o
  `false` lo apagan sin desplegar).
- Pantalla: rama `claude/sello-citas` del frontend (ver «La pantalla»).

## Los cinco estados

| Estado | Lo que dice la ficha | Cuándo |
|---|---|---|
| `verificada` | palomita verde | El Doc ID está en el contexto y algo de lo que dice la frase se comprobó contra el documento: la transcripción está en su texto (`literal`), o casan el artículo y la ley (`articulo`), el registro o la clave de la tesis (`tesis`), la ley nombrada sin artículo (`ley`), el número de asunto de la sentencia (`asunto`) o el párrafo de la Corte IDH (`parrafo`). |
| `parcial` | círculo a medias, ámbar | El documento es el correcto, pero la transcripción coincide sólo en parte (`cita_parcial`); la fracción, el inciso o el párrafo citados no están en el fragmento (`fraccion`, `inciso`, `parrafo`); pegado a la cita va otro artículo (`otro_articulo`, `mencionado`); la transcripción es literal pero de otro artículo o ley (`articulo_distinto`, `ley_distinta`); la clave no es la suya aunque el registro sí (`clave_distinta`); la transcripción está en otro documento de la consulta o en ninguno aunque algo confirma la cita (`en_otro_documento`, `no_encontrada`); o la frase atribuye la tesis a otra instancia (`instancia`). |
| `otra` («Otra ley o no encontrada») | aspa roja | El Doc ID no está en el contexto ni se reparó (`fuera_de_contexto`); la frase nombra otro artículo u otra ley (`articulo_distinto`, `ley_distinta`); la tesis se cita con un registro o una clave que no son los suyos (`registro_distinto`, `clave_distinta`); o la transcripción no está en el documento citado y nada lo confirma (`en_otro_documento`, `no_encontrada`). |
| `no_vigente` | número tachado, gris rojizo | Tesis abandonada, superada, interrumpida… según `datos/vigencia_tesis.json` o la vigencia que viaja con el documento (`vigencia`); ley cuya etiqueta dice «abrogada» (`abrogada`). Las tesis «aclaradas» o con texto sustituido siguen vigentes. |
| `no_verificable` | aro gris | La fuente existe, pero la frase no la transcribe ni la identifica (`sin_datos`), o transcribe algo de un fragmento que no es la unidad oficial entera (`fuera_del_fragmento`). No es un reproche. |

Si chocan dos señales manda la más grave: `otra` > `no_vigente` > `parcial` >
`verificada` > `no_verificable`. Un error interno en una cita la deja en
`no_verificable` con código `error`; `sellar` nunca lanza.

## Cómo decide: acusar sólo con prueba

Un sello que acusa citas buenas enseña al abogado a no hacerle caso. Por eso:

- **Lo que no está en el fragmento sólo acusa si el fragmento es íntegro**: el
  artículo completo, la tesis, el párrafo de la Corte IDH. Las fichas de
  sentencias del acervo resumen el criterio (no transcriben el fallo); la
  «parte 3 de 7» de un artículo, la primera pieza sin marca de un artículo
  estatal de más de 3,000 caracteres, la página de un libro o el resumen de un
  caso de la Corte IDH no lo traen todo. Ahí queda `no_verificable`.
- **Un número de artículo sólo acusa si está en la etiqueta de la cita** (la
  misma oración, a ≤ 260 caracteres del Doc ID sin contar la transcripción) y
  ninguna otra mención de ahí casa. Lo dicho antes en el párrafo sólo confirma.
- **Lo que pertenece a otra cita del mismo grupo no acusa**: «artículos 7 y 146
  [Doc ID del 7] [Doc ID del 146]».
- **Dos leyes son distintas sólo sin lectura benévola**: otra entidad, federal
  contra local, sustantivo contra adjetivo, reglamento contra ley, o ninguna
  palabra en común. «CNPP» y «Código Nacional de Procedimientos Penales» son la
  misma.
- **Lo que va entre comillas es texto de la fuente**: un «artículo 35» transcrito
  no es lo que la respuesta cita.
- **Si algo confirma, lo demás no acusa**: con la transcripción literal o el
  registro correcto, otro identificador en la frase casi siempre habla de otra
  fuente.
- La numeración del Estado de México («4.102», «7.580», «5.3 Bis») se lee como
  número: el sello de correspondencia la leía como «4102» y acusó 31 de 31.
- La abrogación sólo se lee en la etiqueta del documento (aviso de vigencia,
  nombre, referencia), nunca en su texto: un transitorio dice «queda abrogada la
  Ley…» de OTRA ley.

## Umbrales (constantes de `sello_citas.py`)

| Constante | Valor | Por qué |
|---|---|---|
| `UMBRAL_LITERAL` | 0.85 | Cobertura de trigramas de palabras (sin tildes, mayúsculas ni puntuación). Literal = 1.0; la transcripción «modernizada» o recortada sin puntos suspensivos da 0.8–0.9. |
| `UMBRAL_PARCIAL` | 0.40 | Por debajo, una paráfrasis entre comillas: no cuenta como transcripción a medias. |
| `PALABRAS_MIN_TRANSCRIPCION` | 6 | Menos palabras entre comillas es un término («plazo razonable»), no una transcripción. |
| `DISTANCIA_ETIQUETA` | 260 | Lo que está a esa distancia del Doc ID, en la misma oración, puede acusar. |
| `VENTANA_MAXIMA` | 1500 | Hasta dónde se mira hacia atrás para confirmar. |
| `CITAS_MAXIMAS` | 400 | Pasado esto, el resto de las citas de la respuesta no se sella. |
| `LARGO_PIEZA_ESTATAL` | 3000 | Un fragmento estatal así de largo puede ser la primera pieza de un artículo troceado. |
| `MOTIVO_MAXIMO` | 400 | El motivo va en el `title` de la ficha (los de hoy: mediana 109, máximo 212). |

## Dónde corre

- `generate_stream` (`/chat`): después de `expandir_citas_doc_id` y de
  `repair_hallucinated_uuids`, antes de `validate_citations`. Sella el texto
  **tal como salió por el stream** (los ids sin reparar, que son los que ve la
  pantalla) y resuelve los reparados con `uuid_repair_map`. Viaja en
  `CITATION_META["sello"]`, la última clave: la pantalla que no la conoce la
  ignora.
- `/chat-sentencia` (`generate_sentencia_stream`, el chat del redactor de
  sentencias), igual, sin mapa de reparaciones.
- En los registros de Render: `🔏 SELLO POR CITA: N citas · …` (con «SENTENCIA ·»
  en la segunda ruta).
- `main.py` sólo llama a `sello_citas.sellar(...)` en esos dos puntos; un fallo
  se registra y la respuesta sale sin sello.

## Formato

```json
"sello": {
  "v": 1,
  "citas": {"<id tal como se escribió, en minúsculas>": [
    {"e": "verificada", "c": "literal", "m": "Verificada contra el texto oficial del acervo (transcripción literal; artículo 1910, Código Civil Federal)."},
    {"e": "otra", "c": "articulo_distinto", "m": "Se cita el artículo 3, pero el documento es el artículo 2 de la Ley Federal de …"}
  ]},
  "resumen": {"verificada": 1, "parcial": 0, "otra": 1, "no_vigente": 0, "no_verificable": 0},
  "ms": 2.4
}
```

Una entrada por **aparición** de cada id, en el orden del texto: la misma fuente
puede estar bien citada en un párrafo y mal en otro. Los motivos van de usted.

## Medición (18 y 19-dic-2026)

296 respuestas reales del chat (SELECT de sólo lectura sobre `messages`), 257
con citas, **2,861 citas**. Se selló contra las fuentes de su `CITATION_META`
(lo citado), no contra el `doc_id_map` entero, que no se guarda.

| Estado | Citas | % |
|---|---:|---:|
| verificada | 2,378 | 83.1 |
| parcial | 14 | 0.5 |
| otra | 6 | 0.2 |
| no_vigente | 0 | 0.0 |
| no_verificable | 463 | 16.2 |

Por código: verificada = literal 1,800 · artículo 469 · tesis 61 · ley 30 ·
asunto 15 · párrafo 3; no_verificable = sin_datos 456 · fuera_del_fragmento 7;
parcial = instancia 5 · cita_parcial 4 · fracción 4 · en_otro_documento 1;
otra = articulo_distinto 3 · ley_distinta 1 · registro_distinto 1 ·
fuera_de_contexto 1.

Por clase de fuente:

| Clase | Citas | Verificada | Parcial | Otra | No verificable |
|---|---:|---:|---:|---:|---:|
| ley | 1,889 | 1,795 | 8 | 4 | 82 |
| tesis | 600 | 419 | 6 | 1 | 174 |
| sentencia (fichas) | 304 | 137 | – | – | 167 |
| cuadernillo | 28 | 11 | – | – | 17 |
| resumen | 15 | 5 | – | – | 10 |
| doctrina | 15 | 2 | – | – | 13 |
| coidh | 9 | 9 | – | – | – |
| fuera del contexto | 1 | – | – | 1 | – |

Revisión a mano: las 6 «otra» son errores reales (LFPA artículo 3 citado como
2, dos veces; el CPC de San Luis Potosí citado como la Ley de Justicia
Administrativa de ese estado; registro 2019340 por 2027471; el artículo 12 del
Reglamento de la PGJDF citado como 6; un id fuera del contexto). Las 14
«parcial» también lo son. Ninguna «otra» acusa una cita buena en la muestra.

Tiempo: mediana 3.4 ms, p95 13 ms, máximo 22 ms por respuesta. Con un mapa de
~150 documentos (como el `doc_id_map` real): mediana 3.7 ms, p95 35.5 ms,
máximo 47.4 ms. El caso caro son muchas transcripciones que no casan: 40 en una
respuesta, 47.7 ms.

La pantalla, con esas 257 respuestas selladas: 2,859 de 2,859 fichas con sello
llevan el de su aparición, en la burbuja y en la hoja; las 2 apariciones
restantes son ids mal formados que la pantalla no numera como cita (su
veredicto no se ve). Sin la clave `sello`, la burbuja, la hoja, el texto al
copiar, la exportación y la numeración son idénticos byte por byte (257/257).

## La pantalla (frontend, rama `claude/sello-citas`)

- Junto a cada ficha [N], una marca pequeña después del número: ✓ verde
  (verificada), ◐ ámbar (parcial), ✕ roja (otra ley o no encontrada), el número
  tachado en gris rojizo (no vigente) y ○ gris (no verificable). La forma dice
  lo mismo que el color.
- El motivo, de usted, en el `title` de la ficha («Parcial — La transcripción
  coincide sólo en parte con el texto oficial (55%): cotéjela antes de usarla
  como literal.»). Al tocar la ficha —en el teléfono no hay «pasar sobre»— el
  visor de la fuente lo dice arriba, antes que el PDF, con su icono y color.
  «No vigente» en una tesis no se repite: ya lo dice la franja de vigencia.
- En la burbuja del chat y en la hoja del modo documento (cada respuesta del
  dossier con su propio sello).
- El sello no es texto: es un pseudo-elemento CSS más dos atributos de la ficha.
  No entra al copiar, ni al Word (la ficha se vuelve nota al pie), ni al PDF
  (la ficha se rehace sin atributos), ni a la impresión (no carga los estilos y
  `@media print` lo esconde). La cuenta de palabras y el cotejo de registros
  leen la prosa sin los motivos.
- Sin `sello` en `CITATION_META` (respuestas anteriores, `SELLO_CITAS=off`) todo
  se ve como antes.
- Archivos: `src/lib/selloPorCita.ts` (lectura y reparto por aparición),
  `src/lib/idsDeCita.ts` y `src/lib/documento/citas.ts` (las fichas),
  `src/components/SelloDeCita.tsx` (la franja del visor),
  `src/app/globals.css` (las marcas) y
  `comprobaciones/sello_por_cita.mjs` (la comprobación).

## Pruebas

```bash
# API: test_sello_citas.py no importa main ni necesita claves
python test_sello_citas.py
# Las de citas de siempre siguen pasando (con las claves de mentira de las pruebas):
# test_citas_plurales.py, test_cita_en_el_chat.py, test_cita_descabezada.py,
# test_cita_federal_directa.py, test_citas_por_registro_631.py,
# test_fuentes_citadas.py, test_preceptos_citados.py, test_vigencia_tesis.py

# Frontend
npx tsc --noEmit
node --experimental-strip-types comprobaciones/sello_por_cita.mjs
node --experimental-strip-types comprobaciones/redos_pintado.mjs
```

## Lo que falta

- **El modo documento de la API** (`_marcadores_del_sello`, la ruta de
  Consulta y Documento) no se sella todavía: su `CITATION_META` sale sin la
  clave y la hoja se ve como antes.
- **No vigente casi no tiene con qué**: 0 en la muestra. Las tesis dependen de
  `datos/vigencia_tesis.json` (semanal); para leyes no hay metadatos de
  abrogación en el acervo, sólo la palabra en la etiqueta del documento.
- **`en_otro_documento` se midió contra lo citado**, no contra el
  `doc_id_map` entero: en producción, con más documentos a la vista, puede
  encontrar más transcripciones en otro documento de la consulta.
- **Las fichas de sentencias resumen**, no transcriben: lo que se transcribe de
  ellas no se puede cotejar y queda en no verificable (167 de 304).
- **El reparto depende del orden**: la pantalla da a la k-ésima aparición de un
  id el k-ésimo veredicto, y sólo en la forma «[Doc ID: uuid]», la única que la
  API cuenta. Las otras formas que el modelo escribe («[nombre, uuid]», «Doc
  uuid») se numeran sin sello.
- **Las versiones anteriores de la hoja** («volver a una versión») se pintan
  sin sello.
- Falta medirlo en producción una semana con `SELLO_CITAS` encendido: la línea
  `🔏 SELLO POR CITA` de Render da el resumen por respuesta.
