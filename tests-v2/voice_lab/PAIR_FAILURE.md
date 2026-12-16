# Pérdidas y efectos en dos pedidos

## Diseño del desglose

Estudio descriptivo del 15 de diciembre de 2026 sobre dos ensayos anteriores.
Se conocen los cero pares acreditados y los cuatro recortes con efectos sin
atribución por método del ensayo con reloj. El diseño precede a la lectura
del nuevo contraste de cierre. No modifica reglas, captura ni permisos.

El generador [flow_pairs_bank.py](flow_pairs_bank.py#L49) elige 24 pares
de pedidos y 48 combinaciones de pedido y control. Repite cada una en 4, 8,
24, 40 y 96 cuadros de 80 ms. Conserva los cuerpos completos al unir las ondas
y registra los intervalos exactos en muestras. Los cuatro contrastes de
[corpus.py](corpus.py#L14) dejan 90 primeras acciones, 30 primeras preguntas
de hora y 120 segundas acciones dentro de los 120 pares de pedidos. Los otros
240 WAV sirven para evaluar controles y pedidos individuales. No sumarlos
como fracasos de dos pedidos.

### Mecanismos que se pueden distinguir

- El capturador de `a8716aee` exige `current.is_none()` al evaluar el disparo
  primario en `crates/nexa-audiod/src/runtime.rs` alrededor de la línea 2297.
  Su prerrollo normal es de 15 cuadros y el cierre en
  `crates/nexa-audiod/src/endpoint.rs` exige silencios de 600 o 650 ms en
  varios caminos. Es plausible que una sola publicación toque dos cuerpos,
  que otro recorte vuelva a tocar una posición o que falte una publicación.
  Los recibos no indican por posición cuántos disparos hubo bajo el umbral,
  dentro de otra captura, bloqueados, incompletos o perdidos en cola.
- En `crates/nexa-audiod/src/command_tail.rs` el observador considera hasta
  24 cuadros y conserva la decisión ocho segundos. El cierre puede ser
  `continued` al aparecer voz o `unknown` al perder evidencia. En
  `crates/nexa-brain/src/pipeline/dispatch.rs` de `c90f63b7`, alrededor de
  las líneas 906 y 1000, el veto de contexto recortado y la consulta de
  continuación son operaciones distintas. [SESSION_TAIL](SESSION_TAIL.md)
  contrasta `late` y `250` sobre la misma adquisición. La etiqueta de cierre
  suministrada puede no ser consultada. Usar la evidencia del recibo.
- Una zona y un recorte se intersectan como intervalos semiabiertos.
  Registrar las muestras compartidas, pérdidas de inicio y fin, ordinales
  competidores y POST de cada publicación. Un POST idéntico al esperado y
  confirmado en el doble puede proceder de una fracción, un recorte mixto
  o de una posición tocada más de una vez. Conservar el efecto y su vínculo
  exacto al recorte. Nunca reasignarlo ni dar crédito por proximidad, texto,
  mejor coincidencia o porque solo uno de los competidores produjo efectos.

### Comparaciones

La unidad primaria es el WAV dentro del método, perfil y tratamiento.
Recalcular la vista con [session_score.py](session_score.py#L139) y sus
reglas de estado posterior. Para cada posición describir el primer obstáculo
observable según el orden explícito del lector. Registrar la coincidencia
léxica del guion independientemente. Una diferencia de palabras no demuestra
el motivo de un rechazo. Los cortes geométricos y los marcados por el sistema
no son intercambiables.

Para pares de pedidos cruzar ambos obstáculos, contar las parejas que aún
satisfacen cada condición necesaria y distinguir si el obstáculo aparece en
la primera posición, la segunda o ambas. Contrastar `late` y `250` únicamente
en los mismos WAV de esa política, separando el estado previo de la segunda
entrega. Las exclusiones conservan su identidad pero no un resultado imputado.
No sumar perfiles, métodos ni márgenes como ensayos independientes.

Las fuentes son el informe fijo
`42de9000d7226b76097ccf8d4ddc6bc1fd0236809a69ccbdbd87e0d9350de04a`
de [PACED_BRAIN](PACED_BRAIN.md), el banco de pares fijado por ese ensayo
y, opcionalmente, el informe de [SESSION_TAIL](SESSION_TAIL.md) en
`ebce4c76a28d1dc3b360cee439f4d94e1ab867d2` con huella externa. Son datos
sintéticos. No se invocan servicios, ASR ni acciones. El análisis no
establece causalidad, ni latencia real, ni una decisión de despliegue.


## Ejecución local

Desde un checkout limpio con el entorno del laboratorio usar directorios
externos a Git y separados. `BRAIN` es el directorio completo de `rc29pb1`.
`BANK` es `rc27pairs1`, incluidos los WAV. `OUT` y `CHECK` son destinos
nuevos. El primer comando permite estudiar únicamente el archivo de base.
El segundo agrega el directorio completo `TAIL` y la huella externa del
`run.json` de esa comparación. La huella comunicada para la primera
ejecución completa de SESSION_TAIL es
`82ea5bf4c776a59bea625da3c5ad48ef6202fe23d35a8e79020af4308334bd9d`.

```sh
S=tests-v2/voice_lab/pair_failure.py
python -B "$S" "$BRAIN" "$BANK" "$OUT"
python -B "$S" "$BRAIN" "$BANK" "$CHECK" --tail "$TAIL" "$TAIL_SHA"
```

El lector comprueba las huellas del banco, las zonas, los WAV, los archivos
de ambos ensayos y la reconstrucción de los recortes de Turbo. Verifica las
entregas simples de sesión y la geometría de la base, sin trasladar créditos
del evaluador anterior. Para `late` y `250` vincula la lectura, la posición,
las consultas y el paquete de cada publicación emparejada. Recalcula los
casos y totales del lector de sesión. El informe fijado por SHA de SESSION_TAIL
es la fuente de exclusiones y tiempos. No se reabre su captura nativa ni se
certifican binarios con este comando. Al final se vuelven a comprobar las
fuentes y entradas. Código 0 con `run.json` y `cases.jsonl` completos o 2
sin publicación parcial. Se imprimen las huellas de ambos archivos.

## Lectura

En `profiles.<perfil>.<método>.<brazo>` consultar `overall` o `by_gap`
según cuadros nominales. `paced` es la adquisición de base. En sus filas
`tail_exclusion` identifica exclusiones si se aportó el contraste. Los
brazos `late` y `250` comparten únicamente la población admitida por
SESSION_TAIL. No se deben restar totales de poblaciones distintas.

- `joint_geometry` y `joint_stage` cruzan primera posición por segunda
  en los WAV de dos pedidos. `pair_first_obstacle` asigna una categoría por
  WAV. Primero exige dos contactos íntegros únicos y respaldo de captura.
  Luego exige etiqueta silenciosa disponible para las acciones y consulta
  efectiva. Finalmente verifica ambas decisiones, recibos y ausencia de
  actividad externa a los cuerpos. Este orden identifica condiciones
  necesarias. Una etiqueta no consultada nunca demuestra que Brain la vetó.
- `first_action_tail_and_decision` separa las primeras acciones íntegras
  según consulta, etiqueta y obstáculo individual. `first_tail_by_second_onset`
  cruza el cierre ofrecido con la distancia en muestras desde el primer
  recorte íntegro hasta la segunda voz. Compara esa distancia con 24 cuadros
  en el eje de la onda. No mide el instante de apertura de la ventana RPC.
- `requests_by_stage_and_script` incluye todos los pedidos, incluso los
  acompañados por controles. Tras la geometría se distingue contexto,
  entrega, lecturas, verificación, error, veto explícito, admisión y modelo.
  Luego se examinan consultas de cierre, POST, confirmación, estado y
  reproducción. Se conservan los aciertos de sesión aunque el texto difiera.
  `lexical` compara palabras normalizadas con la frase de referencia.
- `unresolved_by_shape_and_plan` cuenta recortes sin atribución. La cantidad
  de cuerpos involucrados usa SHA256 y la de POST conserva multiplicidad.
  En `cases.jsonl`, buscar `effects` con `attribution` distinta de
  `unique_action`. `clip` es el ordinal local desde cero. `touch` indica
  muestras comunes, faltantes, coincidencia literal del plan y comprobación
  de sus efectos. `positions.<posición>.contacts` conserva los ordinales
  competidores aun si no actuaron. `posts` distingue lámpara y Cosmos en
  orden. Los POST idempotentes siguen siendo intentos. El campo `credited`
  depende de las reglas de sesión, nunca de la coincidencia léxica o parcial.
  Un efecto parcial puede además tener `competing_contact=true`.
  `unresolved_contacts_by_edge_and_plan` cuenta cada cuerpo tocado y distingue
  pérdida de inicio, final o ambos. `unresolved_negation` conserva por efecto
  los marcadores de negación y verbo de [ISLAND_READS](ISLAND_READS.md).
  Comparan el guion y la lectura. No hay alineación temporal de palabras para
  ubicar una negación en una parte específica del recorte.
- `late_to_250` cruza obstáculos del mismo WAV. `second_whole_changed_prior_state`
  indica un cambio de estado anterior al turno de la segunda posición cuando
  su contacto es íntegro único y hay dos huellas previas presentes y distintas.
  Un estado sin huella en cualquiera de los brazos no cuenta como cambio.
  El orden de publicación puede diferir del
  orden de las posiciones. No se atribuye el cambio automáticamente a la
  primera posición.

Los archivos de diagnóstico conservan identificadores sintéticos, códigos
cerrados, geometría, conteos y huellas SHA256. El protocolo vincula las
entradas, los archivos de decisiones y la comparación opcional. Cada recorte
incluye las huellas de su entrada PCM y del recibo sintético completo.
En los efectos también se conservan huellas del cuerpo sintético tocado,
del paquete de entrada, del plan y de los estados anterior y posterior.
Permiten verificar coincidencias entre ensayos. Los resultados no incluyen
audio, transcripciones, texto libre, respuestas ni los recibos íntegros.


## Cruce opcional de picos y publicaciones

Diseño fijado antes de cruzar las trazas. Se conocen las distribuciones de
geometría y los cuatro efectos parciales que pierden 960 muestras de inicio.
Se toma como referencia el informe sintético `rc32pf1` de
`a1d59864294904dd18876236808cde207b5249a5` con SHA256 de `run.json`
`ee9c7bd1086baa7b9d4bfc61335c8457078c09f9691089027ecd86b8ede06dc6`.
El análisis usa una sola copia por WAV y método, perfil `silent` y brazo
`paced`. Elige la adquisición original, antes de las exclusiones de cierre.
La publicación y los puntajes acústicos son anteriores a la casa simulada.

- Requerir el informe y todos los casos, el banco original con los WAV,
  las tres capturas originales a cadencia real de simulación, el archivo de
  inferencia y el informe auxiliar de H90. Verificar sus huellas y cruzar
  geometría, ordinales y eventos de cada WAV. Reutilizar las validaciones
  de [FLOW_PAIRS](FLOW_PAIRS.md). Ninguna onda ausente se imputa.
- Para cada posición, primaria y banco ordinario se consideran altos desde
  0,40 y 0,55 respectivamente. P12 se registra por separado desde 0,90.
  Usar los valores en coma flotante de 32 bits de la adquisición original.
  Un cuadro alto puede continuar desde antes. Distinguirlo de una subida
  respecto al cuadro inmediatamente anterior. P12 es una medición común
  a los tres métodos y no demuestra que una política la haya utilizado.
- Medición principal en cuadros completos de 1280 muestras dentro de cada
  cuerpo. Registrar cantidad de altos y subidas, y fin del primer cuadro
  correspondiente relativo al inicio del cuerpo. Categorizar presencia alta
  ordinaria, solo P12, ambas o ninguna. Distinguir falta de cuadros.
  Como sensibilidad registrar también los cuadros que tocan los bordes y
  los completos después del cuerpo hasta 24 cuadros de distancia sin invadir
  el siguiente. Estos intervalos son descriptivos. No identifican una
  palabra, un retardo del modelo ni el instante de un disparo.
- Cruzar cada categoría con la geometría de publicación de la misma posición.
  Conservar todos los ordinales de contacto, pérdidas de inicio y fin en
  muestras y efectos sin crédito adicional. Separar señal alta sin contacto,
  contacto parcial, mezcla, duplicación e integridad única. Contar también
  los contactos de cada borde, incluso en una misma posición duplicada.
- Contrastar primera y segunda posición de los 120 WAV de dos pedidos en
  conjunto y por separación. Separar los controles según orden. Mantener
  los contadores sin localización a nivel de WAV. Una ausencia con puntaje
  alto no distingue rechazo, captura ocupada, fin de frase, cola ni verificador.
  Tampoco una ausencia de altos demuestra ausencia de voz o fallo del micrófono.
  No se modifican umbrales, ventanas ni reglas de adjudicación.


### Ejecución e interpretación del cruce

`AUDIT` apunta a `rc32pf1`, `BANK` a `rc27pairs1`, `SCORES` a
`rc27flow1/scores.json` y `CAP` al directorio de capturas de
`rc28fclock1`, incluido `h90.jsonl.cache.json`. `CROSS` debe ser nuevo
y estar separado de las fuentes. Todas las rutas de datos quedan fuera de Git.

```sh
python -B tests-v2/voice_lab/pair_failure_peaks.py \
  "$AUDIT" "$BANK" "$SCORES" "$CROSS" \
  --current "$CAP/current.jsonl" --h90 "$CAP/h90.jsonl" \
  --subordinate "$CAP/subordinate.jsonl"
```

En `run.json`, `protocol` fija el informe, los casos, el banco, el manifiesto,
las zonas, las capturas, el archivo de inferencia y el auxiliar de H90.
El SHA256 esperado de inferencia es
`5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c`.
Se reconstruyen las entradas del decodificador y se verifica la relación de
cada traza con su onda y su archivo de inferencia. El lector utiliza los
recibos ya verificados por el primer informe, sin abrir los archivos de
decisiones de ASR ni reproducir sesiones. Los códigos de salida son los del
lector principal.

- Consultar `groups.requests.overall` y `groups.requests.by_gap`.
  Los grupos `control_first` y `control_last` conservan las posiciones
  físicas, una de las cuales contiene un control. No sumar esas posiciones
  con los pedidos. `joint_high` cruza la primera posición con la segunda
  una sola vez por WAV.
- Bajo `methods.<método>.<posición>`, `high_to_geometry` cruza las categorías
  de señal con el estado de la publicación. `ordinary_only` indica primaria
  o banco altos sin P12 alta. `both` indica evidencia de ambos canales
  ordinario y P12 en el intervalo, incluso en cuadros diferentes.
  `probe_only` indica solo P12 alta, `none` indica ausencia de altos
  y `unobserved` indica falta de cuadros completos. `rise_to_geometry`
  aplica la misma clasificación a las subidas observadas. Un primer cuadro
  alto sin cuadro anterior observable no cuenta como subida.
- `absent_edge_by_after` se limita a posiciones ausentes sin altos interiores
  observables y con al menos un cuadro interior. Cruza los bordes con el
  intervalo posterior. `high_to_contact_edge` y `high_to_effect_edge` cuentan
  contactos y contactos con efecto, respectivamente. El borde `whole` solo
  significa que ese contacto cubre el cuerpo, incluso si otro recorte lo toca
  o si ese mismo contacto toca otra posición. La unidad es el contacto y
  dos posiciones pueden compartir una publicación. No sumar como acciones.
- En cada método, `absent_second_by_first_geometry` cruza la señal del segundo
  cuerpo sin publicación con la geometría de la primera posición.
  `shared_clip` y `unlocated_outcome` cuentan ondas con un recorte mixto y
  ondas con contadores de captura sin localización, respectivamente.
- `cases.jsonl` conserva una fila por WAV, incluidos controles. `signals`
  contiene los conteos y desplazamientos en muestras relativos a cada inicio.
  `methods.<método>.positions.<posición>.contacts` conserva el ordinal
  que permite enlazar la fila de `rc32pf1` con el mismo WAV y método,
  perfil `silent`, brazo `paced`. Las cuentas de efecto se refieren siempre
  al doble de la casa. Ningún pico justifica cambiar la autorización.
