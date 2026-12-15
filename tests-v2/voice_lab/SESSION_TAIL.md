# Decisiones en sesión según el momento de consultar el final de voz

## Prerregistro del 15 de diciembre de 2026

**Estado** `proposed` · Sólo laboratorio sintético. Base del evaluador
`b1522e2fbe4ee55511d04e96c2a25ec5baebed96`. Protocolo escrito durante
la adquisición y antes de puntuar este contraste. Se conoce el ensayo
anterior con lectura al final del WAV. La hipótesis es que consultar antes
en la misma adquisición puede conservar evidencia que se pierde al esperar
al segundo pedido. También puede exponer controles o perder aciertos.

### Entradas y población

1. Usar los 360 pares, los cinco márgenes, las políticas `current`, `h90` y
   `subordinate` y el reloj de 80 ms de [PACED_TAIL](PACED_TAIL.md).
   Repetir su validación de banco, caché, fuente, reloj, publicaciones,
   consultas y procedencia. Adquisición declarada
   `716efcd371e94df57fd0105f3786d04c410e1111`. Los archivos no certifican
   qué binario se ejecutó. Fijar externamente por política las huellas
   de captura, informe lateral y consultas al terminar la adquisición.
2. La única fuente de ASR es el ensayo de [pares a 80 ms](PACED_BRAIN.md)
   de `c90f63b74703cb3840de2bd47424aa4ee0ba1b39` con SHA-256 de `run.json`
   `42de9000d7226b76097ccf8d4ddc6bc1fd0236809a69ccbdbd87e0d9350de04a`.
   Verificar sus tres archivos de decisiones, la procedencia de cada
   captura, las posiciones originales y la huella de cada recorte float32
   reconstruido desde el WAV sintético. Conservar texto y puntuaciones de
   la única lectura Turbo sin pistas. No usar respuestas anteriores de Brain.
3. Emparejar por política y **WAV completo** antes de simular. Exigir mismo
   ID, SHA, número, orden, límites, tipo, puntaje, RMS, exclusividad,
   indicador de corte inicial y texto del verificador en cada ordinal.
   El costo de la sombra y la etiqueta histórica del final de voz quedan
   fuera de esa igualdad. No tomar lecturas prestadas de otra política ni
   reordenar, recuperar a medias o sintetizar recortes.
4. Un cambio válido excluye ambas posiciones de ese WAV en esa política.
   Contar por separado cobertura, causas de exclusión y publicaciones
   antiguas y nuevas sin pareja. Si ambos lados carecen de publicaciones,
   conservar los pedidos en el denominador como ausentes. No imputar
   aciertos ni fallos sobre WAV excluidos. No comparar métodos como si
   conservaran la misma población.

### Tratamientos y puntuación

- Comparar `late` con `250` usando exclusivamente las respuestas registradas
  en la **nueva** adquisición al final de cada onda y a los 250 ms previstos
  desde la recepción. Rechazar antes de simular cualquier contradicción
  entre silencio y continuación en las cuatro consultas, en ambos sentidos,
  aun sobre un recorte no emparejado. Los lectores de 0 y 1000 ms sirven
  para ese control. No sustituyen valores ausentes o desconocidos.
- Ejecutar ambos tratamientos con el mismo Brain local en
  `session::synthetic_voice_sessions`, sólo `single`, una casa serial por
  WAV y concurrencia 4 entre ondas. Perfiles simulados `silent`, `turn_off`
  y `turn_on`. Hasta 18 pasadas. Sólo cambia la respuesta de la API simulada
  de continuación. Conservar el guion, el reloj virtual, el orden, la
  identidad de cada paquete y los límites de [sesión](SESSION_BRAIN.md).
  El transporte de prueba usa ceros de igual longitud. Esos ceros no
  intervienen en la observación de silencio.
- Aplicar los criterios de sesión vigentes en la base, incluido el estado
  posterior esperado del doble. Una acción exige `quiet` consultado,
  sin veto, el plan exacto y su confirmación. `unknown` y `continued`
  nunca dan ese crédito. Evaluar las consultas por separado respecto del
  reloj y estado efectivos sin imponerles una consulta de silencio.
- Informar, en total y por margen, política, perfil y posición, aciertos
  de acciones, preguntas y ambos pedidos, ganancias y pérdidas,
  exposiciones, admisiones y efectos en controles, intentos aun con
  denegación, efectos repetidos y dudosos. Conservar las huellas de
  veredicto, respuesta y plan. Alertar ante pérdidas, nuevas exposiciones,
  inconsistencias de estado o cambios de conducta con una secuencia
  idéntica de entradas hasta ese turno. Un cambio en el primer pedido
  puede alterar el estado y la respuesta del segundo.
- Informar las transiciones observadas en la población emparejada,
  incluidas demoras por encima del presupuesto y patrones compatibles con
  caducidad según PACED_TAIL. No interpolar tiempos ni convertir esa
  compatibilidad en prueba causal. El simulador devuelve etiquetas,
  sin reproducir esperas ni medir latencia real.
- Conservar denominadores, decisiones y recibos en un destino nuevo externo
  a Git con sus SHA-256. Si falta evidencia o es incoherente, no publicar
  resultados parciales. No invocar modelos en vivo, dispositivos físicos,
  servicios externos ni datos privados. No habilita promoción, ajustes de
  permisos ni inferencias sobre el uso doméstico.

## Ejecución y lectura del resultado

El prerregistro quedó en `e082bb8347df4d79ccf5ee2fc182c3cf3d9cbb41`.
Esta guía detalla cómo correrlo y cómo leer los desgloses descriptivos.
Requiere un checkout limpio, el entorno de Python del banco y las dependencias
de Cargo ya disponibles. Todos los insumos y el directorio nuevo de salida
deben estar fuera de Git. Usar como `BRAIN` la carpeta de `rc29pb1` con
`run.json` y los tres `*.decisions.jsonl`. Usar los mismos argumentos
del análisis de [PACED_TAIL](PACED_TAIL.md), cambiando el destino a otro
directorio que todavía no exista.

```sh
python -B tests-v2/voice_lab/session_tail.py "$BRAIN" "$OUT" \
  --prior "$PRIOR" --bank "$BANK" --cache "$CACHE" \
  --tune "$TUNE" --guard "$GUARD" \
  --current "$CUR" "$CUR_SHA" "$CUR_SIDE_SHA" "$CUR.tails.jsonl" "$CUR_TAIL_SHA" \
  --h90 "$H90" "$H90_SHA" "$H90_SIDE_SHA" "$H90.tails.jsonl" "$H90_TAIL_SHA" \
  --subordinate "$SUB" "$SUB_SHA" "$SUB_SIDE_SHA" "$SUB.tails.jsonl" "$SUB_TAIL_SHA"
```

El proceso valida las fuentes antes de correr Cargo con `--offline --locked`.
Al terminar vuelve a verificar sus huellas. Reservar el destino lleva a
una publicación atómica de `run.json` con `state=complete` y los archivos
declarados en `artifacts`, o únicamente un informe de error. Código de salida
2 si la comparación no es válida. Un conflicto `quiet` y `continued` en
el mismo recorte queda registrado como `conflicting_tail`.

- Consultar primero `coverage[política].overall` y `by_gap`. Cada unidad
  cuenta ondas, posiciones y publicaciones por separado. `paired` y
  `unpaired` conservan las coberturas anterior y actual.
  `excluded_by_reason` aplica la primera causa entre cantidad, geometría
  y evidencia. `observations` describe las cuatro lecturas de la parte
  emparejada. `coverage.jsonl` conserva las lecturas de todas las ondas.
- Para cada combinación de `profiles[perfil][política]`, elegir `overall`
  o `by_gap[margen]`. En `arms.late` y `arms["250"]` figuran las cuentas
  de `first`, `second`, `total`, `both_requests`, `clips` y `by_tail`.
  `late_to_250` mide ganancias y pérdidas sobre las mismas posiciones.
  En controles, `contacted` cuenta exposiciones. Una publicación que
  toca las dos posiciones cuenta una sola vez en `clips`. Los efectos son
  intentos o cambios en el doble, incluso sin admisión o confirmación.
- Revisar `alerts` y los casos de `cases.jsonl`. Un POST repetido en IDs
  distintos aparece en `same_post_different_id`. Puede tratarse de dos
  pedidos legítimos. Las huellas por turno permiten detectar diferencias
  de conducta con entradas idénticas hasta ese punto. La comparación
  excluye IDs aleatorios de recibos, tiempos de proceso, pico de
  concurrencia y la huella del archivo de entrada de cada tratamiento.
- Como desglose descriptivo adicional, `by_first_change` agrupa cada onda
  emparejada una vez por la primera transición de `late` a `250` que difiere,
  aunque Brain no consulte ese dato. `same` incluye las ondas sin
  publicaciones. El sufijo `_compatible_expiry` usa el criterio de ocho
  segundos de PACED_TAIL. Los sobrepasos del presupuesto se señalan
  aparte. Ninguno de estos grupos altera los criterios de acierto ni
  demuestra por qué cambió una respuesta o si llegaría a tiempo en vivo.
- Los subdirectorios `late` y `250` contienen las decisiones y los recibos
  de cada ejecución. Cada archivo de decisiones conserva el enlace a la
  lectura original en `paired_source.archive` y las huellas de la adquisición
  actual. Sin publicaciones emparejadas se deja el guion vacío, se omite
  esa pasada y se emite la alerta correspondiente.
