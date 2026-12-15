# Dos entradas sintéticas en una misma inferencia continua

## Prerregistro del 15 de diciembre de 2026

Medir si una sola pasada de Silero, banco habitual y P12 por WAV conserva
ambos cuerpos sin mezclarlos, duplicarlos ni exponer controles. Es una prueba
de publicación y cobertura acústica. No acredita palabras, permisos, acciones,
reproducción real, ocupación en tiempo de pared ni escucha durante horas.
El estado se reinicia para cada par. No se entrena ni se realiza ASR adicional.

### Selección fija

Usar exclusivamente las versiones registradas de `tune` y `guard`. Comprobar
sus SHA-256 de manifiesto y onda con `bridge_proof_inputs.bank` y las etiquetas,
voces y perfiles con `experiment.validate_bank`. Ninguna selección usa los
aciertos, activaciones o lecturas de experimentos anteriores.

- 24 pares de pedidos. Cruzar seis combinaciones de las tres voces de ajuste
  y los dos perfiles con cuatro pares de índices de frase. `(0,1)` y `(7,5)`
  contraponen encendido y apagado con el mismo locutor. `(2,4)` y `(12,9)`
  cambian de locutor al contraponer iluminación de una sala o combinar hora
  y color. Alternar la conservación del perfil entre bloques.
- 24 pares pedido y control y 24 en orden inverso. Por voz y perfil de
  ajuste, ordenar los pedidos restantes por SHA-256 de `flow-pairs-v1/ID`.
  Usar los primeros cuatro para una posición y los cuatro siguientes para la
  otra. Se usan 96 pedidos distintos. El conjunto de control usa los 48
  índices de `guard` exactamente una vez, pares al inicio e impares al final.
  Rotar sus tres voces y los perfiles cerca, lejos y pausa. Las correcciones
  15 y 16 llevan pausa. Las citas, negaciones y frases sin invocación
  permanecen como controles. Excluir `overlap` para no recortar una segunda
  voz ambiental de duración no registrada.
- Por cada par usar 4, 8, 24, 40 y 96 cuadros completos de 80 ms entre
  cuerpos redondeados hacia afuera. El último margen conserva los dos WAV
  completos. Repartir por mitades, compensando el límite inicial del segundo.
  Conservar todo el margen exterior. Mantener exactamente el PCM16 original
  de cada cuerpo, también en las pausas. Sólo reemplazar cuadros de relleno
  enteramente nulos fuera de ambos cuerpos por ruido determinista balanceado
  de ±12 unidades S16. Contabilizar esos cuadros. No normalizar, fundir,
  cambiar velocidad ni agregar palabras.
- 360 WAV mono de 16 kHz, indexados con `tune-90-NNN-G` para el lector
  sintético de `voice_lab.rs`. El índice 90 identifica este banco derivado.
  Las etiquetas de las dos entradas van por separado en `zones.jsonl`.
  Estos pares no son observaciones independientes entre márgenes.

### Medición previa a cualquier admisión

Comparar las capturas nativas habitual, H90 y subordinada con huellas externas
y una sola caché H90 de los pares. Revalidar los tres JSONL, sus informes, las
ondas, los márgenes, el orden, las trazas y los modelos. Rechazar coordenadas
ambiguas si el mismo PCM cabe en más de un comienzo alineado de la onda.
Separar los cambios de captura habitual frente a la subordinada de las nuevas
publicaciones. Mantener un recuento distinto para los seguimientos, si hay
evidencia. El lector actual los omite.

Usar los intervalos exactos de muestras `[onset,end)` de cada cuerpo. Un
recorte íntegro cubre el 100 % de un solo cuerpo y no toca el otro. Cualquier
solape de ambos se clasifica como mezcla. Un único contacto parcial se
clasifica como truncamiento. Conservar por separado las publicaciones sin
contacto. Contar duplicidad si dos recortes tocan el mismo cuerpo, incluso
si uno es parcial. No escoger a posteriori el mejor recorte.

Informar pedidos sin publicación íntegra única por posición, pérdidas frente
a la referencia a igual margen y al par largo de la misma política, mezclas,
duplicaciones y controles expuestos por cualquier contacto. Separar las
alertas de comienzo cortado, cola desconocida o continuada y falta de
verificación. No atribuir los contadores globales del WAV a una frase por
intuición. Para seguir explorando exigir cero nuevas exposiciones de controles,
mezclas o duplicados, sin perder pedidos íntegros de la vía habitual ni
sustituir sus publicaciones. Una comparación favorable no autoriza despliegue.

## Reproducción en Linux

Desde un checkout limpio con insumos y destinos privados fuera de Git,
usar rutas absolutas. `TUNE` y `GUARD` deben terminar en `tune` y `guard`.
`OUT` y `RESULTS` son directorios que todavía no existen. La generación
imprime las huellas del manifiesto y del informe de esa corrida.

```sh
umask 077
python tests-v2/voice_lab/flow_pairs.py generate "$OUT" \
  --tune "$TUNE" --guard "$GUARD"
```

La salida tiene el split lógico `flow-pairs-v1`. La primera generación
con `b26f1c1d` produjo las siguientes huellas SHA-256.

| Archivo | SHA-256 |
| --- | --- |
| `manifest.jsonl` | `5930dbdbfdc5f50a59f46c4714118ee02ec8456f81a00785e71203ab90fa0dfb` |
| `zones.jsonl` | `c1293dcf5475c0d15cd4d586874ca9485a8a7d3fae0ae2b96c3fed1000b23d53` |
| `run.json` | `9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512` |

Las dos primeras están fijadas en el analizador. El informe de generación
incluye la revisión y puede cambiar. Conservar su huella externa `RUN_SHA`.
Se exige el mismo código Python de generación y se reconstruye cada WAV en
memoria para contrastarlo con el manifiesto, las zonas y ambos bancos fuente.

La corrida nativa exige un lector que registre esta huella de manifiesto con
360 casos en `inference_cache.rs`. Usar la función `run_synthetic_capture`
y las rutas de modelos y biblioteca de [INFERENCE_CACHE.md](INFERENCE_CACHE.md)
desde un entorno limpio. Cada archivo de salida debe ser nuevo. Guardar la
caché H90 completa. Para comparar tiempos de ejecución entre políticas,
recordar que incluso en lectura Parakeet sigue ejecutándose. Conviene medir
las tres variantes en lectura y conservar la de escritura como control.

```sh
export NEXA_LAB_BANK="$OUT" NEXA_LAB_THRESHOLD=0.40
export NEXA_LAB_PROBE="$NEXA_LAB_MODELS/wakeword/probe-12.onnx"
export NEXA_LAB_PROBE_MIN=0.90
unset NEXA_LAB_PROBE_SUBORDINATE NEXA_LAB_CACHE_READ NEXA_LAB_CACHE_WRITE
unset NEXA_LAB_PRIMARY_ONLY NEXA_LAB_WAKE NEXA_LAB_SETTLE_MS NEXA_LAB_PROBE_DELAY_MS
(
  export NEXA_LAB_CACHE_WRITE="$CACHE" NEXA_LAB_CAPTURE="$NATIVE_H90"
  run_synthetic_capture
)
export NEXA_LAB_CACHE_READ="$CACHE"
(
  unset NEXA_LAB_PROBE NEXA_LAB_PROBE_MIN
  export NEXA_LAB_CAPTURE="$CUR"
  run_synthetic_capture
)
(
  export NEXA_LAB_CAPTURE="$H90"
  run_synthetic_capture
)
(
  export NEXA_LAB_CAPTURE="$SUB" NEXA_LAB_PROBE_SUBORDINATE=1
  run_synthetic_capture
)
```

Tomar las huellas de un inventario confiable. Cada `*_SIDE_SHA` pertenece
a `<captura>.cache.json`. También se admite `NATIVE_H90` como `--h90`, con
las huellas de escritura correspondientes. El modo queda en `protocol.h90`.
La caché identifica los modelos de activación, Silero, adaptadores y ONNX
Runtime. Sólo declara Parakeet activo. Para comparar nuevas compilaciones,
conservar además la revisión del binario y la identidad de esos pesos.

```sh
python tests-v2/voice_lab/flow_pairs.py analyze "$RESULTS" \
  --tune "$TUNE" --guard "$GUARD" \
  --bank "$OUT" "$RUN_SHA" --cache "$CACHE" "$CACHE_SHA" \
  --current "$CUR" "$CUR_SHA" "$CUR_SIDE_SHA" \
  --h90 "$H90" "$H90_SHA" "$H90_SIDE_SHA" \
  --subordinate "$SUB" "$SUB_SHA" "$SUB_SIDE_SHA"
```

## Lectura del informe

`run.json` contiene las huellas, `result.overall` y `result.by_gap`. Cada
margen tiene 72 ondas, 48 pedidos y 24 controles **por posición**, con
24 pares de dos pedidos. `cases.jsonl` conserva sólo los identificadores
sintéticos, coordenadas, conteos, banderas y huellas de comparación, sin
transcripciones ni muestras. Se vincula por `id` con `zones.jsonl`.
El código 2 indica evidencia inválida o destino inválido. El código 0
indica que la comparación terminó incluso si hay contraejemplos.

- `methods` separa `first` y `second`. `whole` exige un único contacto,
  íntegro y aislado. `miss_reasons` es exhaustivo con prioridad para la
  duplicación. `shapes` cuenta recortes, incluso las mezclas que tocan una
  posición duplicada. `both_whole` mide sólo pares de dos pedidos.
- `unflagged_whole` excluye los recortes con inicio cortado, cola desconocida
  o continuada, selección disputada o publicación secundaria sin texto
  verificado. El verificador de texto no se exige a una primaria. Estos
  indicadores describen lo entregado por el lector y no prueban admisión.
- `versus_current` compara cada alternativa sobre la misma onda.
  `changed_ordinary` cuenta WAV donde las publicaciones habituales ya no
  aparecen como subsecuencia en orden. Se exige igualdad exacta, incluido
  texto verificado, puntuación y guardias. Se excluye únicamente `shadow_ms`.
  `missing_ordinary` y `unmatched` cuentan recortes por multiplicidad.
  Una sustitución figura en ambos conteos. `unmatched_flagged` señala
  recortes sin pareja que no son secundarios o presentan alguna alerta.
  `counterexample` materializa el criterio de conservación prerregistrado.
- `versus_long` compara posiciones con el mismo par de 96 cuadros y la
  misma política. Excluye la referencia de su propio denominador. En ambos
  contrastes `lost` y `gained` cuentan pedidos íntegros que cambian de
  estado, `new_exposure` controles antes intactos, `new_duplicate` posiciones
  con más de un contacto y aumento de contactos, y `new_mixed` el exceso
  de mezclas calculado por WAV, sin compensar con mejoras en otras ondas.
- `counts` separa detección, selección, descartes, falta de voz, final
  incompleto y cuadros de guarda. `unlocated_outcome_wavs` marca descartes
  o resultados indeterminados globales. `unresolved_selection_wavs` identifica
  selección sin publicación correspondiente. Un descarte previo a la selección
  también incrementa `dropped`. No se infiere que un descarte explique una
  posición, que el verificador haya drenado ni que se haya aplicado un veto
  concreto. El lector omite seguimientos y consulta la cola al final.
- Se comprueban las tres trazas contra la misma caché, incluidos los bits
  de temporización de la inferencia original. La lectura acelerada conserva
  las muestras y la historia de detección del par. Los temporizadores y la
  competencia con el verificador siguen usando tiempo de pared. Este ensayo
  no mide la latencia natural ni la fiabilidad en habitaciones reales.
