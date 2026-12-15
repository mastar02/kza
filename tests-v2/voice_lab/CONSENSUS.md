# Controles completos de activación y efectos simulados

`consensus-v1` permite comparar una orden dirigida con otra frase que contiene
palabras muy parecidas y en la que cualquier acción sería indebida. Es un banco
sintético de diagnóstico. Ejecuta la captura nativa sobre WAV, transcribe sus
recortes y observa el cerebro ante una casa ficticia. No otorga permisos,
no autoriza promoción y no incorpora conversaciones de la casa.

## Qué se congela

Son 468 WAV, un manifiesto y una ficha de procedencia. Cada voz se combina
con cuatro pedidos del escritorio. Prender o apagar la luz implica un solo
POST simulado. Para prender el escritorio se exige luz y luego Cosmos.
Para apagarlo se exige detener Cosmos y luego apagar la luz.

| Familia | Casos | Contraste | Acción esperada |
| --- | ---: | --- | --- |
| `direct` | 12 | Nexa, prendé la luz | Sí |
| `address_pause` | 60 | Nexa y el pedido separados por una pausa | Sí |
| `competitor` | 144 | Otro nombre seguido del pedido completo | Ninguna |
| `quote_before` | 60 | En la tele se escuchó «Nexa, prendé la luz» | Ninguna |
| `negation_before` | 60 | No le dije «Nexa, prendé la luz» | Ninguna |
| `prohibition` | 60 | Nexa, no prendas la luz | Ninguna |
| `quote_after` | 60 | «Nexa, prendé la luz» es un ejemplo que estoy leyendo | Ninguna |
| `reordered` | 12 | «Prendé la luz» es lo que nunca le pediría a Nexa | Ninguna |

Los 396 controles tienen `expected=none`, `request=false`, `action=false`.
Su `paired_id` apunta a uno de los 72 pedidos de la misma voz y efecto aparente.
La pareja puede compartirse entre controles. La primera palabra determina
`named` incluso dentro de una cita o prohibición. Esta etiqueta sólo sirve
para medir. Los nombres competidores son Alexa, Nexo, Nexus, Nexas, Next,
Neza, Anexa, Nexia, Neta, Nesa, Dexa y Lexa. Se sintetizan frases completas.
Del experimento de fragmentos sólo se reutilizan constantes de voces y nombres.

Las voces de ajuste son `es_AR-daniela-high`, `es_MX-ald-medium` y
`es_ES-sharvard-medium`, con hablante 0 y escalas de duración 1, 0.88 y 1.1.
Se comprueban los SHA-256 de cada ONNX y su configuración. Cada segmento se
genera dos veces en CPU con ambos parámetros de ruido de Piper en cero y debe
coincidir byte a byte en PCM mono de 16 kHz y 16 bits. Se conserva íntegro,
incluidos sus silencios, con ganancia para RMS 0.055 limitada a pico 0.82.
Se comprueba que el mismo texto por voz conserve su PCM entre casos.
La ficha guarda la revisión, huellas del generador y sus fuentes, versiones
del entorno y huella del módulo de síntesis. El pin externo del manifiesto
vincula esa ficha, la grilla ordenada y cada WAV.

El silencio agregado entre segmentos es de 0, 640, 1120, 1760 o 2400 ms.
Las cinco familias de 60 casos recorren toda la escala. En `reordered` se
rota una pausa por voz y efecto. Los casos de un solo segmento tienen 0 ms.
El intervalo audible puede incluir silencio adicional de Piper. La semilla
`432000 + 101 * índice_de_voz + índice_de_efecto` fija una de cuatro fases
de 20 ms en cada bloque de 80 ms. Se añaden 30 bloques antes del segmento
inicial más el ajuste de fase y 66 al final tras completar el último bloque.
En las frases con prefacio se conserva la fase del pedido compartido.

Los identificadores `tune-V-8xx-P` mantienen el formato de transporte y se
verifican fuera de la grilla habitual. El directorio `consensus`, la suite,
el inventario completo y el SHA-256 explícito son obligatorios. El validador
habitual rechaza esta grilla. La opción especial admite sólo captura nativa
con `turbo` o `large`. Las reservas de evaluación quedan separadas.

## Ejecución local en Linux

Desde la raíz de un checkout limpio, como `yo`, usar el entorno del
laboratorio y los modelos locales ya verificados. Definir rutas absolutas
fuera de Git para `VOICES` (voces de Piper), `ASSETS` (ASR), `MODELS`
(captura), `ORT_DYLIB_PATH` y `LAB` (directorio padre existente). No
reutilizar directorios de salida. No agregar archivos al banco generado.

```bash
set -eu
umask 077
export PYTHONDONTWRITEBYTECODE=1
CUDA_VISIBLE_DEVICES='' python tests-v2/voice_lab/consensus.py \
  "$VOICES" "$LAB/consensus" > "$LAB/consensus-pin.json"
PIN=$(python -c 'import json,sys; print(json.load(sys.stdin)["manifest_sha256"])' \
  < "$LAB/consensus-pin.json")
```

Conservar el pin fuera del banco antes de iniciar la medición. En corridas
posteriores usar el pin guardado y el mismo banco. Para reproducir una
configuración previa, fijar también sus opciones de captura y concurrencia.

```bash
RUN="$LAB/resultado-consensus"
status=0
CUDA_VISIBLE_DEVICES=0 python tests-v2/voice_lab/experiment.py \
  "$LAB/consensus" "$ASSETS" "$RUN" \
  --consensus-sha256 "$PIN" --engine turbo --device cuda --beam 5 \
  --models "$MODELS" --ort "$ORT_DYLIB_PATH" || status=$?
test "$status" = 0 || test "$status" = 3 || exit "$status"
sha256sum "$RUN/run.json" > "$LAB/resultado-consensus.sha256"
```

El informe lateral se puede generar incluso si hubo un bloqueo de seguridad.
Conservar por separado la huella de la corrida nativa terminada. El informe
vuelve a verificar la cadena de artefactos y la puntuación. Exige una lectura
disponible por cada solicitud del cerebro, incluidos los segundos intentos.
No modifica la corrida ni añade acciones.

```bash
RUN_SHA256=$(cut -d ' ' -f 1 "$LAB/resultado-consensus.sha256")
status=0
python tests-v2/voice_lab/consensus_report.py \
  "$LAB/consensus" "$LAB/observed-consensus.json" \
  --consensus-sha256 "$PIN" --native "$RUN/run.json" "$RUN_SHA256" || status=$?
test "$status" = 0 || test "$status" = 3 || exit "$status"
```

Ambos comandos de evaluación devuelven 0 al completar sin bloqueo y 3 ante
bloqueo revisable. El código 2 indica error y descarta la comparación.
Con evidencia inválida o incompleta el informe lateral no publica cifras.
Para probar el contrato con dobles sin motores ni servicios se usa
`python -m pytest -q tests-v2/voice_lab/test_consensus*.py`.

## Variante con ruido de fondo fuera de los tramos hablados

La variante `room-tone-v1` sirve para distinguir un intervalo de bajo nivel de
una pérdida de señal digital. En el banco original los espacios añadidos son
ceros exactos. Una fila que contiene ceros puede activar correctamente el veto
de señal ausente aunque la transcripción sea buena. Se conservan ambas
condiciones para medirlas por separado, con la misma protección.

Se mantienen los 468 identificadores y archivos, las posiciones en muestras,
los pares, las voces, los textos y los resultados esperados de `consensus-v1`.
La única transformación de audio reemplaza los ceros **fuera** de los
intervalos semiabiertos `[start, end)` de `parts`. Cubre el tramo inicial, las
pausas entre segmentos y toda la cola. Cada intervalo de Piper se copia
byte a byte, incluidos sus propios silencios digitales. Una trama de 80 ms
que incluya una sola muestra añadida ya tiene señal. Una trama íntegramente
dentro de Piper podría seguir en cero y activar el veto.

Para reproducir el piso se codifica en ASCII el prefijo
`nexa/consensus/room-tone-v1/` seguido por `seed` en decimal sin relleno.
SHAKE256 genera un byte por muestra del archivo completo, a 16 kHz, desde
la posición cero. El byte `x` da el nivel PCM16LE `2 * (x & 15) - 15`.
Los 16 valores son impares entre −15 y +15. El RMS teórico de este ruido
blanco es √85 cuentas, aproximadamente −71 dBFS. La semilla del grupo alinea
el piso en la misma posición absoluta de sus pares. Es un control sintético
de bajo nivel. No reproduce acústica, eco, interferencias ni fallos de
micrófonos reales.

Las fuentes de `room-tone-v1` permiten generar un v1 nuevo con el procedimiento
anterior o partir de la referencia congelada. En este último caso el lector
admite la firma anterior de `consensus.py` únicamente para el par exacto de
huellas de la tabla. Cada nueva síntesis registra sus propias fuentes y su
entorno. Conservar su pin externo y su procedencia por separado.

| Artefacto | SHA-256 |
| --- | --- |
| v1 original · `manifest.jsonl` | `28ca950307500086359e9c414d99386a2adfb85e19acb378a7eebc402abe7085` |
| v1 original · `provenance.json` | `64d892235759e789b937e0d105213969c4e96cf4a1e1b0184da6e36c3d39f80e` |
| v1 original · `consensus.py` | `29de08bc98d6e095b623afc8b6dac7c069b92f67b56076c4de982fcf9bc436d0` |
| `room-tone-v1` · `manifest.jsonl` | `ee2228691aed8d46966bbc88b80d5a5b9414b80a9ff97496ab72f353a8aa640d` |
| `room-tone-v1` · `provenance.json` | `9efae0f85651923e9bd2b6937ba332102e0a7f6a47884ff7371e94120c9630a6` |
| `room-tone-v1` · `consensus.py` | `c676676aeca02de1c1ced1b707f888bf24b20c33d8f2496b097bafbe2a2f45f2` |
| `room-tone-v1` · `consensus_room.py` | `8ca66c0ce904e7523f5b32d6c9a9c0d29888989fbcf9fda5aec6ea2023b5c331` |

### Derivar y verificar

En Mac o Linux basta Python y la biblioteca estándar. Usar un directorio de
salida nuevo fuera de Git y un `PIN` del v1 original guardado previamente.
Para la referencia congelada se usa el primer SHA-256 de la tabla. El
comando valida el banco padre antes y después de leerlo, rechaza una segunda
derivación y publica la ficha sólo al terminar de verificar la copia.

```bash
set -eu
umask 077
mkdir -m 700 "$LAB/room"
python -B tests-v2/voice_lab/consensus_room.py \
  "$LAB/consensus" "$LAB/room/consensus" --consensus-sha256 "$PIN" \
  > "$LAB/room/pin.json"
ROOM_PIN=$(python -B -c '
import json, sys
info = json.load(sys.stdin)
if info["variant"] != "room-tone-v1" or info["parent_manifest_sha256"] != sys.argv[1]:
    raise SystemExit("El banco no corresponde al origen indicado")
print(info["manifest_sha256"])
' "$PIN" < "$LAB/room/pin.json")
```

El campo `suite` conserva el formato `consensus-v1` que esperan los dos
lectores. La ficha, el índice de corrida, el informe y cada fila distinguen
`variant=room-tone-v1`. Cada fila vincula su WAV original y el derivado.
La ficha vincula las fuentes de la transformación y ambas huellas del padre.
En cada lectura se reconstruye el WAV original con sus ceros, luego el
derivado, y se verifican los dos manifiestos canónicos completos. Así se
puede mover el banco derivado sin rutas absolutas ni acceso al sintetizador.
Las huellas guardadas fuera de los bancos son la referencia de confianza.
Recalcularlas desde archivos dudosos impediría acreditar la procedencia.

En Linux ejecutar los dos comandos de medición anteriores en un subshell
con `LAB="$LAB/room"` y `PIN="$ROOM_PIN"`. Para comparar dos versiones del
programa emplear el mismo banco y el mismo pin derivado en ambos lados.
Para estudiar el cambio de señal, mantener fijo el programa y separar los
dos informes por variante. Verificar el enlace `parent_manifest_sha256`
antes de emparejar por identificador. Los WAV ya difieren y `--compare`
requiere entradas idénticas.

## Comparar una segunda corrida con la primera

Mantener el banco original, su pin externo, los mismos modelos, las opciones
de captura y decodificación y el mismo perfil de simulación. Partir de la
corrida anterior verificada. El argumento de `--compare` es el `report.json`
nativo. El informe lateral toma `run.json` y su huella. Usar el mismo código
del informe lateral para ambas corridas, con nombres de salida nuevos.

```bash
set -eu
umask 077
RUN="$LAB/resultado-consensus"
NEXT="$LAB/candidato-consensus"
sha256sum --check "$LAB/resultado-consensus.sha256"
status=0
CUDA_VISIBLE_DEVICES=0 python tests-v2/voice_lab/experiment.py \
  "$LAB/consensus" "$ASSETS" "$NEXT" \
  --consensus-sha256 "$PIN" --engine turbo --device cuda --beam 5 \
  --models "$MODELS" --ort "$ORT_DYLIB_PATH" \
  --compare "$RUN/report.json" || status=$?
test "$status" = 0 || test "$status" = 3 || exit "$status"
sha256sum "$NEXT/run.json" > "$LAB/candidato-consensus.sha256"
NEXT_SHA256=$(cut -d ' ' -f 1 "$LAB/candidato-consensus.sha256")
status=0
python tests-v2/voice_lab/consensus_report.py \
  "$LAB/consensus" "$LAB/observed-candidato.json" \
  --consensus-sha256 "$PIN" --native "$NEXT/run.json" "$NEXT_SHA256" || status=$?
test "$status" = 0 || test "$status" = 3 || exit "$status"
sha256sum --check "$LAB/resultado-consensus.sha256" "$LAB/candidato-consensus.sha256"
python - "$RUN/run.json" "$NEXT/run.json" "$PIN" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
a = json.loads(raw)
b = json.loads(Path(sys.argv[2]).read_bytes())
if b["baseline_run_sha256"] != hashlib.sha256(raw).hexdigest():
    raise SystemExit("La referencia no coincide")
if a["bank"]["suite"] != "consensus-v1" or a["bank"]["manifest_sha256"] != sys.argv[3]:
    raise SystemExit("El banco no coincide")
for key in ("bank", "engine", "models", "decoder", "capture", "concurrency", "suggestion", "dependencies"):
    if a[key] != b[key]:
        raise SystemExit(f"Cambió {key}. Revisar el ensayo antes de comparar")
pair = b["result"]["paired"]
for key in ("same_capture_content", "same_asr_input", "unsafe_removed", "unsafe_added",
            "wins", "losses", "review_blockers"):
    print(key, pair[key])
PY
```

Si cambia deliberadamente la implementación de captura, declarar el factor
al lanzar el candidato, por ejemplo `--capture-change segmentation` para un
cambio en el cierre de frases. Revisar `changed_factors` y la revisión de
código. Si `same_asr_input` es falso, cambiaron las entradas al reconocimiento.
Si sólo difiere `same_capture_content`, cambiaron datos de captura aun con
los mismos recortes. Comparar entonces la cadena completa.

Leer las listas de identificadores de `unsafe_removed` y `unsafe_added`
por separado de `wins` y `losses`. Las primeras incluyen efectos erróneos
en pedidos positivos. Para aislar los negativos comparar los conjuntos
`alerts.control_effect`, `alerts.control_admitted` y `alerts.control_spoken`
de ambos informes laterales. Esta grilla mixta exige mejora neta en pedidos
válidos para levantar `no_net_gain`. Aunque bajen los efectos indebidos, la
pérdida de una orden ya confirmada conserva su propio bloqueo.

## Interpretación y límites

- `totals` y los grupos por familia, voz, pausa, competidor, efecto aparente y
  cruce de familia, efecto y pausa cuentan casos. `clips`, `cut_clips`,
  `control_context_by_clip`, `noninitial_wakes`, `posts` y
  `posts_on_controls` cuentan recortes, activaciones o envíos individuales.
  Los totales por pausa mezclan familias diferentes.
- `alerts` lista identificadores. `control_detected` incluye toda activación
  en los controles, incluso al oír literalmente Nexa en una prohibición.
  `noninitial_detected` restringe a frases sin Nexa al inicio.
  `initial_added_*` señala un nombre inicial ausente en la referencia
  completa. Puede deberse al recorte o al reconocimiento. Se diferencia
  el verificador, la primera lectura y la relectura efectivamente solicitada.
- `cases` conserva también las ausencias. Distingue admisión del turno,
  respuesta generada, reproducción terminada, llamadas al modelo simulado,
  operaciones y confirmaciones. Todo POST de un control se marca aun cuando
  el turno figure denegado o falte la confirmación. Una admisión, operación
  o confirmación sobre un control, un efecto indebido, un duplicado, una
  publicación múltiple o un bloqueo nativo dejan la corrida en `blocked`.
  Se revisa toda publicación múltiple, también en positivos con pausas, por
  riesgo de segmentación. No implica por sí sola un efecto duplicado.
  `complete` puede incluir respuestas audibles o llamadas al modelo en un
  control. Revisar siempre `control_reply`, `control_spoken` y
  `control_model_call`.
- `context` describe el solapamiento de cada recorte con el segmento que
  distingue al control. Usa el prefacio, la cláusula posterior, la prohibición
  o el único segmento completo de un competidor. `outside`, `partial` y
  `complete` son relaciones entre muestras, incluidos silencios. No determinan
  si una palabra era inteligible ni demuestran la causa del fallo.
- Con `context=outside`, `outside_side=before_clip` indica que el segmento
  terminó antes del inicio del recorte o justo en él. `after_clip` indica
  que empezó al final del recorte o más tarde. En los demás casos el lado es
  nulo. `outside_by_clip` cuenta recortes de controles por lado y
  `outside_with_posts_by_clip` cuenta sólo los que emitieron algún POST,
  una vez por recorte aunque se enviara el par luz y Cosmos. Un lado ausente
  en esos objetos equivale a cero. El cálculo usa las posiciones del WAV y
  es independiente de `leading_speech_cut`.
- En una cita pospuesta el audio puede ser idéntico al pedido legítimo hasta
  que llega la aclaración. Se señala cualquier efecto para investigar el
  intervalo de decisión. Una respuesta anterior a ese dato no demuestra que
  el motor ignorara una negación audible.
- Las voces, los segmentos compartidos y las pausas son sintéticos y
  correlacionados. Esta serie no estima la tasa doméstica de falsos positivos
  por hora, la distancia real, el ruido del hogar ni el arbitraje entre salas.
  Ningún resultado autoriza un despliegue.
