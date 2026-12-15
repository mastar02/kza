# Decisiones de Brain sobre pares capturados a 80 ms

## Prerregistro del 15 de diciembre de 2026

Propuesta sintética sobre `00b55dfd35adb526e06928ef7c02da2cab191314`.
Se conoce el resultado de geometría del banco a 80 ms. En orden `current`,
`h90` y `subordinate` se publicaron 310, 440 y 376 recortes y quedaron
íntegros ambos pedidos en 16, 37 y 23 de 120 WAV. En el ensayo acelerado
ese último indicador fue 8 por política. Son contactos acústicos. La hipótesis
a medir es si se traducen en **dos pedidos resueltos** en la misma casa y
si también se exponen controles o se repite algún efecto.

Tomar como única procedencia de captura, transcripción y evaluador de
intervalos `a8716aeec7cf6ec8fb78f3af611f3b5c92cac24f`. Mantener separados
el Git del Brain que se ensaya y el de esta procedencia. Verificar los
siguientes SHA-256, el protocolo completo, las tres capturas y sus informes
laterales ligados por política. Reconstruir el banco de pares y exigir
coincidencia exacta del reloj por trama, geometría e intervalos.

| Entrada | SHA-256 |
| --- | --- |
| Informe de flujo | `069caee3a2e5ef16bb5f0d6ebde11bf226f8214f38c216cfbede1f61297d6b00` |
| Casos de flujo | `6dc66536f5a5465c5c5009f516ea4cf9348d408573348a57d02a8ee18bead14b` |
| Banco de pares | `9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512` |
| Caché de inferencias | `5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c` |
| recognize.py | `433bd632c39d80255dbe9bc15746db165bdadb87cbe21a3461512fc6bbfaf89a` |

- Usar únicamente las tres lecturas nuevas, cada una con huellas externas
  del JSONL y sus metadatos. Turbo CUDA FP16, haz 5, dos hilos de CPU,
  una lectura de cada recorte congelado, sin pistas, relleno, VAD, indicación
  inicial ni relectura. Verificar PCM, orden, límites, multiplicidad, versión,
  opciones y concordancia de paquetes. Ningún préstamo del banco acelerado.
- Medir WER de pedidos una vez por política, posición y separación, con
  las reglas de [lecturas](ISLAND_READS.md). En el total, un pedido sin
  contacto íntegro único cuenta como eliminación completa. Informar también
  sólo los íntegros, con sus propios denominadores. Separar las exposiciones
  léxicas de controles de su admisión y sus efectos.
- Mantener sin ajustes las reglas, casa, reloj virtual, reentrega y límites
  de [sesiones](SESSION_BRAIN.md). Comparar `isolated`, `single` y `repeat`
  con el mismo Brain para cada política y cada respuesta local simulada
  (`silent`, `turn_off`, `turn_on`). Son 27 pasadas con concurrencia 4.
  Los 360 WAV incluyen 480 posiciones de pedido y 240 de control. No crear
  una rama histórica con las transcripciones de otras capturas.
- Contar por posición, margen, perfil y política los aciertos de acciones,
  consultas y ambos pedidos, los efectos y los controles. Separar ganancias
  y pérdidas respecto de `current` y entre tratamientos sucesivos. Señalar
  pérdidas, nuevas exposiciones, infracciones de reentrega o efectos dudosos
  aun con mejoras de cobertura. No promover ni autorizar nada.
- Conservar todos los rechazos y efectos en informes externos, o sólo error
  acotado si falla la verificación. El ritmo de 80 ms corresponde a la fuente
  de captura. El simulador conserva la serialización de los turnos, sin
  seguimiento ni reproducción solapada. No mide tiempos de uso doméstico.
  No incluye modelos en vivo, llamadas externas ni dispositivos reales.

## Reproducir el contraste

El prerregistro está en `34ad20df532390a470b140e18fbf83834a749cda`.
Usar directorios externos a Git. `FLOW` contiene el `run.json` de análisis
y sus `cases.jsonl`, `BANK` el banco de pares, `TUNE` y `GUARD` los bancos
fuente. `CACHE` es el archivo de inferencias compartidas. Conservar junto
a cada traza nativa `$CAPTURE` su informe `$CAPTURE.cache.json`.

En el checkout limpio del origen fijado, con los modelos locales del banco,
ejecutar una vez por traza. Elegir tres nombres nuevos para `READS` con
extensión `.jsonl`. Registrar sus SHA-256 y los del correspondiente
`*.meta.json` al terminar cada lectura.

```sh
umask 077
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/workers/nexa-ml/src" \
  python tests-v2/voice_lab/recognize.py "$BANK" "$ASSETS" "$READS" \
  --capture "$CAPTURE" --engine turbo --precision float16 --beam 5 \
  --cpu-threads 2 --device cuda --frozen
sha256sum "$READS" "${READS%.jsonl}.meta.json"
```

Luego, desde el checkout limpio de este ensayo, con Cargo preparado para
ejecutar sin red, pasar a cada opción la traza, sus lecturas y las dos
huellas conservadas. El destino `OUT` debe ser nuevo y su padre existir.

```sh
python tests-v2/voice_lab/paced_brain.py "$OUT" \
  --flow "$FLOW" --bank "$BANK" --cache "$CACHE" --tune "$TUNE" --guard "$GUARD" \
  --current "$CUR" "$CUR_READS" "$CUR_READ_SHA" "$CUR_META_SHA" \
  --h90 "$H90" "$H90_READS" "$H90_READ_SHA" "$H90_META_SHA" \
  --subordinate "$SUB" "$SUB_READS" "$SUB_READ_SHA" "$SUB_META_SHA"
```

## Interpretación de run.json

- `source` identifica el código de este ensayo. `protocol.flow` conserva
  la procedencia de la captura y los desvíos del reloj por política.
  `protocol.methods` liga cada lectura a su propia traza. El análisis
  comprueba el programa, sus opciones y los paquetes declarados. Los
  archivos congelados no permiten comprobar los pesos cargados en memoria.
- `lexical.overall.current.first.requests` muestra WER en `all` y
  `whole_only`. Cambian la política, posición o ámbito mediante las
  claves hermanas y `lexical.by_gap`. WER es nulo sin palabras de referencia.
  `asr_measured=false` indica que esta fase reutiliza lecturas, sin
  volver a ejecutar ni cronometrar ASR.
- `profiles.silent.overall.arms.single.methods.h90` usa las mismas reglas
  de sesión que los demás perfiles y separaciones. Consultar
  `both_requests`, `clips` y `deliveries`, además de `versus_current`
  por tratamiento y `comparisons` entre tratamientos. Las `alerts`
  describen resultados adversos aunque `state` sea `complete`.
  Las diferencias de conteos con la captura acelerada no son un
  contraste pareado de decisiones sobre las mismas publicaciones.
