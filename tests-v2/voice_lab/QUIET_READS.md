# QD7 a QD9 · Lecturas neutrales de los intervalos nativos

## Prerregistro experimental del 16 de diciembre de 2026

Base de lectura `1863df279c00bb6435ffb3aeb5cea5b30a4cf476`.
Comparar lo recibido por Brain cuando sólo cambia el recorte o su marca
en una misma cronología QD7. La hipótesis relevante es si se conserva la
lectura de un pedido posterior a una apertura débil. También interesan los
finales perdidos, la activación de controles y las publicaciones múltiples.
Este productor no decide el éxito, ni elige un recorte por la respuesta.
Sólo produce evidencia sintética para el simulador aislado de Brain.

Las 612 ondas se reconstruyen con el contrato de `QUIET_FOLLOW.md`,
incluidos los dos informes QD5 y QD6 fijados y los bancos tune y guard.
Se exigen el manifiesto SHA256
`74f8ce91403c1683a766f22c6b318fd576fd7ef73f2d8af0f799a9edc1ca186f`
y la actividad
`d746bf4798288d00df1278614040abf0a3f567e6185ce03c0ed2866181ab9e70`.
Cada brazo tiene una etiqueta de ensayo, un commit externo de captura
y un SHA256 externo de `output.pins` con los cuatro archivos originales
`commit`, `waves/manifest.jsonl`, `activity.jsonl` y `capture.jsonl`.
Verificar inventario, WAV, orden, marcas, intervalos y mediciones por QD7
en todos los brazos. Exigir trazas de probabilidad idénticas entre brazos
sin comparar tiempos. Conservar ambos sellos de `measure.capture_keys`
de cada brazo. Los commits identifican la procedencia declarada por el
lanzador. No se deduce el binario ejecutado a partir de un JSONL.

Usar EA13 para transcribir cada intervalo publicado exactamente una vez por
onda, en orden de manifiesto, brazo solicitado y publicación. La identidad
del intervalo exige inicio, fin exclusivo y SHA256 del PCM mono f32 LE
a 16 kHz. No deduplicar entre identificadores. Mantener sin publicaciones
las ondas que no las tengan. No suprimir el segundo ni otros recortes.
Las dos lecturas siguen el contrato ya congelado de `boundary_reads.decode`
y la celda 000 de `factor_reads`. La primera usa el recorte original y la
segunda antepone 320 ms de ceros. Turbo local, español, haz 5, FP16, CUDA 0,
un trabajador y dos hilos, sin VAD, prompt ni vocabulario sugerido.
No cambiar la señal, posición, amplitud ni los indicadores del evento.

Reutilizar las guardas de presupuesto de EA13 antes y después de cargar el
modelo y cada diez pares. Antes de cargar se requieren 4096 MiB libres,
temperatura inferior a 77 °C y uso inferior al 30 %. Durante el ensayo se
requieren 1350 MiB libres y temperatura inferior a 79 °C. Una interrupción,
falta de recursos, cambio de insumos, duplicado o discrepancia de lecturas
compartidas invalida la corrida. Publicar el informe sólo después de
revalidar los JSONL completos, incluidos orden y metadatos de cada entrega.
La verificación posterior sin GPU debe reconstruir esos mismos bytes y
las entradas a partir de la evidencia sellada. Se admite otro commit limpio
para el evaluador si el código que fija las lecturas y sus dependencias
conservan sus huellas. Las latencias compartidas corresponden al trabajo
reutilizado. El ensayo no mide concurrencia de inferencia, seguridad de
acciones, funcionamiento en casa ni calidad sobre grabaciones reales.

## Reproducción

Usar el Python de FA1 y EA13 con ONNX Runtime 1.32.0 y NumPy 2.5.5,
sin el directorio de ORT 1.24.3 en `PYTHONPATH`. En Bash, `L` es la raíz
externa y `PY` el intérprete. Asignar a `CA`, `CB` y `CC` los commits de
captura y a `SA`, `SB` y `SC` los SHA256 externos de cada `output.pins`.
Los nombres de subdirectorios admiten otras versiones `rc…qd…r…`. Usar una
o más opciones `--arm` sin repetir nombre ni subdirectorio. Cada carpeta
debe contener su propio banco en `waves/`. El verificador usa también
`$L/{rc38qd5r1.json,rc38qd6r1.json,tune,guard,assets}`.

```bash
set -euo pipefail
umask 077
O="$L/qd-reads-r1"
runner=tests-v2/voice_lab/quiet_reads.py
args=("$L" "$O" --arm a rc38qd7r1 "$CA" "$SA" --arm b rc38qd8r1 "$CB" "$SB"
      --arm c rc38qd9r1 "$CC" "$SC")
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 nice -n 10 "$PY" -B "$runner" "${args[@]}"
SR=$(sha256sum "$O/report.json" | cut -d' ' -f1)
"$PY" -B "$runner" "${args[@]}" --verify "$SR"
```

El productor imprime la huella de `report.json`. Cotejarla y conservarla
por separado para revalidar sin GPU. No reutilizar una carpeta incompleta.
Guardar los recibos fuera de la salida, que contiene sólo el informe y un
JSONL por brazo, incluso si no entrega clips.

```bash
R=$(mktemp -d "$L/qd-brain.XXXXXXXX")
(
  for k in "${!NEXA_LAB_@}"; do unset "$k"; done
  for arm in a b c; do
    NEXA_LAB_DECISIONS="$O/$arm.jsonl" NEXA_LAB_RECEIPTS="$R/$arm.jsonl" \
      NEXA_LAB_CONCURRENCY=4 cargo test --locked --offline -p nexa-brain \
        --test voice_lab -- --ignored --exact synthetic_voice_decisions
  done
)
```

## Contrato de evaluación sin inferencia

`quiet_reads.verified(root, out, arms, seal)` recibe rutas absolutas
`Path`, una lista ordenada de cuádruplas como en `--arm` y la huella externa
del informe. Revalida la procedencia y devuelve `cases, events, reads, report`.
La evidencia sigue el orden de manifiesto y luego el índice desde cero.

- `cases[id]` es la fila QD7 completa. `events[name][id]` es el evento nativo
  completo, incluso sin publicación. `reads[name][id, index]` existe sólo
  para publicaciones. Los extremos se obtienen de `events[name][id]["clips"]`.
- `report["files"][name]` es el SHA256 del JSONL de entrada a Brain. En
  `report["arms"][name]` quedan los archivos nativos y las huellas
  `asr_input_sha256` y `capture_content_sha256` de `measure.capture_keys`.
  `unique_pairs` cuenta intervalos valorados dentro de su onda y
  `deliveries` suma las publicaciones de todos los brazos.
- La versión de origen queda certificada por el sello del informe.
  El verificador no precisa GPU ni el commit original como HEAD, pero
  exige los mismos productores, dependencias, pesos y fuentes verificadas.
  No valida recibos ni interpreta el resultado de las lecturas.
