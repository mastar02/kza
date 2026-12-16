# LQ1-R · Lecturas selladas de la reserva modal

Aplicar la pareja de lecturas de [KS2](SPEAKER_READS.md) a las 288 ondas
sintéticas de [LQ1-A](MODAL_RESERVE.md). Esta fase conserva las entregas
nativas sin consultar sus etiquetas para elegir los recortes. No simula
la casa ni habilita permisos.

## Insumos

Sólo se admite la copia `lq1-bank-a` completa. El directorio privado 0700
contiene el manifiesto y 288 WAV canónicos 0600. El lector reconstruye
los nombres desde la grilla sellada, valida los campos de cada fila y
comprueba el SHA-256 de cada archivo. Para reconstruir el listado de
`sha256sum manifest.jsonl *.wav` toma primero el manifiesto y luego los
nombres de WAV en orden ASCII, sin prefijos de ruta y con fin de línea LF.

| Evidencia | Valor fijado |
| --- | --- |
| Manifiesto | `e22f12572b7aa76038f8fd2f869775a59bac76b396d27c0502c62994899bc85b` |
| Listado completo | `43a4e2915ae12cedf028b6707352f771ca57becfaade9c08092e4f3787a40b40` |
| Commit de captura | `2c8f452f485af675a5e0e1fa4213cc73727e6c75` |
| `inputs.sha` | `ac64596ba7a1768720c85e2170c9cab4a6de81e003a46e89e513794f4fe4e8b7` |

La captura `rc40lq1b1` o una réplica numerada exige un SHA-256 externo
de `output.pins`. El inventario vincula `commit`, `inputs.sha`,
`lq1.scores.json`, `cur-lq1.jsonl`, `h90-lq1.jsonl` y los dos
`.jsonl.cache.json`. Los únicos extras admitidos son los cronómetros
`cur-lq1.time` y `h90-lq1.time`. No se abren rutas de `inputs.sha`.

Se comprueba el archivo de inferencia, su receta y la relación con los
cuadros PCM de cada WAV antes de iniciar Turbo. La traza H90 debe conservar
el principal y su tiempo y reproducir el máximo entre el banco y P12
si P12 alcanza el umbral 0,90 en f32. Sólo se comparten lecturas entre
entregas de una misma onda con intervalo y PCM idénticos. Cada entrega
conserva su índice, tipo, testigo, corte y cola. Una columna vacía es
válida si ese brazo carece de publicaciones.

## Ejecución

Usar un checkout limpio, una raíz local de confianza fuera de Git y rutas
absolutas sin enlaces. `CAP` es el sello de captura obtenido por separado.
Conservar como `SEAL` el SHA-256 que imprime la primera ejecución.

```sh
OUT="$L/lq1-rc40lq1r1"
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
"$PY" -B tests-v2/voice_lab/modal_reads.py "$L" "$OUT" --capture rc40lq1b1 "$CAP"
"$PY" -B tests-v2/voice_lab/modal_reads.py "$L" "$OUT" \
  --capture rc40lq1b1 "$CAP" --seal "$SEAL"
```

La generación comparte con KS2 el bloqueo de la raíz, la inferencia
local Turbo FP16 y los presupuestos de recursos. Se genera la lectura
directa y otra con 320 ms iniciales de ceros. Se verifican de nuevo las
entradas, versiones y pesos antes de publicar los tres archivos privados
`cur.jsonl`, `h90.jsonl` y `report.json` de forma atómica sin reemplazar
un destino existente. Un temporal oculto `.ks2-*` puede sobrevivir una
interrupción. La verificación sólo abre el destino ya publicado.

`load_verified(root, out, (label, capture_sha), seal)` recibe dos rutas
`Path` y devuelve `cases, events, columns, report`. Los casos se indexan por
ID sintético, los eventos y columnas JSONL en bytes por `cur` y `h90`.
El informe `nexa-lq1-reads-v1` contiene el commit en `source.git` y los
SHA-256 de las columnas en `files`. La verificación requiere el mismo
checkout, versiones y pesos. Reconstruye asociaciones sin consultar la GPU
ni transcribir. El sello asegura correspondencia con la evidencia original.
La calidad del reconocimiento se mide en una etapa posterior.
