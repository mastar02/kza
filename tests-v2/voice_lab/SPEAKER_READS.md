# KS2 · Lecturas selladas por recorte

Herramienta de laboratorio que aplica el [protocolo KS2](SPEAKER_CAPTURE.md)
a las 216 ondas sintéticas de la copia A de [KS1](SPEAKER_RESERVE.md).
La segunda generación y su contraste invertido se validan por separado.
El lector no simula la casa ni otorga permisos.

## Entradas

Se requiere un checkout limpio y una raíz absoluta de laboratorio fuera
de Git. `ks1-bank-a` debe pasar `speaker_reserve.verify` con el SHA-256
de manifiesto registrado en KS2. La captura `rc40ks2a1` (o una réplica A
numerada) usa el productor `61e9d9ab4b81489fb971e46e5bbdc4c518537f11`.
El SHA-256 externo de `output.pins` vincula `commit`, `inputs.sha`,
`ks1.scores.json`, `cur-ks1.jsonl`, `h90-ks1.jsonl` y ambos
`.jsonl.cache.json`. Solo se toleran además `cur-ks1.time` y
`h90-ks1.time`. El lector ignora el contenido de esos dos cronómetros.

La huella de `inputs.sha` se fija en el lector. No se abren las rutas
listadas allí. Se verifican la receta, el modelo primario y P12, la caché
escrita por H90 y leída por cur, los identificadores, los cuadros PCM, las
trazas y la geometría de cada recorte antes de cargar Turbo. La prueba
conserva el RMS de la decisión nativa, que puede excluir parte del prefijo.

## Ejecución

Desde la raíz del checkout, con `L` y `PY` definidos y el sello de captura
`CAP` obtenido por separado en el productor de laboratorio.

```sh
OUT="$L/ks2-rc40ks2r1"
CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
"$PY" -B tests-v2/voice_lab/speaker_reads.py "$L" "$OUT" --capture rc40ks2a1 "$CAP"
```

Un único Turbo FP16 local en GPU 0 usa haz cinco, español, sin sugerencias,
sin VAD de transcripción ni texto inicial. La pareja EA13 contiene la
lectura directa y otra con 320 ms de ceros al inicio. Solo se comparte
una pareja dentro de una misma onda, con ambos extremos y PCM idénticos.
Cada publicación conserva su índice, tipo, testigo, corte y cola. Las
ondas sin publicación permanecen en el manifiesto y las dos capturas.
Se aplica el presupuesto de FA1 al cargar, cada diez parejas y al final.

Antes de cargar Turbo, el productor toma un bloqueo consultivo
`flock` exclusivo y sin espera sobre la raíz `L`. Se admite un productor
KS2 por raíz, incluso entre etiquetas distintas. Una segunda generación
simultánea falla antes de inferir. La lectura con `--seal` queda libre.

En una raíz local de confianza, el productor prepara `cur.jsonl`,
`h90.jsonl` y `report.json` en un directorio hermano privado 0700.
Sincroniza los tres archivos 0600 y el directorio, comprueba el contenido
y publica el conjunto en una sola operación. El renombrado exclusivo
requiere `renameat2` con `RENAME_NOREPLACE` en Linux o `renameatx_np` con
`RENAME_EXCL` en macOS. Si falta soporte o aparece otro destino, incluso
un directorio vacío, la publicación falla sin reemplazarlo.

Tras sincronizar la raíz y comprobar el resultado, conservar como
`SEAL` el SHA-256 impreso. Una terminación abrupta previa a la publicación
puede dejar un temporal oculto `.ks2-*`. Se ignora al reintentar. Tras el
renombrado puede quedar un conjunto completo sin sello impreso. Si faltó
sincronizar la raíz, su persistencia ante un fallo de energía es incierta.
En ausencia de un sello externo confiable, conservar esa evidencia y
generar otra etiqueta. Nunca se completa ni se reemplaza un destino previo.

```sh
"$PY" -B tests-v2/voice_lab/speaker_reads.py "$L" "$OUT" \
  --capture rc40ks2a1 "$CAP" --seal "$SEAL"
```

La verificación exige el mismo commit, versiones y pesos, sin inferir,
consultar la GPU ni reescribir. Regenera las asociaciones y comprueba el
inventario y los bytes. No verifica la precisión de Turbo ni demuestra
que el texto corresponda al habla mediante una nueva transcripción.

`load_verified(root, out, (label, capture_sha), seal)` usa rutas `Path`
y devuelve el manifiesto por ID, eventos ordenados por brazo, columnas
JSONL en bytes por brazo e informe `nexa-ks2-reads-v1`. Ambos diccionarios
de brazos usan `cur` y `h90`. Para vincular recibos posteriores se usan
`report["source"]["git"]` y `report["files"][arm]`.
