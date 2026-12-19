# HF31-C · Qué publica audiod después de un primer turno recortado

Ensayo condicional de laboratorio. Aplicar los mismos cambios de **pruebas** a
`5c7caefb` y `8fdd8054` por separado. La única diferencia A/B es el código de
audiod. Sin dispositivos, Brain, transcripciones de salida ni acciones.

Se impone el primer cruce 0,55 y se comprueba en cada caso una orden sola,
sin padre, de 30 cuadros exactos. En `cut` hay nueve cuadros de voz excluidos
y el veto debe ser verdadero. En `intact` se sustituyen por silencio y se exige
el mismo PCM emitido sin veto. Después de ocho cuadros de silencio se entrega
el WAV BA15 entero. El historial de los modelos comienza en el WAV como en su
adquisición original. El historial de audiod sí incluye el primer turno.

Se usa la adquisición de Silero y OpenWakeWord de BA15, verificada por archivo,
PCM y cuadro. La primaria conserva 0,40 y el banco de tasas 11/12 conserva
0,55. Se excluye la sonda P12 almacenada (subordinada a 0,90). Hasta cuatro
servicios con árbitros independientes comparten un Parakeet real con un hilo
intra e inter por sesión. Siguen vigentes su cola, los vetos y el plazo de
1,8 s. `shadow_nonempty` sólo indica si se recibió texto no vacío.

## Ejecución en Linux

Usar el laboratorio externo `L` y un entorno limpio de otras `NEXA_LAB_*`.
Repetir en cada versión para `cut-pilot` e `intact-pilot`. Luego ejecutar
`cut` e `intact` con salidas nuevas. Intercambiar el orden A/B en la réplica.

```sh
set -eu
umask 077
D=$(mktemp -d "$L/hf31c.XXXXXXXX")
MODE=cut-pilot
(cd "$L" && echo 'a0e605d20c8678181c3c65813d453b68ba7de3740a716ff69d53f8d36b346639  rc51ba15n1/inputs' |
  sha256sum -c - && sha256sum -c rc51ba15n1/inputs)
git rev-parse HEAD > "$D/revision"
export ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so"
export NEXA_LAB_BANK="$L/ba15-bank-a"
export NEXA_LAB_MODELS="$L/assets/models"
export NEXA_LAB_CACHE_READ="$L/rc51ba15n1/ba15-bank-a.json"
export NEXA_LAB_CAPTURE="$D/$MODE.jsonl" NEXA_LAB_AFTER_CUT="$MODE"
cargo test --offline --locked -j2 -p nexa-audiod --release --features hardware,voice-lab \
  --test voice_lab -- --ignored --exact ambient::after_cut::synthetic_after_cut --nocapture --test-threads 1
sha256sum "$NEXA_LAB_CAPTURE" "$NEXA_LAB_CAPTURE.cache.json"
```

La fase a 80 ms incluye la separación y los primeros 20 cuadros del WAV.
Así pasan más de dos segundos reales antes de acelerar el resto, sin saltar
la comprobación de silencio del árbitro. `elapsed_ms` registra desde el último
cuadro de la primera orden hasta el primero, el vigésimo y el último del WAV.
El ensayo exige 600–1499 ms, al menos 2100 ms y menos de 11 s respectivamente.
En un saldo de descartes dudoso espera 1,9 s sin añadir PCM. Esta aceleración
conserva abierta la ventana de 12 s durante el tramo medido y puede cambiar
la competencia con el verificador. No mide latencia de servicio ni vencimiento.

## Comparación por onda

Exigir proceso exitoso, ambos archivos nuevos, `capture_sha256` correcto,
1.152 filas, 143.349 cuadros BA15 y el mismo `cache_sha256` registrado en
`inference_cache.rs`. El piloto ejecuta una onda por categoría y voz rotando
perfil y guion (24). Las otras filas conservan `observation: null` tras comprobar
las inferencias. Una observación con `clips: []` sí se ejecutó.

Emparejar por `id`, `sha256` y modo. Descartar la comparación si cambian los
casos, los picos de la segunda onda, el PCM de la primera orden o la condición
de corte. `first` tiene ordinal 0 y coordenadas del prefijo. En `clips`, un
`parent` de 0 enlaza con esa primera orden. Los intervalos [start, end) están
en muestras del WAV a 16 kHz. Sólo se exportan tras una coincidencia exacta
única del PCM. Ambos extremos nulos indican solapamiento con la señal impuesta
y excluyen el recorte de usos posteriores. `covered_samples` y `full_span`
miden el solapamiento con [onset, end) del guion sintético, sin inferir palabras.

Contar por separado los 192 pedidos y cada una de las cinco familias de
control. Informar las ondas ganadas y perdidas con una publicación independiente
(`Command` o `MultiRateWake`, sin padre, sin veto de corte ni ambigüedad, sola
y con cobertura completa). Revisar también todos los cambios de tipo, padre,
frontera, descarte o veto, incluso sin ganancia neta. La aparición de controles
requiere revisión y una diferencia en `intact` cuestiona la atribución a HF31.
Una publicación no acredita admisión ni permiso.

## HF31-D · Comparador offline

La comparación registrada usa A `c05fb96a` sin HF31 y B `fc695bb2` con HF31,
ambas con el mismo ensayo. Pasar directorios absolutos privados como los de
arriba. Cada uno contiene `revision`, `$MODE.jsonl` y `$MODE.jsonl.cache.json`.

```sh
python3 -B tests-v2/voice_lab/after_cut_score.py "$L" --mode cut-pilot --a "$A" --b "$B"
python3 -B tests-v2/voice_lab/after_cut_score.py "$L" --mode cut --a "$A" --b "$B" --repeat "$B2" "$A2"
```

Repetir con `intact-pilot` e `intact`. La opción de réplica recibe B y A en
orden inverso y exige igualdad por onda salvo los tiempos. El orden temporal
real se documenta al ejecutar. Se comprueban los pines originales y las 1.152
ondas, incluso las omitidas por el piloto. La huella `observation_sha256`
excluye los tiempos. `evidence` identifica los archivos leídos. Un error de
integridad o de réplica termina con código 2 sin emitir el informe.

El JSON en stdout cuenta ondas por categoría. `off_literal` es el guion 0 y
`local_off` comprende 0–3. `independent` cuenta cualquier primaria o secundaria
sin padre. `complete` exige además el criterio de cobertura y vetos de arriba.
`transitions` y `changed_indices` usan índices desde cero. `new_control_clips`
y `lost_control_clips` comparan por tipo, intervalo y SHA del PCM, sin descartar
controles parciales. `first_independent_wave` indica ausencia de publicación
independiente del otro lado. `previously_linked` identifica el mismo recorte
antes vinculado. Para verificar después sólo sirven los recortes con
`wav_slice=true` y SHA coincidente. Ninguna de estas etiquetas autoriza acciones.
