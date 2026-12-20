# VD54-E · Dos recorridos para cuatro capturas sintéticas

La posición canónica `i` es el índice de la tupla en
[VD54-D](VOICE_DESIGN_BANK.md). Primero van las 240 posiciones de la
síntesis directa y luego las 240 de la inversa. El orden de lectura es
otro eje. Cada binario recibe las posiciones 0 a 479 y en otro proceso
las 479 a 0. `label(i)` conserva el mismo alias, de `blind-vd54-000` a
`blind-vd54-479`, en los cuatro ensayos. Se incluyen las dos mezclas,
las repeticiones, las divergencias y las colas reducidas sin seleccionar
por resultado. La inversión afecta filas completas, nunca las muestras.

## Preparar y comprobar

Usar el mismo checkout del adaptador, Python y NumPy para preparar y
verificar. `L` es la raíz privada absoluta y canónica fuera de Git.
`F`, `R` y `B` son los pines externos de las dos síntesis y del banco.
Los directorios son 0700 y los archivos 0600.

```sh
set -eu
umask 077
adapter=tests-v2/voice_lab/voice_design_adapter.py
E=$(python -B "$adapter" "$L" --forward "$F" --reverse "$R" --bank "$B")
printf '%s\n' "$E"
python -B "$adapter" "$L" --forward "$F" --reverse "$R" --bank "$B" --verify "$E"
```

Conservar `E` aparte. Sella `$L/vd54-adapter/index.json`, que registra
los tres pines, las fuentes de preparación y el lector Rust de referencia,
las dos huellas de manifiesto y las 480 posiciones con sus estados y
huellas. `counts.readable` y `counts.skipped` suman 480. El índice no se
entrega a audiod. Sólo se le pasa `forward/` o `reverse/`. Cada uno contiene
`manifest.jsonl` y un WAV por posición `ok`, idéntico byte a byte al de D.
Cada línea incluye sólo `schema=nexa-synthetic-v1`, `split=blind`, `id`,
`samples` y `sha256` del WAV, como requiere `cases_from` en
`crates/nexa-audiod/tests/voice_lab.rs`. No hay texto ni referencias.
Los alias permiten el emparejamiento y revelan la posición canónica.

`prepare(root, forward, reverse, bank_pin, verify=None)` crea ambos
recorridos juntos una sola vez y devuelve E. Con `verify=E` exige la
carpeta ya creada. `load(root, forward, reverse, bank_pin, pin, order="forward")`
comprueba ambos recorridos y devuelve las 480 tuplas originales de D en
el orden solicitado. Para la tupla de índice `j` el alias es `label(j)`
en `forward` y `label(479-j)` en `reverse`, incluso con muestras ausentes.
Un fallo nativo o de mezcla conserva su posición y motivo, sin onda ni
línea para Rust. No imputar un rechazo ni una omisión del detector a esas
posiciones. Si faltan todas las ondas, ambos manifiestos quedan vacíos y
se omiten las cuatro corridas porque `synthetic_capture` exige entradas.

## Programa de captura en Linux

Usar dos ejecutables del test `voice_lab` compilados para CPU con
`hardware` y sus revisiones y huellas registradas por separado. Verificar
antes el contrato de ambos lectores, los modelos y ONNX Runtime. La huella
del lector de referencia no autentica los binarios. Definir sus rutas
absolutas en `BIN_A` y `BIN_B` y un destino nuevo `OUT` fuera del banco y
de Git. Conservar el mismo umbral, banco multirate y recursos para ambos.

```sh
set -eu
umask 077
verify_adapter() {
  python -B "$adapter" "$L" --forward "$F" --reverse "$R" --bank "$B" --verify "$E"
}
capture_vd54() {
  env -i PATH="$PATH" ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so" \
    NEXA_LAB_MODELS="$L/assets/models" NEXA_LAB_THRESHOLD=0.40 \
    NEXA_LAB_BANK="$L/vd54-adapter/$2" NEXA_LAB_CAPTURE="$OUT/$1-$2.jsonl" \
    "$3" --ignored --exact synthetic_capture --test-threads 1
  verify_adapter
}
verify_adapter
if [ -s "$L/vd54-adapter/forward/manifest.jsonl" ]; then
  mkdir -m 700 "$OUT"
  capture_vd54 a forward "$BIN_A"
  capture_vd54 b forward "$BIN_B"
  capture_vd54 b reverse "$BIN_B"
  capture_vd54 a reverse "$BIN_A"
fi
```

Exigir salida completa por corrida en el orden de su manifiesto y
comprobar cada par `id` y `sha256`, también si no hubo publicación.
Conservar las huellas de las cuatro salidas. Una corrida parcial no
sustituye la ausencia de señal en D. Comparar por posición, separando
orden de lectura de repetición de síntesis. Se usa entrega acelerada
sin caché. Los tiempos y resultados no acreditan comportamiento en la
casa, latencia en servicio ni acento. El adaptador sólo prepara entradas
sintéticas y no habilita acciones.
