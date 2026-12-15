# Reutilizar lecturas sintéticas con una captura nueva

`rebind_reads.py` prepara las entradas para volver a evaluar vetos en la casa
simulada. Solo lee los bancos congelados `tune`, `guard` y `holdout`, las
corridas nativas de `a332f34e` o `2f4df9ad` y una reproducción de
[caché de inferencia](INFERENCE_CACHE.md) en modo `read`. No corre modelos,
no simula acciones y no autoriza una promoción.

Desde un checkout limpio, usá rutas privadas fuera de Git y una carpeta de
salida que todavía no exista. Conservá por separado las huellas SHA-256 del
`run.json` original, del JSONL nuevo y de su informe adjunto
`$CAPTURE.cache.json`. Para fijarlas al generar los archivos podés usar
`sha256sum "$OLD/run.json" "$CAPTURE" "$CAPTURE.cache.json"`.

```sh
umask 077
python tests-v2/voice_lab/rebind_reads.py "$L/tune" "$OUT" \
  --native "$OLD/run.json" "$RUN_SHA" \
  --capture "$CAPTURE" "$CAPTURE_SHA" \
  --report-sha256 "$CACHE_REPORT_SHA"
```

Se comprueban el manifiesto y cada WAV, las lecturas y sus dos hipótesis,
la captura y los recibos originales. Se exige Turbo FP16 en CUDA, haz 5,
dos hilos, sin pistas ni VAD y segunda lectura con 320 ms al inicio. La
captura usa umbral 0,40, banco multivelocidad y la misma selección de P12
a 0,90 o sin P12. No admite demoras. Se cotejan los adaptadores actuales,
los pesos de activación y VAD, la biblioteca de ejecución, las probabilidades
por trama y la identidad, orden y límites exactos de todos los recortes.
El informe de caché consigna Parakeet en vivo. Se exige el mismo texto de
verificación. El informe no incluye la huella de los pesos nuevos de Parakeet
y esta herramienta no abre el archivo de probabilidades de la caché.

Con salida 0 y `state=complete` en `$OUT/rebind.json`, el archivo
`$OUT/reads.jsonl` se puede pasar como `NEXA_LAB_DECISIONS` al ensayo aislado
`synthetic_voice_decisions`. Para repetir el escenario respetá la concurrencia
y sugerencia de `reference`. Solo se transfieren `command_tail`,
`leading_speech_cut` y `shadow_ms` de la captura nueva. Si falta alguna marca,
cambia un recorte o falla una comprobación, la salida es 2. Volvé a hacer la
corrida nativa si las señales difieren.

**No mide ASR ni latencia.** Los tiempos de Turbo y CPU son históricos, igual
que el reloj de activación de la caché. `shadow_ms` viene de la verificación
nueva. No mezcles esos tiempos para construir percentiles ni los presentes
como rendimiento actual. No se genera un informe de corrida nativa.
