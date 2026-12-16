# QD3 · Nivel y actividad de voz en los cruces tardíos de QD2

## Prerregistro del 16 de diciembre de 2026

Ensayo sintético de seguimiento de [QD2](QUIET_MEMORY.md), base
`1633d52cc659f8f5a5abc646730542cd2f354eaf`. Ya se conoce un primer
cruce primario exclusivo a +15 en una onda con nombre, prefijo de 34
cuadros y fondo `mains_90`. Estudiar si cumple la condición **acústica**
de [PC2](PRIVATE_STARTS.md) y si la seguiría cumpliendo con una ventana
de 26 cuadros. No ajustar cortes ni umbrales a ese hallazgo. No se mide
una apertura privada ni se propone una regla de autorización.

### Material y equivalencia

- Mantener los 504 tratamientos, 18 controles físicos y 20.160 posiciones
  emparejadas de QD2. Sólo el banco de ajuste registrado y los generadores
  de QF1. Mismos modelos de referencia. No usar muestras externas, otras
  reservas, dispositivos o grabaciones.
- Generar WAV mono S16LE a 16 kHz. Exigir reconversión a float32 idéntica
  bit a bit antes de admitir cada WAV. Sin relleno, ni siquiera al final.
  Para cada fondo en orden QD2, los controles de 34, 37 y 41 cuadros y
  luego los 28 prefijos en el orden de QD2, cada uno con los tres cortes.
  Identificador `tune-{10+i}-{k:03}-{p}` con i desde cero, k=0 para el
  control, 1 a 28 para los otros prefijos y p el corte. Reconstituir todas
  las ondas al verificar y exigir igualdad exacta de conjunto, manifiesto,
  estructura y huellas. Conservar las rutas fuera de Git.
- Referencia `rc37qd2r1-first.json` SHA-256
  `020a4c476f49d168413157e4072587ef0f93ef9cc463d38a65b7e4080e39017a`,
  con `measurements_sha256`
  `6b337898681ccbfd360fb3381319f7b8f15d7c6e5545556694321da2a401e417`.
  Comprobar sus controles y la igualdad de todos los conteos de cruce
  primario por cuadro, globales y por tipo de prefijo, longitud y fondo.
  Medir por separado la identidad numérica de puntajes de control.
  La referencia agrega los tratamientos y no permite certificar su
  identidad de puntaje individual. Exigir convergencia de la traza
  primaria nativa en cada par desde +26 hasta +40 inclusive.

### Observación y falsación

1. Usar `synthetic_activity` y `synthetic_capture` de `voice_lab.rs`
   sobre el mismo manifiesto. Sólo el primario a 0,40, sin caché,
   sonda, vistas adicionales, inyección de guardia ni reproducción.
   Validar ID, SHA-256, orden, cantidad de cuadros, valores float32,
   RMS recalculado, máximos, cronología y contadores compatibles. La
   actividad procede de Silero en otra pasada nativa, con reinicio por
   onda, sin estimarla a partir de la energía.
2. Comparar los cruces en +15 a +25 inclusive, incluidos los sostenidos.
   El criterio principal usa el primer cruce primario desde el comienzo
   de la onda, exclusivo del tratamiento y sin cruce previo en el control.
   Contar por separado todos los primeros cruces en la banda, los de
   control, arrastres y ondas que ya cruzaron. Usar los 18 controles una
   sola vez en totales de ondas, incluso al reutilizarlos en pares.
3. Para el cuadro del cruce y los 14 anteriores exigir VAD <0,20 y RMS
   normalizado ≤0,004 en todos, incluido cero. Repetir sobre 26 cuadros
   y separar las dos causas de exclusión. Informar por separado si antes
   de cada ventana cabrían 32 cuadros de precalentamiento. Un cruce de
   +15 tras un prefijo de 34 cuadros dispone de 49 cuadros incluido el
   actual. Permite comparar niveles de ambas ventanas, aunque sólo la de
   15 cabe completa después de ese calentamiento.
4. La hipótesis acústica se reproduce si al menos un primer cruce
   exclusivo pasa la ventana de 15. Informar cuántos dejan de pasar con
   26. Sin equivalencia o integridad se invalida la medición. Los totales
   `detected`, `selected`, `no_speech`, `incomplete`, descartes, bloqueos y
   clips corresponden a la onda completa. Nunca atribuirlos al cuadro.
   El ensayo no informa el instante de apertura, la ocupación, un permiso
   privado ni el contador de cierres completos. No sustituirlo por la
   selección. En +15 quedan sólo 25 cuadros, dos segundos, insuficientes
   para el vencimiento ordinario de 2,5 segundos. Un cierre ausente no
   acredita silencio. No estimar frecuencia doméstica, ASR o acciones.

## Reproducción en Linux

Desde la raíz limpia del ensayo, con Bash, entorno Python del laboratorio y
`L` absoluto y externo a Git. La primera generación de `72095875` fijó
la huella SM del manifiesto. Usar el mismo material y el mismo evaluador
para emitir y verificar el informe. Ejecutar el banco nativo en un
directorio nuevo con modelos locales verificados. La característica
`hardware` compila ONNX. Estas dos pruebas leen únicamente las ondas
sintéticas del banco.

```bash
set -euo pipefail
umask 077
D=$(mktemp -d "$L/qd3.XXXXXXXX")
SM=c1c6b80ccff5915086bea9ab700f020b5e73f35815dc1e3dc77b7c02ce451ba6
SQ=020a4c476f49d168413157e4072587ef0f93ef9cc463d38a65b7e4080e39017a
runner=tests-v2/voice_lab/quiet_replay.py
python -B "$runner" generate --bank "$L/tune" --dir "$D/waves"
python -B "$runner" check --bank "$L/tune" --dir "$D/waves" --manifest "$SM"
(
  for key in "${!NEXA_LAB_@}"; do unset "$key"; done
  export NEXA_LAB_BANK="$D/waves" NEXA_LAB_MODELS="$L/assets/models"
  export ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so"
  native=(cargo test --locked --offline -p nexa-audiod --features hardware --test voice_lab -- --ignored --exact)
  NEXA_LAB_ACTIVITY="$D/activity.jsonl" "${native[@]}" synthetic_activity
  NEXA_LAB_CAPTURE="$D/capture.jsonl" NEXA_LAB_PRIMARY_ONLY=1 NEXA_LAB_THRESHOLD=0.40 \
    "${native[@]}" synthetic_capture
)
SA=$(sha256sum "$D/activity.jsonl" | cut -d' ' -f1)
SC=$(sha256sum "$D/capture.jsonl" | cut -d' ' -f1)
args=(score --bank "$L/tune" --dir "$D/waves" --manifest "$SM"
      --activity "$D/activity.jsonl" "$SA" --capture "$D/capture.jsonl" "$SC"
      --qd2 "$L/rc37qd2r1-first.json" "$SQ" --report "$D/qd3.json")
python -B "$runner" "${args[@]}"
SR=$(sha256sum "$D/qd3.json" | cut -d' ' -f1)
python -B "$runner" "${args[@]}" --verify "$SR"
```

Guardar SA, SC y la huella emitida del informe por separado y comprobar
que coincida con SR. Para auditar después, reutilizar esas huellas
guardadas y el último comando. `--verify` reconstruye las entradas y
exige identidad del informe completo, incluido el árbol fuente, sin
volver a ejecutar ONNX. La identidad de modelos y del binario nativo
se comprueba en el lanzamiento. El JSONL sólo permite verificar el
material, su integridad y las observaciones registradas.

`criterion` cuenta los primeros cruces exclusivos y su condición
acústica. `first_in_band` incluye el primer cuadro alto en la banda
aunque ya hubiera uno previo. `first_since_start` exige que no lo
hubiera. En `late_waves` cada elemento de `late` indica cuántos cuadros
incumplen cada condición, con índices desde +1 para la cola. Las
sumas de calidad cuentan eventos con al menos un incumplimiento.
`exact_control_scores` compara huellas de puntajes de los 18 controles
con QD2. `measurements_sha256` cubre los resultados y separa su
repetibilidad del tiempo registrado en los ficheros nativos.
