# Cuatro detectores simultáneos con y sin P12

## Protocolo PC1-C previo a la ejecución, 16 de diciembre de 2026 UTC

Estado `proposed`. Base `05038596954a66f0c6a6496fad5e2a79571b6186`.
Ensayo complementario de [PC1](PRIVATE_WAKE_COVERAGE.md). Medir el costo
de añadir la lectura privada P12 al trabajo de openWakeWord en CPU con
cuatro flujos simultáneos, forzando todos los cuadros de síntesis a ser
elegibles tras el calentamiento. No usar micrófonos, grabaciones de la
casa, RPC, archivos de ejecución ni servicios activos. No probar acciones.

1. Reutilizar solo las huellas congeladas de `tune` y de los cuatro
   modelos de `shared_wake`. Formar cuatro secuencias diferentes, idénticas
   entre rondas. Para el flujo i y segmento j, ambos desde cero, tomar
   la voz (i+j) módulo 3, el perfil (i+j) módulo 2 y la frase en posición
   j de [1, 0, 5, 7, 12, 17, 34, 48, 3]. Son 36 WAV sintéticos distintos.
   Incluir los primeros 87 bloques de cada WAV desde su origen, sin los
   ceros previos y posteriores que añade el lector de casos. Conservar
   solo 750 cuadros continuos de 80 ms por flujo. El último segmento
   aporta 54. No reiniciar al cambiar de segmento. Preceder cada flujo
   por 32 cuadros adicionales de ceros que calientan la vía principal
   antes de consultar P12.
2. Calcular una sola vez, antes de medir, los cruces con P12 independiente
   en las cuatro secuencias, con el mismo calentamiento y reinicio entre
   flujos. Liberar el clasificador independiente antes de las rondas.
   Hacer dos réplicas en orden A–B y B–A. Cada ronda carga cuatro motores
   nuevos, uno por hilo, antes de iniciar el reloj común. A llama solo
   a `wake_score`. B añade `lab_private_crossing` en el historial de cada
   uno tras completar cada cuadro elegible. Esta llamada de laboratorio
   es exclusiva de material sintético y de la compilación `voice-lab`.
3. Usar entregas simultáneas programadas desde un mismo origen monotónico
   más 80 ms por índice. Cada hilo espera su entrega y procesa todas las
   tramas, aun si hay atraso. No mover las entregas posteriores ni omitir
   tramas. El plazo es la siguiente entrega nominal. Terminar en el mismo
   instante del plazo cuenta como cumplimiento. Cuatro rondas suman
   12 000 cuadros medidos y 240 s nominales. Limitar la prueba a cinco
   minutos excluyendo la compilación. No repetir para descartar una
   observación lenta.
4. Informar en nanosegundos p50, p95, p99 por rango superior más próximo
   y máximo de espera desde la entrega prevista hasta iniciar el trabajo,
   llamada primaria, lectura extra, trabajo total y finalización desde
   la entrega prevista. Dejar el extra de A ausente. Contar plazos perdidos
   al terminar la vía primaria y los adicionales al terminar P12,
   plazos perdidos por cualquier flujo y dispersión del inicio de los
   cuatro hilos. Separar cada ronda, los flujos y el agregado por modo.
   Contar cambios de cumplimiento en posiciones emparejadas entre A y B.
5. Exigir igualdad de bits F32 del primario para todos los cuadros
   correspondientes, incluido el calentamiento, cruzando cada ronda con
   la primera A. Exigir coincidencia de todos los cruces de B con
   el P12 independiente en ≥0,90 F32. Contar por separado los cruces
   primarios ≥0,40 F32. Comprobar casos con y sin cruce en cada detector
   sobre el conjunto de cuatro secuencias y evitar resultados vacíos.
   Rechazar una lectura secundaria ausente en B. Comprobar pesos y
   procedencia antes y después. Solo conservar métricas agregadas y
   huellas del ensayo sintético.
6. El presupuesto p99 menor de 1 ms de PC1 corresponde al ensayo de un
   flujo. Referirlo también en este contraste, de forma descriptiva.
   La espera de planificación y la actividad de otros procesos pueden
   cambiar el resultado. Cuatro hilos de inferencia ejercitan la sección
   de wake, sin Silero, ALSA, segmentación, permisos, colas de Tokio ni
   reproducción. El tiempo de pared incluye desalojo del hilo por el
   sistema operativo. No mide tiempo de CPU consumido ni disponibilidad
   de los micrófonos. No usarlo como evaluación de exactitud, verificación
   de privacidad o autorización para instalar cambios.

## Reproducción en Linux

Registro previo `d25b9b4e2715793171c3e3df942daae866663a89`.
Trabajar como usuario de desarrollo en checkout limpio. Usar rutas
absolutas, canónicas y externas a Git. Se requieren el manifiesto
`tune`, los cuatro pesos de [SHARED_WAKE](SHARED_WAKE.md) y la
biblioteca CPU de ONNX Runtime con SHA-256
`12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b`.
La primera invocación compila y ejecuta solo controles con cifras
ficticias. La siguiente mide las cuatro rondas. Usar como `OUT` un
directorio nuevo para los resultados, sin otras campañas a la vez.

```bash
set -euo pipefail
umask 077
mkdir -m 700 "$OUT"
ARGS=(--locked --offline -j1 -p nexa-audiod --features hardware,voice-lab --test shared_wake)
cargo test "${ARGS[@]}" -- concurrent::
cargo clippy "${ARGS[@]}" -- -D warnings
git rev-parse HEAD > "$OUT/revision"
NEXA_LAB_BANK="$L/tune" NEXA_LAB_MODELS="$L/assets/models" \
ORT_DYLIB_PATH="$(realpath "$L/assets/lib/libonnxruntime.so")" \
CUDA_VISIBLE_DEVICES='' timeout -k 5s 300s cargo test "${ARGS[@]}" -- \
  --ignored --exact concurrent::synthetic_private_cost --nocapture \
  > "$OUT/cost.log"
python -B - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
line, = (s for s in (folder / "cost.log").read_text().splitlines()
         if "nexa-private-wake-pc1-c" in s)
data = json.loads(line[line.index("{"):])
assert data["schema"] == "nexa-private-wake-pc1-c"
assert data["primary_bits_verified"] == 9384
assert data["secondary_crossings_verified"] == 6000
assert data["A"]["all"]["n"] == data["B"]["all"]["n"] == 6000
with (folder / "cost.json").open("x") as f:
    json.dump(data, f, sort_keys=True, indent=2)
PY
sha256sum "$OUT/revision" "$OUT/cost.json"
```

## Interpretación

- `A.all` y `B.all` reúnen las 6000 observaciones individuales de cada
  modo. `lanes` las divide por flujo, `rounds` conserva el orden A–B–B–A
  con 3000 cuadros por ronda. Los índices de flujo solo indican
  secuencias sintéticas. Los cuatro detectores de cada ronda se cargan
  y calientan antes de programar la primera entrega, con 250 ms para
  lanzar los cuatro hilos.
- `start_lag` mide demora hasta que el hilo toma la trama. `primary`
  mide la llamada a la vía principal, `extra` la lectura secundaria con
  su invocación. `work` suma ambas en cada trama. `completion` añade
  la demora inicial y es la magnitud que se contrasta con 80 ms.
  Los percentiles se calculan sobre las sumas de cada cuadro. Restar
  percentiles de A y B mezclaría el costo con cambios de planificación.
- `missed` cuenta todas las finalizaciones tardías. Es la suma de
  `primary_late` y `additional_late`, que cuenta plazos aún vigentes al
  terminar la primaria y ya excedidos al terminar la lectura adicional.
  `work_over_period` omite la demora de inicio y `started_after_deadline`
  cuenta llamadas que comenzaron con el plazo ya vencido.
- `start_spread` mide la distancia temporal entre el primero y el último
  de los cuatro comienzos en cada entrega. `missed_slots` cuenta una
  sola pérdida cuando una o varias salas se atrasan en la misma entrega.
  `paired` compara la posición de cada cuadro en su flujo entre la
  primera A y la primera B, luego entre la última A y la última B.
  Un cambio en esa tabla admite causas ajenas a P12.
- `primary_bits_verified` cuenta 9384 coincidencias de puntuaciones
  completas en F32 contra la primera A, incluidos 32 cuadros previos por
  flujo y por ronda. `secondary_crossings_verified` cuenta los 6000
  indicadores booleanos comparados con el modelo independiente. El
  ensayo requiere coincidencia exacta en ambos. No conserva secuencias
  de puntuaciones. Las repeticiones de los cuatro PCM no aportan 12 000
  solicitudes independientes.
