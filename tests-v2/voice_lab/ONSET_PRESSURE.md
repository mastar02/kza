# LP4 · Presión respecto del inicio de voz en las ondas GP1

## Prerregistro experimental previo, 16 de diciembre de 2026

[LP1](LATE_PRESSURE.md) ubicó un pulso respecto del primer cruce
primario. [LP2](QUIET_PRESSURE.md) fijó la voz y produjo ocho recortes
sin marca con señales de nivel controlado. El candidato LP3 añade una
advertencia tras la selección. Aquí se comprueba si el fenómeno aparece
con voces sintéticas y las trayectorias originales de VAD y score. Es
posible que no aparezca o que los casos no cumplan los requisitos de
LP3. Ningún resultado habilita acciones ni el despliegue.

| Brazo | Base Git | Árbol Git de `crates/nexa-audiod/src` |
| --- | --- | --- |
| A, LP2 | `878518ed63e4660548a146315663c5cded5ae8fb` | `71387d9eebaaf4d9a193cacb477f60b557ea9961` |
| B, LP3 | `0668613b803123c7b7e2061dc2ac74115def8a61` | `89b7a42dde5b79d51cd06011a0ae93010152c591` |

Cada brazo agrega idénticos test y protocolo LP4. El commit final de
cada uno se exige por separado. Se reutilizan los dos módulos originales
de `tests/late_pressure/` y el plan LP1 de SHA-256
`8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f`.
Se verifican los manifiestos y cachés fijados por ese plan, la identidad y
orden de los 348 WAV de ajuste, 576 de guard y 280 de primera reserva,
PCM íntegro, por cuadro y extendido, scores y consumo del recorrido.
No se abre la reserva ciega. Se conservan todos los casos sin cruce.

## Colocación y controles

1. Preservar las 60 tramas iniciales artificiales de LP1 a +0,001, los
   1.280 muestras por trama y todo el WAV. VAD y primario del prefijo son
   cero. No añadir silencio final, alimentar otros motores ni recortar el
   banco. Se usa f32 para las comparaciones.
2. `annotated` es el índice del cuadro que contiene la primera muestra
   anotada, división entera de `onset` por 1.280. `causal` es el **primer**
   cuadro del WAV con VAD ≥0,50 y RMS ≥0,006 simultáneos, aunque anteceda
   la anotación o caiga después del primer cruce. La regla de voz usa sólo
   el cuadro ya observado. La colocación retrospectiva del pulso se hace
   fuera de línea. Sin ese cuadro se registra `no_causal` y no se inventa.
3. Para cada referencia en ese orden, distancias de 31, 32 y 35 cuadros.
   La última deja tres cuadros después del vencimiento nominal. Es un
   control de distancia, sin garantía de que toda la voz empiece ahí.
   Único índice permitido `p = 60 + referencia − distancia`. No buscar
   otro cuadro. Se descartan en orden el pulso que termine después del
   inicio anotado (`after_onset`), el que ya tenga un cruce natural ≥0,40
   en o antes de p (`prior_crossing`), VAD ≥0,10 (`prior_vad`) o RMS >0,002
   (`prior_energy`) en p y los 24 cuadros anteriores. Los elegibles son
   `prefix` si p < 60 y `wav` en otro caso. La falta de cruce natural
   **no** excluye un pulso. No elegir posiciones por etiqueta o resultado.
4. Para cada onda y brazo, control sin pulso, posiciones elegibles en el
   orden declarado, luego control idéntico de nuevo. Cada p elegible se
   ejecuta una sola vez por onda, incluso si coincide entre distancias.
   Cambiar exclusivamente el score primario de ese cuadro a 0,99. No se
   alteran guard, historial, señal, resto de inferencias ni VAD. Cada
   ejecución estrena sala y canal, sin continuación. Exigir resultados
   idénticos de ambos controles y todas las barreras del replay LP1.

## Lectura y decisión

JSONL externo nuevo con cabecera de esquema
`nexa-synthetic-onset-pressure-v1`, plan, commit, árbol, brazo y huellas
de fuentes incorporadas. Siguen exactamente 1.204 filas y cierre con
`complete` y `plan`. Un archivo sin cierre verificado no es evidencia.
Cada fila incluye `id split frames onset end wav pcm extended natural first
annotated causal slots runs`. Los tres índices `first` (primer cruce),
`annotated` y `causal` se cuentan desde cero en el WAV. Las anotaciones
`onset` y `end` se miden en muestras del WAV con fin exclusivo. Se conservan
las etiquetas sólo en el plan sellado.

Los seis `slots` incluyen `anchor gap p why run served`. Para un descarte
`run` y `served` son nulos. Sin índice causal también es nulo p. En los
demás casos se incluyen `original vad rms prior_max_vad prior_max_rms`
como bits f32 en u32, `quiet30` como cantidad de cuadros de fondo LP3
(VAD <0,20 y RMS positivo ≤0,004) de +1 a +30 y `strong31 strong32` como
indicadores de la condición conjunta de voz en +31 y +32, nulos si falta
el cuadro. Estos diagnósticos no filtran posiciones ni prueban por sí solos
elegibilidad para el veto. `run` apunta por índice base cero al recorrido
en `runs`, con el mismo formato LP1. El `gap` de ese recorrido es el de la
primera posición que usó p. Ambos controles tienen `gap=0` y p nulo.
Para agrupar usar el `gap` de cada slot y para contar recorridos físicos
usar los índices únicos. Las posiciones del recorrido, incluido p,
parten del prefijo. Los extremos de clips están en muestras extendidas.

Comparar A y B por posición a igualdad de grilla, insumos, trazas y
controles repetidos. Comprobar los eventos y todas las publicaciones
por orden, huellas SHA-256 del PCM, origen de detección,
posición, inicio perdido y fin. Una única diferencia permitida es el paso
de corte falso a verdadero en una entrega ya seleccionada. Ningún byte
de PCM, entrega, selección, estado del guard, latencia en cuadros, marca
previa ni claridad puede cambiar de otro modo. Separar nuevas marcas en
recortes que empiezan después de la anotación de las que afectan pedidos
íntegros, e informar las discrepancias con el inicio por VAD y nivel.
Una marca nueva sobre un pedido íntegro exige revisión. Distinguir
ausencia de voz medida, falta de cruce, control sin pulso, distancia 35,
pedidos, acciones, negativos, voces y bancos. No sumar coincidencias
entre referencias como ondas independientes ni elegir el mejor clip.
No inferir frecuencia doméstica, respuestas, palabras ni efectos físicos.

## Reproducción Linux

Cuenta de desarrollo `yo`, dos árboles limpios con los commits anteriores
y los dos archivos LP4. Definir `A` y `B` como rutas absolutas canónicas.
El programa no carga modelos ni necesita hardware.

```bash
set -euo pipefail
umask 077
export CARGO_NET_OFFLINE=true
L=/home/yo/.local/state/nexa-reliability-20261215
D=$(mktemp -d "$L/lp4.XXXXXXXX")
export NEXA_LP_ROOT="$L" NEXA_LP_PLAN="$L/rc33lp2/plan.json"
for arm in A B
do
    if [ "$arm" = A ]; then cd "$A"; else cd "$B"; fi
    export NEXA_LP_GIT="$(git rev-parse HEAD)" NEXA_LP_RESULT="$D/$arm.jsonl"
    export CARGO_TARGET_DIR="$PWD/target"
    printf '%s %s\n' "$arm" "$NEXA_LP_GIT"
    nice -n 10 cargo test --locked --offline -p nexa-audiod --features voice-lab \
        --test onset_pressure -- --ignored --exact synthetic_onset_pressure
    sha256sum "$NEXA_LP_RESULT"
done
```

Guardar por separado commits, huellas y salidas. Validar el cierre y las
huellas contra el plan y los dos árboles antes de comparar con Python.

## Comparación y verificación de LP4

Usar un checkout limpio con el evaluador y ambos objetos Git disponibles
localmente. Las versiones definitivas de los productores son
`2b877e3bacd21763a246fb3b21d76ad57d123b42` (A) y
`f5483df8bf638e03884db476223111bfff40b7aa` (B). Conservar las variables
`L` y `D` anteriores y asignar a `SA` y `SB` las huellas SHA-256 registradas
al obtener los dos JSONL. Todas las rutas deben ser absolutas y canónicas
fuera de Git. El plan lleva su huella fija en el evaluador.

```bash
set -euo pipefail
umask 077
args=("$L" "$L/rc33lp2/plan.json" --a "$D/A.jsonl" "$SA" --b "$D/B.jsonl" "$SB" --report "$D/LP4.json")
python -B tests-v2/voice_lab/onset_pressure.py "${args[@]}"
# SR es el valor sha256 emitido por la comparación y conservado por separado.
python -B tests-v2/voice_lab/onset_pressure.py "${args[@]}" --verify "$SR"
```

La comparación crea un informe nuevo. La verificación repite el cálculo
desde las entradas y exige los mismos bytes y huella. El informe omite
identificadores de ondas, textos y PCM. `groups.all` agrupa todo el banco.
`groups.requests` incluye `actions`. Los demás controles se separan en
`named_controls` y `unnamed_controls`. Se desglosa por `banks.<banco>.<grupo>`
y por `voices.<banco>.<ordinal>`. Un contador omitido equivale a cero.

- `waves.n` cuenta ondas. `runs_per_arm` incluye los dos controles y las
  posiciones físicas únicas. `control` cuenta una sola vez el control
  verificado. `pressure` cuenta cada posición física una vez y se separa
  en `prefix` y `wav`. `no_crossing_pressure` y `no_causal_pressure`
  pueden solaparse. Las referencias `annotated_31` a `causal_35` presentan
  intentos, motivos, coincidencias con posiciones previas (`alias`) y
  recorridos elegibles (`n`). No se suman entre sí.
- Los cambios de cobertura, geometría, exposición y entregas comparan
  cada posición con su control sin pulso. `coverage` mide muestras del
  **primer** clip dentro del intervalo anotado. `complete_a` y `complete_b`
  exigen una única entrega íntegra sin marca en ese brazo.
  `quiet_strong_rejected32` cuenta fondo de +1 a +30, voz en +32 y
  NoSpeech en +32. Es un diagnóstico parcial de la oportunidad de LP3.
- `marked_a`, `marked_b` y `new_mark` cuentan publicaciones incluidas las
  posteriores. `new_mark_late` indica comienzo perdido según la anotación,
  `new_mark_causal_late` según el primer cuadro de voz y
  `new_mark_disagree` desacuerdo entre ambas cuando existen. Una marca
  nueva sobre cualquier clip íntegro de un pedido activa
  `review_whole_requests`. `review_contested` alerta sobre una marca nueva
  con ambigüedad o sin victoria única. `owner_unknown` evita atribuir
  un disparo cuando la traza registra descartes. Las recuperaciones y
  bloqueos de reproducción nulos en `native_invariants` son exigencias
  del ensayo nativo. Ninguna diferencia de audio entre A y B se acepta.
