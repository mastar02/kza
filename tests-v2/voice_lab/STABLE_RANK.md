# Estabilidad de la publicación al permutar los micrófonos

## Prerregistro

**Propuesto.** 16 de diciembre de 2026 UTC. Base
`1788bbc20c68c44abec88ef780c497961c17feeb`. Solo síntesis local y la
opción de laboratorio `voice-lab`, solicitada en la prueba. No habilita
promoción, localización nueva ni órdenes. No modificar producción, el
detector, los umbrales de voz ni las condiciones de rescate.

### Casos y explicaciones que se van a contrastar

El ensayo [de retardos con observador](DELAY_WITNESS.md) reveló cambios al
invertir la entrega de cada cuadro, con las mismas puntuaciones y las
mismas señales. El identificador de alta solo deshace empates después de
comparar ganador previo, nivel y confianza. Ese criterio por sí solo no
explica una publicación que desaparece o cambia de claridad sin cambiar de
sala. Reproducir cada mecanismo por separado en el árbitro.

- **Pérdida en ganancia.** En la muestra 27, brazo `primary`, perfiles
  `gain_1111`, `gain_1102` y `gain_1120`, en las cuatro rotaciones se
  publica una vez el rol 0 ambiguo o ceden los cuatro. Contrastar si el
  cierre incorpora un RMS final mayor que el pico conocido por los
  competidores. Un micrófono sin voz sostenida puede entonces pasar de
  no vetar a vetar al líder. Separar este mecanismo de una actualización
  normal de señal, una retirada, un empate, una reserva o una decisión
  de otro servicio. Control con RMS final ya cubierto por el pico.
- **Desconexión.** En las muestras 20 y 24, brazo `all_p12`, se publica
  el rol 1 con o sin incertidumbre. Comprobar si la pérdida del rol 0 al
  final del cuadro 39 coincide con el alta de los roles 1 y 3. Medir el
  número de pares que hereda cada alta antes y después de la baja. Control
  con pérdida en un cuadro anterior. Una avería no acredita silencio.
- **Empate.** Con las cuatro señales iguales y pruebas explícitas con voz
  sostenida e idéntica confianza, invertir altas y cierres. Si hay empate
  exacto dentro de un cuadro, una selección estable de la grabación
  debe seguir siendo ambigua. El nombre o slot de la sala jamás demuestra
  dónde está el hablante. Controles con distinta confianza, distinta voz
  y empate en cuadros diferentes.

### Evidencia y criterio de rechazo

Congelar como referencias externas los informes de los planes de retardo
(`432350f9dc0309b7e7bf14f745d2ec7c027113588d0f2a6a5f3b30c200908e58`)
y del observador (`ff07a28b0cca43719499a5c7b0935c5bce942710988ae17da2e5b5a018bebb6c`).
Usar el mismo transporte sintético verificado, las mismas decisiones ONNX,
barreras e inversión de orden. Primero observar sin intervenir. Para
discriminar las hipótesis bastan los cinco casos anteriores sin rotación
y un empate de la muestra 20 en `all_p12`, en ambos órdenes. Registrar
los límites por número de cuadro del simulador, sin equiparar el instante
de ejecución de los hilos al instante de muestreo físico.

Si la reproducción confirma una causa, fijar por escrito el alcance de
cada candidato antes de medirlo. Solo se permite utilizar datos del cuadro
actual o anterior. No etiquetar una grabación ambigua como clara ni
desempatar de otro modo sucesos de cuadros distintos. No descartar
publicaciones válidas para simular estabilidad. Una variante que conserve
una diferencia de firma queda refutada para ese caso.

En la validación completa conservar las 6.960 cronologías por brazo y los
controles. Comparar por fila y por orden la firma de publicación (sala,
ambigua, individual y recuperada), las pérdidas y los duplicados. Bloquear
si aparece una publicación múltiple, un claro erróneo nuevo, un cambio
fuera del caso demostrado o una dependencia del orden. Separar diferencias
antes y después del veto externo de persistencia. Las rotaciones no son
nuevas voces y los cuadros sincronizados del simulador no demuestran
sincronía de hardware. Estos casos ya se observaron, no son una prueba ciega.

## Contraste fijado tras la reproducción

**Propuesto, antes de programar el candidato.** El ensayo mínimo rojo de
`1eee7fa472f9fa3dacc3dfb21e607ab7edf63d05` reprodujo las tres diferencias.
El observador de `1bd713ae474791986062e362e6b5df97e1f97a10` reprodujo 12
filas sin alterar señales, contadores, publicaciones ni el observador
anterior. El SHA-256 de su registro sintético fue
`a524e1e2be05417911a4dba520d3310442d81e21ca4f928329009d90bd6ec4a2`.

- En ganancia sincronizada, cuadro 58, el rol 0 tiene voz 1,135 y cierra
  con RMS 0,02211. El rol 1 no tiene voz sostenida y su pico 0,0052
  sube a 0,03698 al cerrar. Si cede primero, ese valor impide seleccionar
  después al rol 0. Los otros dos micrófonos terminan en el cuadro 61.
- En la desconexión de la muestra 20, cuadro 39, el rol 0 se retira sin
  pares o con dos pares. El rol 1 contabiliza dos o tres pares al cerrar
  en el cuadro 64. No hubo rechazo de habla.
- En el empate de la muestra 20 los cuatro terminan en el cuadro 64, con
  la misma voz 17,714, pico 0,08942 y RMS final 0,04397.

### Política bajo prueba

Activar únicamente con el constructor explícito del laboratorio. Mantener
el orden de los cuatro controladores y todas las observaciones. El cuadro
es una barrera del simulador. No redondear el reloj real.

1. Guardar íntegro el veto original. Para un par ya medido con voz en
   una elección de tres o más micrófonos, probar dentro del mismo cuadro
   de cierre el pico en vivo de un perdedor simultáneo sin voz, cuando
   ambos se activaron en el mismo cuadro. No adelantar la contribución
   extra del RMS final que el otro orden aún desconoce. El pico en vivo
   y todo veto anterior siguen siendo vinculantes. La selección así
   conservada queda ambigua. Caducar la vista temporal en cada barrera,
   incluso vacía, y ante alta, baja, rechazo o cancelación. Comprobar que
   el veto completo vuelve a regir fuera de esa ventana.
2. Recordar hasta la siguiente barrera qué micrófono se retiró por fallo.
   Una nueva alta de otra sala afectada durante ese mismo cuadro no puede
   certificar la ubicación. Este dato solo puede añadir incertidumbre.
3. En igualdad exacta de voz positiva, confianza y cuadro de alta,
   con PCM idéntico entre los cuatro canales hasta ese cuadro de decisión,
   usar el índice fijo de entrada del simulador para seleccionar una
   única grabación ambigua. El índice es independiente del orden de
   entrega y de la rotación de roles. No elegir por nombre de sala.

Aplicar las reglas sin conocer etiqueta, muestra, rol de origen, perfil ni
desenlace de referencia. En la comparación verificar por fila los mismos
PCM, decisiones acústicas, detecciones y canales. Rechazar cambios salvo
la conservación íntegra de la otra entrega ambigua en una pérdida
demostrada, el veto de claridad por desconexión simultánea o la permutación
de dos grabaciones idénticas y ambiguas. Ninguna de estas variantes habilita
una orden ni establece que existan barreras de cuadros en casa.

## Reproducción de la primera variante

La comparación de `b4730bb967896e4aeb45edf3268bd108aad844bc` corresponde
al productor nativo `5bc1d508d1ba441390f530f6b74f97384232dbcc`. Usar ese
árbol de comparación limpio. El programa comprueba la huella de los siete
archivos nativos relevantes. Si se modifica el candidato, separar las dos
corridas y conservar ambas huellas. La huella de los resultados se aporta
desde el control de la ejecución. La coincidencia de código local por sí
sola no demuestra qué ejecutable generó un archivo.

Se usa `L` como directorio absoluto del laboratorio y `D` como salida nueva
fuera de Git. Abrir desde la raíz del checkout con el Python del laboratorio
y los artefactos sintéticos de las referencias. El origen de las 30 copias
debe ser exclusivamente el banco sintético `holdout`.

```bash
set -eu
umask 077
mkdir "$D"
copies="$D/copies"
export PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=tests-v2/voice_lab python - "$L" "$copies" <<'PY'
from pathlib import Path
import sys
import stable_rank as audit
root, copies = map(Path, sys.argv[1:])
baseline = audit.witness.archive(root / "rc31delay1",
    "432350f9dc0309b7e7bf14f745d2ec7c027113588d0f2a6a5f3b30c200908e58")
paired = audit.witness.archive(root / "rc32wit1", audit.REFERENCE)
audit.require(audit.same(baseline["plan"], paired["plan"]), "different_plan")
audit.validation.grid.copy_batch(root / "holdout", paired["plan"], copies)
PY
export NEXA_ARRAY_PLAN="$L/rc32wit1/paired/plan.json"
export NEXA_ARRAY_BANK="$copies"
export NEXA_ARRAY_WITNESS=sustained-v1
export KZA_LAB_ARRAY_PERSISTENCE=strength-v1
for stage in delayed_rank_witness delayed_stable_rank
do
    NEXA_ARRAY_RESULTS="$D/$stage.jsonl" nice -n 10 cargo test \
        --locked --offline -j1 -p nexa-audiod --features voice-lab \
        --test array_lab -- --ignored --exact "measured::rank::$stage" \
        --nocapture --test-threads 1
done
PYTHONPATH=tests-v2/voice_lab python - "$L" "$copies" <<'PY'
from pathlib import Path
import sys
import stable_rank as audit
root, copies = map(Path, sys.argv[1:])
paired = audit.witness.archive(root / "rc32wit1", audit.REFERENCE)
audit.validation.grid.check_batch(paired["plan"], copies)
PY
sha256sum "$D/"*.jsonl
```

Usar en `S` la huella SHA-256 registrada de `delayed_stable_rank.jsonl`.
La lectura es solo CPU y no necesita las copias de audio ni ONNX.

```bash
nice -n 10 python tests-v2/voice_lab/stable_rank.py \
  "$L/rc32wit1" "$D/delayed_stable_rank.jsonl" "$S" "$D/audit"
```

La salida `audit/run.json` separa los grupos y ambos órdenes antes y
después del veto. `deltas` cuenta filas, `order_mismatches_after` cuenta
pares. El código 2 señala insumos inválidos. El código 3 indica que hay
evidencia suficiente para descartar el candidato. El código 0 se limita
al contraste de estabilidad registrado aquí. Las reglas de conservación
del observador de retardos se informan también por grupo. Un grupo sin
aciertos claros iniciales sigue sin demostrar precisión de sala.

## Control adverso posterior a la primera variante

**Propuesto, antes de obtener el desenlace del control.** Para la misma
puntuación y el mismo pico se comprueba si dos voces idénticas y una
tercera distinta pueden producir una preferencia circular al mezclar
índice fijo y orden de alta. Variar por separado el orden de las tres
altas y los tres cierres. Incluir el caso índices 0, 1 y 2 con altas en
orden 1, 2 y 0. Si la tercera voz es más débil, gana una grabación del
empate sin claridad. Si es claramente superior, debe conservar su
ventaja. Si las señales difieren y el laboratorio indica esa diferencia,
prevalece el criterio anterior.

Comprobar además una pérdida en el mismo cuadro que el inicio de dos
voces débiles. Una voz fuerte que se incorpora un cuadro después mientras
continúa esa elección puede heredar un número de pares diferente según
el orden de la desconexión. Exigir que conserve la duda de la pérdida en
ambos órdenes. El expediente debe terminar con la última candidatura
superpuesta. Comprobar que una elección posterior independiente recupera
el comportamiento original. Si esta hipótesis se confirma, separar la
duda de pérdida del empate entre perdedores. Limitar el cambio a añadir
incertidumbre en esa elección, sin heredar evidencia afirmativa ni
modificar los rivales de la clasificación.

## Segunda variante y contraste directo de políticas

El control `566e4303891dcddeae717c7ee14a0bf56ec0517c` pasó siete de ocho
pruebas específicas. Pasó la terna con los seis órdenes de alta y de cierre,
dos condiciones de identidad y tres niveles de la tercera voz. Falló la
pérdida anterior a las dos altas. En orden de cierre `[1, 2, 3, 0]` el rol 3
quedó claro aun faltando el rol 0, a diferencia del otro orden. La primera
variante queda descartada para ese control, independientemente de lo que
muestre la matriz de retardos.

El productor `823b436c4400b7254d1f3d9b3792e0dfbf6e4af2` conserva la
fecha original de la pérdida durante la competencia con candidaturas
vivas. El límite de transmisión es la retención ya existente del árbitro,
sin reiniciar el plazo con cada nueva alta. El empate de dos perdedores
queda local. El desempate por índice del simulador queda explícitamente
excluido al comparar picos. Verificar también que al vencer la marca se
mantenga el veto anterior si quedan pares sin contabilizar.

Crear otra salida vacía, con copias nuevas o reverificadas, y repetir el
paso nativo `measured::rank::delayed_stable_rank` con el segundo productor.
Usar la segunda lectura limpia, que requiere en forma explícita el hash del
productor y comprueba además el archivo de pruebas. Conservar la procedencia
externa de cada ejecución y sus huellas aunque los contenidos coincidan.

```bash
nice -n 10 python tests-v2/voice_lab/stable_rank.py \
  --producer 823b436c4400b7254d1f3d9b3792e0dfbf6e4af2 \
  "$L/rc32wit1" "$D2/delayed_stable_rank.jsonl" "$S2" "$D2/audit"
```

**Criterio previo al contraste de ambas corridas.** Mantener exactamente
los mismos criterios por brazo y las mismas exclusiones del primer
comparador frente a la referencia sellada. Registrar por separado si las
dos variantes generan iguales campos y publicaciones en las 20.880
elecciones de la matriz. Ante cualquier diferencia adicional, bloquear y
localizar la fila, sin modificar el criterio. No inferir equivalencia
general de dos políticas ante la coincidencia de este banco. La diferencia
de incertidumbre del control adverso deliberadamente queda fuera de la
matriz congelada.

Con los dos informes cerrados y las dos huellas externas de `audit/run.json`,
el contraste directo relee los dos archivos de observaciones. Cada archivo
debe corresponder a su propio informe y productor. No hacer una copia de una
corrida para representar la otra.

```bash
nice -n 10 python tests-v2/voice_lab/stable_rank_compare.py \
  "$D/audit" "$R" "$D/delayed_stable_rank.jsonl" \
  "$D2/audit" "$R2" "$D2/delayed_stable_rank.jsonl" \
  "$D2/policies"
```

`equal_on_matrix` solo significa igualdad de resultados en esa matriz,
con ambos contrastes completos. El resultado del control de desconexión
con un ganador posterior debe constatarse en las pruebas Rust respectivas.

### Comprobación combinatoria auxiliar

En el modelo `test_three_claim_model_has_no_cycle_in_the_final_tiebreak`
se fijan igual ganador previo, nivel y puntuación. Las altas son
monótonas por cuadro y las altas anteriores a la primera marca van
primero. La condición de identidad del PCM es global para los
participantes activos. Se prueban las 20 ternas de cuadros, 64 ternas de
índices (también repetidos), dos valores de identidad y 30 combinaciones
de voz. Tres corresponden a igual nivel de voz y 27 al caso de picos
iguales que pueden tener voces diferentes. No se observaron ciclos en
las 76.800 ternas de la segunda regla.

El control con índices `(1, 2, 0)` en orden de alta y voces `(2, 1, 2)`
produce el ciclo si se fuerza el desempate de una comparación de picos.
Con tres reclamantes vivos y voz positiva, el árbitro compara la voz
sostenida. Este contraejemplo forzado no demuestra que esa rama fuera
alcanzable. La comprobación combinatoria es independiente del ensayo de
las 216 combinaciones con objetos Rust reales y de la matriz acústica.

## Resultados del simulador y límites

**Experimental.** 16 de diciembre de 2026 UTC. Solo CPU, sin reconocimiento
de texto, permisos de acción ni controles físicos. La verificación Linux
del segundo productor pasó las nueve pruebas específicas, 40 pruebas del
árbitro habitual y 49 del árbitro con `voice-lab`, además de formato y
lint. Las pruebas de lectores y bancos relacionados en Mac pasaron 280 de
280. Estas pruebas incluyen el caso adverso que separa las dos variantes.

La matriz contiene 30 fragmentos sintéticos usados repetidamente. Por
brazo hay 6.240 filas de origen (`clear` y `gain`) y 720 de control. Los
3.480 pares de cada brazo comparten el PCM y las puntuaciones de detección,
con entrega invertida. Las dos lecturas devolvieron
`complete` sin bloqueos. El contraste directo dio `equal_on_matrix`
en las 20.880 elecciones de cada variante.

| Brazo | Pares de origen con diferencias | Pares de control con diferencias | Filas con cambio entre grabaciones iguales | Recuperaciones ambiguas | Nuevas dudas por baja |
| --- | ---: | ---: | ---: | ---: | ---: |
| `primary` | 12 → 0 | 72 → 0 | 108 | 12 | 0 |
| `desk_p12` | 0 → 0 | 8 → 0 | 11 | 0 | 0 |
| `all_p12` | 0 → 0 | 128 → 0 | 180 | 0 | 8 |

Las diferencias son de la referencia a cada variante después del veto
externo. También quedaron cero pares discordantes antes de ese veto.
Las 319 filas cambiadas corresponden a 220 pares. En un empate de cuatro
señales iguales pueden cambiar ambas filas del mismo par si el índice
fijo selecciona un canal diferente de los dos ganadores anteriores.
No hubo nuevas pérdidas, publicaciones múltiples, claros erróneos nuevos
ni diferencias fuera de las tres categorías registradas.

### Origen y relevo por separado

Los resultados de origen tras el veto externo fueron iguales para la
referencia y ambas variantes en estas cuatro categorías.

| Brazo | Acierto claro | Acierto vetado | Error claro | Error vetado |
| --- | ---: | ---: | ---: | ---: |
| `primary` | 3.696 | 0 | 0 | 416 |
| `desk_p12` | 4.228 | 0 | 0 | 1.740 |
| `all_p12` | 6.240 | 0 | 0 | 0 |

Son recuentos en las filas de origen. Las ausencias y grabaciones que ya
eran ambiguas quedan fuera de esas cuatro categorías. Los escenarios de
relevo no demuestran localización. En los controles, los relevos esperados
que terminaron vetados fueron 152 en `primary`, 168 en `desk_p12` y 48 en
`all_p12`. En este último brazo quedaron 40 tras añadir la duda a los ocho
restantes antes del veto externo. En `desk_p12` se vetaron además 40
relevos erróneos. No computar el relevo esperado como un acierto claro
de origen.

### Trazabilidad

Primera variante, productor `5bc1d508` y lector `b4730bb9`.

- Observaciones SHA-256 `fac344d2d666a7fc901b83a915b668642e1abae1b25368eb411383f6774e9812`.
- Informe SHA-256 `824e6d726db17c96b93d0519c9bf99150894cfb5555f59e34edc9812dabe2ea6`.

Segunda variante, productor `823b436c` y lector ejecutado en `a21a514e`.
El lector mantiene la huella de `5230a515`.

- Observaciones SHA-256 `fac344d2d666a7fc901b83a915b668642e1abae1b25368eb411383f6774e9812`.
- Informe SHA-256 `02824cb0846e4e21f843bf4a8d185a13c92e7458ecb0175ef1a53cde593f1113`.
- Contraste directo en `a21a514e`, SHA-256 `1ab26b96e724c03feeaabf708ee7e28068ac51f5ca89d381307e377f8b160912`.

### Nueve controles del segundo productor

Pruebas de [la variante sintética](../../crates/nexa-audiod/src/arbiter/tests/stable_rank.rs).
Para repetirlas en el árbol del segundo productor se usa el siguiente filtro.

```bash
cargo test --locked --offline -j1 -p nexa-audiod --features voice-lab \
  --lib arbiter::tests::stable_rank:: -- --nocapture
```

1. El RMS final del perdedor en el mismo cuadro no borra la única grabación
   ambigua. Se incluye un cierre cuyo nivel ya estaba en el pico en vivo.
2. Una desconexión simultánea con las altas impide certificar la sala en ambos
   órdenes. También se compara la pérdida en un cuadro previo.
3. Voz y confianza idénticas producen una sola grabación dudosa en las 24
   permutaciones de alta por las 24 de cierre.
4. El constructor normal y el observador conservan las decisiones originales.
5. El criterio anterior se mantiene ante altas en distintos cuadros, ausencia
   de marcas, PCM desigual, distinta confianza o distinta energía.
6. El veto completo sobrevive al paso de cuadro, las barreras vacías, la
   pérdida, el rechazo, una nueva alta y los vetos previos.
7. La terna de voces conserva una sola elección sin ciclos. Un empate entre
   las más débiles no vuelve dudosa a una voz claramente superior.
8. Si el ganador fuerte se incorpora después de las dos altas débiles y de
   la pérdida, conserva la duda en ambos órdenes. Una elección posterior
   independiente queda libre de esa marca.
9. Una cadena de altas no renueva indefinidamente la marca original. Tras
   su vencimiento los pares ausentes todavía impiden certificar la sala.

### Alcance de la evidencia

La primera variante falla el control 8 aunque coincide en toda la matriz
con la segunda. La segunda supera estos controles y sigue limitada al
simulador. La medición del observador comprueba por bytes dónde empieza
el recorte de cada publicación en su PCM. Registra también el índice del
último cuadro y analiza la evidencia anterior a ese cuadro. No registra
cuántas muestras de ese último cuadro llegaron. La igualdad de los archivos
de observaciones no garantiza que el extremo final de dos recortes tenga
la misma duración en muestras.

Las 6.240 filas de origen de `all_p12` reutilizan 30 fragmentos y no
permiten estimar una tasa doméstica de éxito. Tampoco se midieron la
sincronía entre dispositivos, la latencia de servicio, la transcripción,
la intención, el destino explícito ni la ejecución de la acción. En
`runtime.rs`, una grabación ambigua no abre la continuación local, pero
todavía puede contener un destino explícito. Las 12 recuperaciones quedan
como material de evaluación sintética. No habilitan acciones ni una
promoción. La existencia de una barrera por cuadro es una condición
del experimento. La cota de tiempo para privacidad y el reloj de
inferencia no prueban que dos micrófonos hayan muestreado a la vez.
