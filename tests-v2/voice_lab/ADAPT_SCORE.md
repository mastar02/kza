# SC2-S · Un detector transferido frente a P12 en HF2

## Prerregistro del 16 de diciembre de 2026 UTC

Estado propuesto. Referencia `c6bb3cad53ee379d5937eb708ae85c1e335ca89c`.
Se pregunta si una única decisión al inicio de la voz recupera invocaciones
de apagado sin perder pedidos oportunos ni exponer controles adicionales.
Se evalúan las 512 ondas sintéticas de [HF2](FRESH_SCORE.md), ya usadas.
Quedan fuera las reservas, el audio de viviendas, los cambios de umbral
y la ejecución de acciones. Un cruce sólo propone que se oyó el nombre.
Ni los controles con el nombre auténtico ni las órdenes permiten deducir
autorización, acierto de destino o ejecución.

### Entradas y reloj

`adapt_score.summarize(cases, original, rows)` recibe tres diccionarios por
identidad. Verificar la grilla exacta de `fresh_wake.grid()`, reordenar por
clave canónica y reutilizar las comprobaciones de receta, etiquetas, marcas,
PCM no repetido, longitudes y coherencia de los cinco primeros cierres de
`fresh_score.summarize`. El comparador usa únicamente el primer cierre
`p12` del argumento `original`, que corresponde a `rows` de `fresh_run`.
La verificación de archivos, huellas, modelo y recorrido causal es del
lanzador. Con sólo los índices no puede autenticarse el audio, reconstruir
el VAD ni detectar un intercambio de filas de geometría compatible.

Por onda exigir una fila de exactamente tres campos.

- `anchor` es el índice desde cero del primer cuadro completo con VAD
  de al menos 0,35 y RMS de al menos 0,002 o nulo si falta.
- `decision` es `anchor + 15`, número de cuadros consumidos al cerrar el
  decimoquinto cuadro desde el ancla inclusive. Sólo existe si caben
  todos. Los cinco cuadros anteriores usan ceros donde falte historia.
  La ausencia de ancla y la cola corta son dos omisiones distintas.
  Sin reintentos, extrapolación del final ni segundas oportunidades.
- `margin` es un flotante finito sólo si hay decisión. El positivo exige
  margen estrictamente mayor que cero. En otro caso sin decisión, tanto
  el cierre como el margen deben ser nulos. Los índices exigen enteros
  estrictos. Un booleano no es una marca ni una puntuación.

### Horizontes y mediciones

Comparar por separado dos horizontes. El principal conserva todas las
ondas y el primer cierre original de P12. El secundario incluye sólo
ondas con decisión y conserva el primer P12 si ocurrió **hasta** ese
cierre, incluso antes del ancla. Un primer cruce posterior queda ausente
a ese horizonte. Informar los denominadores y los pedidos oportunos de
P12 sin ancla o sin cola. Para parejas a horizonte limitado exigir decisión
en ambos miembros. La selección por disponibilidad no puede ocultar
pérdidas ni convertir el horizonte corto en criterio de aceptación.

En cada horizonte evaluar P12, el detector transferido solo, la unión al
primer cruce disponible y la intersección al más tardío si los dos cruzan.
Nunca atribuir retrospectivamente el segundo resultado al primer cruce.
La intersección es coincidencia en una onda, sin afirmar simultaneidad
física ni acuerdo sobre la misma palabra.

1. Mantener las ventanas exactas de HF2. El cierre tras `t` cuadros
   corresponde a `1280 × t` muestras. Es prematuro hasta `onset` inclusive,
   oportuno si supera ese inicio y llega hasta `end + 12 800` inclusive y
   tardío después. Sólo un pedido oportuno cuenta como acierto. Separar
   ausencia de cruce, relación con las marcas del nombre y retardo firmado
   desde el inicio, en milisegundos de señal. Informar también retardo
   pareado donde ambos métodos dan un pedido oportuno.
2. Informar total, grupo, perfil, voz sintética e intención. Distinguir
   192 pedidos, de ellos 64 apagados, 192 rivales fonéticos, 64 menciones
   y 64 vocativos sin orden. Cualquier cruce en un control es exposición
   aunque ocurra fuera de ventana. Una mención puede iniciar antes que el
   nombre. Los vocativos sin orden contienen una invocación genuina.
3. Emparejar por voz, perfil e índice común los 192 pedidos con su rival.
   Contar los cuatro resultados de pedido oportuno y cruce rival, las
   mejoras y pérdidas de pedido oportuno con rival sin cruce y cuántas
   dependen de que el rival no tenga puntuación transferida. Distinguir
   explícitamente la abstención de un margen evaluado no positivo.
4. Frente a **P12 completo**, para cada brazo alternativo, son bloqueos
   cualquier pérdida de pedido oportuno, cualquier exposición nueva por
   clase de control y añadir o adelantar un cruce prematuro o anterior al
   nombre. Exigir al menos un apagado oportuno donde P12 no cruzaba nunca.
   Los cambios de prematuro o tardío a oportuno se informan por separado.
   No compensar pérdidas con ganancias ni escoger la fusión más favorable.

El informe devuelve sólo agregados de categorías cerradas. Los cuantiles
describen el reloj de la señal sintética, no el cómputo. Las voces, los
textos y los fondos se repiten. No estimar falsos positivos por hora ni
generalizar a una casa. Siempre `opens_reserve=false` y
`production_authorized_by_report=false`.

## Consulta del informe

La salida `nexa-adapt-score-v1` usa los brazos `p12`, `adapt`, `union` e
`intersection` en ambos horizontes. Los índices se interpretan igual en
`summary`, `by_group`, `by_profile`, `by_voice` y `by_intent`. Por ejemplo,
para localizar pedidos ganados o perdidos y las nuevas exposiciones a
vocativos sin orden, consultar las comparaciones del horizonte completo.

```python
r = adapt_score.summarize(cases, original, rows)
comparacion = r["summary"]["full"]["paired"]["adapt"]
apagados = comparacion["timely_off"]
sin_orden = comparacion["new_named_nonorder"]
reloj = r["by_intent"]["off"]["anchors"]["decision_timing"]
pares = r["rival_pairs"]["full"]["arms"]["adapt"]
```

- `anchors` separa `no_anchor`, `short_tail`, `negative`, `zero` y
  `positive`. Sólo los últimos tres suman `decided`, el denominador de
  `prefix`. `decision_timing` cuenta el momento de la única oportunidad
  de cierre, sea cual sea el signo. `anchor_before_onset` cuenta cuadros
  de ancla cuyo final no supera el inicio de la señal objetivo. Todos los
  retardos se miden desde `onset`. El cierre del ancla se mide al final
  de su propio cuadro, 14 cuadros antes de la decisión.
- `full` incluye a todos. `prefix` conserva incluso las ondas donde P12
  sólo cruza después del cierre del detector transferido. La cantidad de
  esos cruces censurados aparece en `anchors.p12_after_decision`.
- En `paired`, `both`, `gained`, `lost` y `neither` particionan la muestra
  correspondiente. Una ganancia en `control_exposures` indica mayor
  exposición. Un valor positivo en `timely_delta_ms` indica respuesta
  acústica posterior a P12. `timely_off.gained` incluye mejoras de tiempo
  y `new_timely_off` sólo admite recuperaciones de silencio total de P12.
- En `rival_pairs`, `request_only` exige pedido oportuno y ausencia de
  cruce en su rival. `request_only_by_rival_score` desglosa estos casos
  por el estado del detector transferido en el rival, también al estudiar
  P12 y las fusiones. Un rival sin decisión no aporta evidencia de que el
  modelo haya discriminado su nombre. `by_intent` sigue la intención del
  pedido de la pareja. La comparación usa el horizonte propio de cada
  señal y sólo admite pares con ambas decisiones en `prefix`.
