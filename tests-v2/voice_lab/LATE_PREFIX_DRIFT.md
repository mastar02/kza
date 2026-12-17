# LP7 · Diferencias por onda del margen de inicio

Diagnóstico posterior al primer corte de [LP5](LATE_PREFIX_POOL.md).
En 142 variantes, la cobertura pasó de 80 a 84 en ambos sentidos y los
éxitos de 40 a 40 en directo y de 40 a 41 en inverso. Estos totales motivan
el análisis. No se usan para elegir ondas ni para validar una ejecución.
La matriz es sintética y ya conocida. Sigue vigente el descarte de LP5.
No se evalúan permisos reales ni se autoriza ninguna acción o promoción.

## Reconstrucción

Desde un checkout limpio, usar la misma raíz absoluta 0700 del laboratorio
fuera del repositorio, el entorno de LP5 y los mismos argumentos de bloques
en su orden original. Sólo son válidos dos lotes de variantes, tres al
añadir las referencias o dieciséis al añadir todos los controles. Omitir
los de conexión. Para el primer corte se puede usar esta llamada.

```bash
set -euo pipefail
out="$L/lp7-drift-variantes.json"
blocks=(--block "$BLOQUE_0=$SHA_0" --block "$BLOQUE_1=$SHA_1")
python -B tests-v2/voice_lab/late_prefix_drift.py "$L" "$out" "${blocks[@]}"
```

El nombre de cada bloque omite el prefijo `lp5-`. Guardar el SHA-256 que
devuelve el programa fuera del recibo y volver a calcularlo sin sobrescribir.

```bash
python -B tests-v2/voice_lab/late_prefix_drift.py "$L" "$out" "${blocks[@]}" --verify "$SHA_LP7"
```

Para ampliar el conjunto, usar un archivo de salida nuevo con nombre
`lp7-drift-<sufijo>.json` en la misma raíz. El sufijo admite entre 1 y 36
letras minúsculas ASCII, dígitos o guiones. El informe es canónico,
privado 0600 y limitado a 16 MiB. `--verify` exige igualdad byte a byte
en el mismo checkout. No inicia servicios, inferencias ni simulaciones.

El lector verifica los cuatro registros por lote con `journey_pool.verified`,
las huellas del productor de LP5 y el vínculo original de cada intento
con el servidor. Usa las pistas sintéticas selladas del mismo montaje
para ubicar cada primera publicación y calcular el residuo de [LP6](LATE_PREFIX_RESIDUAL.md).
Recalcula los informes de LP5 y LP6. Exige identidad de matriz, ondas,
bits y pares en el mismo orden por cohorte, la misma cuenta de cambios
de sentido de LP5 y el mismo total de residuo por brazo. Al terminar
comprueba otra vez código, matriz y sellos de los lotes. Las métricas de
tiempo sólo participan de las validaciones históricas y del vínculo RPC.

## Interpretación

Los cuatro caminos son A original y B con margen, con F directo y R
inverso. Las cuatro comparaciones mantienen el orden indicado.

| Clave | Izquierda | Derecha | Qué se contrasta |
| --- | --- | --- | --- |
| `forward` | af | bf | A y B en directo |
| `reverse` | ar | br | A y B en inverso |
| `before` | af | ar | Ambos sentidos de A |
| `after` | bf | br | Ambos sentidos de B |

`summary` conserva los denominadores por comparación y cohorte. Dentro
de cada una, `before` y `after` son las sumas de izquierda y derecha.
`lost` y `gained` refieren al valor booleano de cada bit. Un alta en
`risky` es un empeoramiento. `first` cuenta la primera diferencia observable
y `changed` todas las etapas que cambiaron. `additional` mide cambios que
el comparador de LP5 no proyecta, por ejemplo sólo metadatos de calidad.
`same_input` analiza dos primeras llamadas con idénticas muestras y tamaño.
Los sentidos no son muestras independientes.

`cases` conserva cada onda con diferencias, veto en el par o riesgo,
incluso si otra onda compensa una pérdida. `position` es su índice base
cero en la matriz completa de FJ1 en el orden original, sin reagrupar ni
invertir. Incluye la categoría, el objetivo y los límites anotados. Las
cuatro vistas están en `lanes` y los contrastes en `axes`. En cada eje
`lp5_changed` conserva la igualdad original. `same` distingue clip,
primera entrada STT, salida textual exacta, palabras normalizadas y calidad.
Un nulo indica que no hay dos observaciones comparables.

Se usa esta precedencia diagnóstica, sin atribuir causalidad al orden.

1. `capture` compara contadores de las cuatro salas, con escritorio,
   living, cocina y hall en ese orden. Un contador ausente vale cero
   en las cuatro. La identidad de la onda de entrada debe coincidir.
2. `window` compara ubicaciones y contenido de dos primeras órdenes
   publicadas. `publication` recoge presencia, selección, advertencias,
   puntajes y cambios de sombra. Sin entrega no se adjudica un recorte.
3. `stt_request` y `stt_output` comparan la primera llamada y la respuesta
   observada en el cliente. `quality` coteja los tres valores f32 del
   protocolo, incluso el signo de cero. Los textos sólo se comparan
   en memoria. `retry` señala otra lectura previa a la decisión.
4. `authorization` compara las decisiones registradas y las llamadas
   al modelo. `result` incluye recibos, cola, respuesta y cambios de la
   casa simulada. `post_turn` señala diferencias en lecturas posteriores.
   Una lectura posterior no reemplaza la primera ni explica una
   decisión ya emitida.
5. `validation`, `risk` y `score` comparan las comprobaciones finales,
   las causas de veto y el balance de éxito. En FJ1 una llamada extra
   sin respuesta vinculada puede invalidar el conjunto aun con la
   primera lectura exacta. `missing_for_attempt` registra los requisitos
   faltantes ante un intento o transición, y `missing_for_success` los
   de un pedido. Se comprueban contra los indicadores originales.

`calls` respeta el orden de los intentos. `client` es la respuesta vista
por el cliente. `reasons` mantiene ambigüedad, falta de llamada, error y
estado del servidor si hay evidencia. Un resultado disponible en el
servidor no acredita recepción. Un cambio de calidad o de palabra a
igual señal tampoco identifica la causa de la divergencia.

`window.floor` indica si el inicio perdido se pudo medir respecto del
piso sintético. `recovered_lower_samples` sólo acota las muestras con
residuo que reaparecen al extender una ventana única con igual final.
Un cero puede significar que no hubo extensión. Ante solapamiento,
saturación o evidencia insuficiente no se atribuye voz. El residuo puede
incluir ecos y no mide inteligibilidad. No se guardan señales, texto,
huellas de transcripción, identificadores de turnos ni duraciones.
