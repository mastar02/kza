# Selección sintética entre cuatro salas

Este ensayo mide a qué sala se atribuye una activación cuando cuatro micrófonos
tienen versiones distintas del mismo pedido. Ejecuta las cuatro instancias reales
de `RoomPipeline` con un único `WakeArbiter`, las colas de captura, el final de
frase, la gestión de fallos y la publicación en memoria de `AudioService`.

## Ejecución

Usá un checkout limpio con las dependencias de Cargo ya disponibles localmente.
El banco `tune` debe estar congelado según [el laboratorio de voz](README.md).
El directorio del informe debe existir fuera de Git y del banco, y el archivo de
salida debe ser nuevo. En Linux ejecutá como `yo`.

```sh
python3 tests-v2/voice_lab/array_lab.py "$TUNE" "$EVID/array.json"
python3 tests-v2/voice_lab/array_lab.py "$TUNE" "$EVID/array-full.json" --full
```

El primer comando selecciona una frase por voz según la semilla 20261215.
Usa `tune-0-006-0`, `tune-1-014-0` y `tune-2-009-0`. Cada frase pasa por ocho
perfiles, cuatro rotaciones y dos órdenes de entrega, en total 192 pruebas.
Con `--full` se recorren los 51 pedidos `near` del conjunto de ajuste, en total
3264 pruebas. Las distintas mezclas de una misma voz están correlacionadas.

El lanzador valida el banco completo con `experiment.validate_bank` antes y
después de la medición. Rust comprueba también el SHA-256, el formato y los
márgenes de cada WAV cargado. El plan sólo lleva identificadores sintéticos,
marcas de tiempo, parámetros y hashes. El lanzador prepara las variables
`NEXA_ARRAY_BANK`, `NEXA_ARRAY_PLAN` y `NEXA_ARRAY_RESULTS`, ejecuta el test
ignorado `synthetic_array_election` con Cargo offline y un único trabajo, y borra
el plan y las observaciones temporales. Conservá el JSON final para comparar
el mismo `plan_sha256` y `bank.manifest_sha256` entre commits. Un fallo de
validación o del ejecutor devuelve 2. El código 0 indica que hay una medición
completa, incluso si se perdieron todos los pedidos.

## Reserva experimental entre tres o cuatro salas

El modo normal usa la [política operativa de dos salas](../../docs/runbooks/2026-12-13-confiabilidad-voz-y-casa.md#recuperación-entre-salas).
Para comparar otra política repetí el comando con otra salida y
`--group-recovery`. El plan y su SHA-256 deben coincidir. Solo esta opción
del binario de pruebas pide la característica de Cargo `voice-lab` y
construye el árbitro experimental. El servicio usa el constructor habitual
incluso si están activas todas las características. No hay una opción de
producción que lo cambie.

En el ensayo, si un único competidor termina sin habla y los demás
concuerdan en que hubo voz, se puede reservar una sola copia. La voz tiene
que sostener al menos el doble de potencia relativa al umbral de su sala que
cualquier otra. Una pérdida de trama o de micrófono, un segundo rechazo,
una orden nueva o el vencimiento cancelan esa posibilidad. Una publicación
recuperada en este ensayo nunca es un permiso para usar la sala del ganador.

## Condiciones de la simulación

Los roles relativos 0 a 3 rotan por escritorio, living, cocina y hall. La señal
de origen se obtiene del mismo WAV de 16 kHz y 16 bits para todos los roles.
En el perfil base se multiplica por 1, 0.47, 0.27 y 0.15. Se añade a cada canal
ruido de amplitud 0.002 con signo determinado por xorshift32. Luego se aplica la
ganancia y se limita la señal al rango de −1 a 1. El perfil de empate comparte
también la secuencia de ruido. Los retardos de cero a dos bloques representan
desfases de captura simulados. Un bloque contiene 1280 muestras y dura 80 ms.

La etiqueta sintética de voz requiere solapamiento con la frase y RMS de al menos
0.003 en la fuente antes de modificarla. Se excluyen los golpes y los canales sin
señal. Cada micrófono recibe un único disparo artificial, incluso en el control
de silencio. El disparo ocurre en el bloque que contiene el inicio más el retardo
de la señal y el desplazamiento de `wake`. El umbral del detector es 0.4.
`signal`, `gain` y `score` se expresan en milésimas en el plan.

| Perfil | Cambio respecto a la mezcla base | Qué se evalúa |
| --- | --- | --- |
| `clear` | La voz sobresale más en el rol 0 | Elección del origen |
| `early_far` | El rol 1 se activa 320 ms antes del origen con puntuación 0.96 frente a 0.68 | Elección del origen pese a la ventaja inicial |
| `gain` | El rol 0 tiene ganancia 0.55 y el rol 1, 1.95 | Elección ante niveles absolutos engañosos |
| `impact` | El rol 1 recibe 160 ms de golpe sin voz a partir del disparo | Resistencia al pico de RMS |
| `invalid_far` | El rol 1 sólo recibe ruido y el golpe, con disparo artificial | Pérdidas cuando un candidato fuerte carece de frase |
| `disconnected` | La fuente del rol 0 devuelve un error tras cuatro bloques posteriores al disparo | Elección del mejor canal restante, el rol 1 |
| `tie` | Cuatro señales, retardos y puntuaciones idénticos | Publicación única y sensibilidad al orden |
| `quiet` | Sólo ruido de fondo | Publicaciones inesperadas sin voz |

La barrera recibe el aviso de inicio del VAD del bloque siguiente antes de
liberar otro micrófono. Ese aviso prueba que terminó el procesamiento del
bloque anterior, incluida la decisión de arbitraje. La caída espera el cierre
de la fuente y el retiro de su candidatura. Cada prueba se repite con el orden
inverso y los mismos datos. Si el recorrido acelerado de los bloques alcanza
la ventana de arbitraje de 1500 ms de reloj real, la corrida se invalida.

## Interpretación

- `by_profile` separa los ocho escenarios. `by_kind.source` agrupa sólo los cinco
  perfiles con origen inequívoco disponible. `by_source` desglosa esos casos por
  sala. `by_kind.fallback` mide la alternativa disponible al perder el origen.
  Una sala alternativa no autoriza acciones sobre dispositivos de esa sala.
- `selection.hits` exige exactamente una publicación en la sala prevista.
  `selection.n` conserva en el denominador las pérdidas, las salas erróneas y
  los duplicados. El empate y el silencio no tienen destino esperado.
- `lost` cuenta pedidos sin publicación. `duplicate_trials` cuenta pruebas con
  varias publicaciones y `excess_publications` suma las publicaciones sobrantes,
  incluso dentro de la misma sala. `quiet_with_publication` incluye también los
  casos con más de una publicación. `order_changed` compara las salas publicadas
  en cada par de órdenes inversos, con sus multiplicidades.
- `results[i]` corresponde a `plan.trials[i]`. Incluye contadores del servicio,
  metadatos de las publicaciones y RMS agregado en millonésimas de escala
  completa. El fondo se estima en los primeros 16 bloques. No se guarda PCM.

La simulación usa un amplificador simulado, transcripción desactivada y ventana
de continuación cero. Se limita al arbitraje bajo disparos y actividad de voz
controlados. No mide ASR, detección real del nombre, distancia física, latencia
de conversación, disponibilidad USB ni acciones domésticas. No usa Home
Assistant, modelos, altavoces ni conversaciones privadas.
