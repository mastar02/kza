# ML771 · Cancelaciones en la cola de un modelo

Ensayo de CPU sintético. Desde la raíz del laboratorio, con Python 3.13,
elegir por separado el directorio `workers/nexa-ml/src` de cada árbol y
ejecutar dos veces por versión en procesos nuevos.

```sh
PYTHONPATH="$src:$PWD/tests-v2/voice_lab" python -BsuP -m slot_churn
```

Comprobar el campo `slot_sha256` del JSON contra el archivo de la revisión
elegida. La base es 2.5.85 (`b68ae55e`) y la candidata es `1d8fffb0`.
Se exige que la carga esté lista y su reserva liberada antes de medir.
Se usa sólo la interfaz pública de ModelSlot con un objeto inerte, sin
modelos, grabaciones, RPC ni acceso al ejecutor. Un error o un plazo agotado
invalida la corrida completa, con salida 2 y sin métricas parciales.

## Calendario fijo

Por ejecutor, en un slot nuevo de capacidad 8 por caso, bloquear el primer
trabajo con un evento y encolar tres supervivientes numerados. Comparar
`control` sin cancelaciones con 128 intentos de 65.536 bytes cada uno.
En `turn` ceder al bucle una vez por intento, incluso tras rechazo. En
`burst` no ceder hasta intentar el siguiente pedido válido. Cancelar cada
admisión inmediatamente por su Future, siempre con el primero bloqueado.
El máximo teórico por caso es 8 MiB de cargas. Los casos son secuenciales
y tienen un límite de 15 s. Ninguna espera por tiempo determina el orden.

* `admitted`, `cancelled` y `rejected` cuentan sólo esos intentos.
  Se exige confirmación de cada cancelación por su Future.
  `executed` cuenta cancelados que aun así llegaron al modelo.
* `next_admitted` mide si el siguiente pedido válido entra de inmediato.
  Luego se ceden dos turnos a callbacks pendientes, sin liberar el primero.
  `inflight_at_probe` y `inflight_blocked` registran las reservas justo
  antes del sondeo y tras esas dos cesiones, respectivamente.
  `held` mide con referencias débiles y recolección las cargas canceladas
  aún vivas. `after` repite tras el drenaje y una consulta de comprobación.
  Son cantidades y bytes de entradas vivas, sin estimar RSS.
* `next_ns` mide desde la apertura de la barrera hasta recibir la respuesta
  válida, o vale null ante rechazo. `fifo` compara el orden de ejecución de
  todos los supervivientes admitidos. `recovery_ns` mide la consulta posterior
  al drenaje. El orden en el pool compartido puede variar entre corridas.

En reposo, alternar por parejas el orden de un retorno inmediato vía
`slot.run` y el mismo retorno por `asyncio.to_thread` sin slot. Descartar
32 parejas de calentamiento y medir 512 por camino con reloj monotónico
en ns. Informar percentiles por rango superior. Son tiempos de despacho y
retorno en este equipo, sin inferencia sobre latencia ASR, permisos ni uso real.

## ML781 · Control posterior en la CLI

Al volver de `asyncio.run`, `post_join` repite el conteo mediante las mismas
referencias débiles. Conserva `after` y no agrega esperas a las series.
Un valor mayor en `after` indica que esas entradas dejaron de estar vivas
entre las dos observaciones. No determina cuándo ni quién las conservaba.

En `to_thread` (embeddings) ya se cerró el pool predeterminado que usó
el ensayo. En `dedicated`, el cierre del slot pide terminar su propio
ejecutor sin esperar su finalización. Ahí `post_join` sólo aporta una
observación posterior. Un valor positivo en cualquiera de los dos casos
merece investigación y por sí solo no demuestra una fuga permanente.
