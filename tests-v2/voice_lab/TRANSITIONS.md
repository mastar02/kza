# TR1 v1 · Cambios observados en la casa simulada

Protocolo de laboratorio del 16 de diciembre de 2026. El doble habitual
inicia lámpara y Cosmos apagados. Un apagado puede recibir confirmación
aunque el estado ya fuese el solicitado. TR1 repite las mismas lecturas
desde cuatro estados iniciales para separar esos casos.

## Ejecución

Usar exclusivamente un JSONL sintético de `synthetic_voice_decisions`
ya verificado por la campaña, sin etiquetas del resultado esperado.
`READS` es su ruta absoluta. `OUT` es un directorio privado existente.
Ambas ubicaciones deben ser canónicas y estar fuera de Git. La entrada
debe ser un archivo regular sin enlaces. Cada salida se crea con
`create_new` y modo 0600. Descartar una corrida incompleta.

```sh
cargo test --locked --offline -p nexa-brain --test voice_lab transitions::
for initial in off_off off_on on_off on_on; do
  env -u NEXA_LAB_SUGGESTION \
    NEXA_LAB_DECISIONS="$READS" NEXA_LAB_CONCURRENCY=4 \
    NEXA_LAB_INITIAL="$initial" NEXA_LAB_TRANSITIONS="$OUT/$initial-silent.jsonl" \
    cargo test --locked --offline -p nexa-brain --test voice_lab \
      synthetic_voice_transitions -- --ignored --exact || exit 1
done
```

Cada invocación requiere un valor exacto de `NEXA_LAB_INITIAL`, primero
lámpara y después Cosmos. Para ensayar las propuestas del doble local,
sustituir `env -u NEXA_LAB_SUGGESTION` por
`env NEXA_LAB_SUGGESTION=turn_on` o `env NEXA_LAB_SUGGESTION=turn_off`
y usar destinos distintos. Los límites de concurrencia son 1, 2 o 4,
con 1 por defecto. `synthetic_voice_decisions` sigue escribiendo únicamente
en `NEXA_LAB_RECEIPTS` con su estado inicial fijo y su esquema anterior.
Las dos variables nuevas se leen exclusivamente en el test TR1.

## Recibo TR1 v1

Se reutilizan el analizador de entradas, el reloj, la configuración de
Brain y la enumeración de solicitudes HTTP de la prueba original. Cada
recorte abre su propia casa y sesión. El lote conserva el orden de entrada,
el SHA-256 de los bytes de todo el JSONL en `input_sha256`, el índice de
recorte, el perfil del simulador y los indicadores de concurrencia.
La envoltura comprueba procedencia, huellas, grilla completa y estado
inicial de cada fila antes de evaluar. Cada recibo agrega únicamente
`transition`. Este ejemplo representa apagar la luz local desde `on_on`.

```json
{
  "transition": {
    "before": {"light_on":true, "cosmos":true, "brightness":255, "rgb":[0,0,255]},
    "after": {"light_on":false, "cosmos":true, "brightness":255, "rgb":[0,0,255]}
  }
}
```

Ambas observaciones se leen bajo el mismo bloqueo de `House`, antes de
arrancar Brain y después de detenerlo. `light_on` y `cosmos` son booleanos.
`brightness` y los tres componentes de `rgb` son enteros de 0 a 255.
La lámpara empieza al máximo en azul y conserva sus atributos al apagarse.
Un ajuste al 40 % equivale a 102. La lectura abarca estos dos dispositivos.

## Interpretación

* Comprobar por separado admisión, POST en orden con argumentos exactos,
  comprobante de raíz y hojas, confirmación y estado observado. Registrar
  discrepancias aunque falte la confirmación. Un POST confirmado que
  conserva el estado puede ser idempotente. La ausencia de envíos y la
  igualdad de estados son observaciones distintas.
* Un apagado de lámpara conserva Cosmos. El de habitación envía primero
  el apagado de Cosmos y luego el de la lámpara. Comparar también brillo
  y RGB. Los extremos iguales pueden ocultar cambios intermedios, por eso
  se conservan todos los envíos y comprobantes, incluso en controles.
* En consultas de estado, `measure.correct_reply("state", ...)` presupone
  la luz apagada. Con `on_off` y `on_on` corresponde «La luz está encendida
  al 100 por ciento.». Exigir además respuesta completada y ausencia de
  efectos. Evaluar la respuesta contra el estado anterior.
* Conservar el denominador original por estado y sugerencia. Las ondas
  sin publicación carecen de recibo. Comparar por los mismos ID e índices.
  Las repeticiones de una lectura son dependientes. Los tiempos de pared
  pueden variar. El resultado sólo describe el simulador y no acredita
  cambios físicos ni habilita acciones.
