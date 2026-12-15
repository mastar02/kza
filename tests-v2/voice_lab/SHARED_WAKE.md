# Dos clasificadores sobre un historial de openWakeWord

El prototipo sólo se compila con `voice-lab`. La prueba ignorada exige Linux,
ONNX Runtime en CPU y el banco sintético `tune` del 15 de diciembre. Se
verifican las huellas del manifiesto, los WAV y los cuatro modelos. Usar
rutas absolutas sin enlaces y una salida nueva fuera de Git.

```sh
NEXA_LAB_BANK="$L/tune" \
NEXA_LAB_MODELS="$L/assets/models" \
NEXA_LAB_SHARED_REPORT="$L/shared-wake.json" \
ORT_DYLIB_PATH="$lib" \
cargo test --locked -p nexa-audiod --features hardware,voice-lab \
  --test shared_wake -- --ignored --nocapture
```

La cabeza principal procesa 16 vectores. P12 lee los 12 últimos del mismo
historial, sin retener audio ni copiar las representaciones. Sólo `lab_scores`
devuelve ambas observaciones. Al fallar una carga o predicción opcional se
descarta la sonda. La llamada primaria conserva sus resultados y errores.
No se modifica la autorización de comandos.

La prueba verifica desconexión de la sonda, ventana incompatible, trama
inválida, reinicio y reincorporación de P12 durante una secuencia. Luego
compara 348 WAV completos, incluidos los que superen 12 segundos. Cada
ejemplo empieza con un reinicio, 30 tramas de silencio, la onda completa y
10 tramas de silencio finales. Se exige error absoluto de hasta `1e-6` y
coincidencia de los cruces de 0,40 y 0,90 en **cada** trama, incluso durante
el arranque. Se compara la primera posición del máximo después del silencio
inicial. `waves_at_threshold` cuenta ondas que cruzan el umbral. No mide
pedidos válidos ni falsos negativos.

`timing` informa nanosegundos de reloj transcurrido. El orden de ejecución
alterna entre los dos motores independientes y la implementación compartida.
`independent` suma las dos ejecuciones independientes antes de calcular los
percentiles. `wave` mide cada onda con sus tramas de silencio y
`sampled_frame` mide una de cada ocho tramas, rotando la posición en cada
onda. La carga de modelos, la lectura del WAV, el reinicio y las aserciones
de paridad quedan fuera del cronómetro. La prueba es secuencial y no estima
carga simultánea de las salas, disponibilidad ni latencia de la casa.
