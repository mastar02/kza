# WN10-J · Preparación fría de la lectura literal por solicitud

Propuesta del 17 de diciembre de 2026, fijada antes del ensayo. En
[WN10-H](PRIVATE_LITERAL_START.md) las dos primeras réplicas conservaron
29 de 29 pares. En la tercera, al comenzar por la señal de 6.560 ms,
la lectura nativa B tardó 1.816,05 ms, el replay 2.008 ms y los 28 pares
posteriores encontraron ocupado en ambos brazos. Contrastamos si separar
la carga inicial del cómputo sobre la señal evita esa pérdida dentro
del plazo del cliente.

## Variación única

Conservar íntegramente los 28 casos, las referencias WN10-R, el orden,
la CPU, las comprobaciones de paridad y la privacidad del
[protocolo WN10-D](PRIVATE_LITERAL_RPC.md). En REVIEW preparar únicamente
los pesos del lector literal cuando B lo solicita y aún no están listos,
antes de la inferencia de Large. La preparación no recibe PCM. Su tope
propio es 1.600 ms. La evaluación opcional de la señal vuelve a 900 ms
dentro de los 2.000 ms de replay que incluyen base y dos velocidades.
Siguen vigentes los 100 ms de margen, la cancelación y el límite total
de 18 s del cliente, que incluye la preparación. Sin solicitudes de
calentamiento, reintentos, demoras añadidas ni otro permiso.

Cada réplica se ejecuta en un proceso nuevo, con sesión y socket nuevos.
La caché de archivos del sistema operativo puede seguir caliente.

1. Réplicas 1 y 2 con el primer par AB de la primera señal de WN10-H.
2. Réplica 3 con el primer par AB de la más larga, primer índice en caso
   de empate, igual que en WN10-H.
3. Réplica 4 con ese mismo par en orden BA. B es la primera RPC, antes
   de que A pueda cargar Large o el replay.

A cada par de arranque siguen los mismos 28 pares alternando AB y BA
desde AB. Cada brazo conserva los fallos en el denominador. Una llamada
ocupada no se sustituye por una repetición.

## Relojes y regla de descarte

Registrar por solicitud el tiempo de cliente completo, el replay del
servidor en milisegundos y, cuando ocurran, preparación en frío y evaluación
nativa por separado en nanosegundos. Para ambas usar el inicio relativo
al inicio de la RPC para atribuirles su ventana incluso si vuelven después
de la respuesta. Medir hasta el retorno. Registrar disponibilidad de sesión
y resultado, incluidos los fallos. No sumar percentiles ni restar la carga
al tiempo de cliente. Separar arranque y serie, comparación pareada B menos
A y los estratos de WN10-D. Ningún texto, huella de texto, PCM, etiqueta
por caso ni ruta privada en el recibo.

Exigir en **cada réplica** 29 de 29 pares en paridad, las 58 RPC y sus
replay completos a tiempo, una única preparación satisfactoria en la B
de arranque, anterior a la evaluación, y las 29 evaluaciones B con sesión
ya lista. Ninguna de estas etapas puede alcanzar su límite ni terminar
fuera de su RPC. A no puede preparar ni usar el lector. Cualquier ausencia,
desacuerdo, preparación adicional o tardía, ocupado o exceso descarta
equivalencia. Informar la serie aunque falle el arranque. Esta prueba
sintética no estima caudal concurrente, calidad semántica o latencia
de servicio real y no habilita acciones.

## Reproducción

Con el entorno, las variables y el arreglo de argumentos de WN10-D,
ejecutar por separado para cada valor de `i` de 1 a 4. Conservar el SHA-256
externo de cada recibo y verificarlo con el mismo valor de `i`.

```bash
python tests-v2/voice_lab/private_literal_rpc.py "${args[@]}" --replica "$i"
python tests-v2/voice_lab/private_literal_rpc.py "${args[@]}" --replica "$i" --verify "$RPC_SHA"
```

Los archivos nuevos son `wn10-rpc-j1.json` a `wn10-rpc-j4.json`.
El sello acredita integridad, y `all_equal` indica el resultado de la
réplica. La verificación reconstruye el informe sin abrir el socket ni
ejecutar los modelos. Para WN10-H conservar el código de `69f4f5a5`.
