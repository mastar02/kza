# HF19 · Misma señal con dos estados del detector de voz

**Protocolo propuesto** el 17 de diciembre de 2026 UTC sobre
`d8d35e3e`, antes de medir. Pregunta previa al uso de [HF18](VOICE_PAIRS.md).
Si ambos canales tienen exactamente las mismas muestras, ¿con qué
frecuencia difieren sus etiquetas de voz sólo por el historial del VAD?

## Entrada fija

Usar las 184 ventanas de [HF5-C](PEER_VOICE.md), misma regeneración y
orden. Sello de la serie de SHA-256 de PCM S16LE
`628493071efafbbd670e42ab670f533aac3f65bb7fadd6ef5bebb10f386ab100`.
Silero local y CPU, huella
`1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`.
No usar micrófonos, grabaciones reales, acciones, texto de conversaciones
o un servicio de inferencia. No escribir PCM. Es una prueba de método,
con voces y controles de ajuste reutilizados.

Por cada índice de ventana, desde cero, comparar la etiqueta del
trabajador alternativo real de Rust y los 25 picos fríos con diez
historias del VAD activo. Cada historia empieza con un reinicio completo
del estado. Mantener las 32.000 muestras de la ventana objetivo intactas.
Los cuadros anteriores no participan en los 25 picos evaluados.

| Brazo | Historia antes de la primera muestra objetivo |
| --- | --- |
| cold | Vacía |
| phase | 256 muestras a cero, sin completar una inferencia |
| zero24, zero25 | Últimos 24 o 25 cuadros de la ventana 180, silencio |
| white24, white25 | Últimos 24 o 25 cuadros de la ventana 144, ruido blanco |
| main24, main25 | Últimos 24 o 25 cuadros de la ventana 0, voz principal |
| edge24, edge25 | Últimos 24 o 25 cuadros de la ventana 1, comienzo de voz al final |

Un cuadro tiene 1.280 muestras. Con 24 cuadros previos la frontera
coincide con la de un bloque de 512 muestras. Con 25 quedan 256
muestras por evaluar. `phase` aísla la fase de muestreo, con estado
recurrente y contexto a cero. Una historia con voz puede introducir
actividad residual en el comienzo de un control sin habla.

## Comprobación independiente

La prueba nativa recorre los índices y los diez brazos en el orden de
la tabla y repite invirtiendo ambos órdenes. Cada pasada vuelve a abrir
la instancia del activo y reinicia el estado antes de cada brazo. El
lector alternativo empieza en frío para cada índice. Emitir sólo una
línea por índice, encabezada por `HF19 `, seguida del objeto JSON
con claves exactas `order` (`forward` o `reverse`), `index`,
`pcm_sha256`, `peer` (booleano) y `peaks` (objeto con los diez
brazos y 25 enteros u32 por brazo, bits IEEE de cada f32).
Verificar identidad de la señal, el orden, los picos entre pasadas y la
clasificación del trabajador con respecto a la columna fría.

Un lector independiente en Python calcula todos los picos por bloques
de 512 y conserva el máximo en el cuadro donde termina cada bloque.
Repetir la comparación sin red con la misma versión de ONNX Runtime.
Cualquier divergencia de picos entre los dos lenguajes, dato ausente,
error de orden, entrada extra o contradicción del trabajador invalida
la medida. Conservar huellas de código, entorno, modelo, resultados y
la configuración completa para la repetición. Validar la repetición
contra el sello de la primera medida. No elegir el historial con mejor
resultado después de observar los datos.

Publicar las cuatro categorías sintéticas de HF5 por separado, incluidas
las 40 sin voz. Informar para cada brazo los positivos de tres picos
consecutivos mayores o iguales a 0,50, los cambios en ambas direcciones,
las ventanas con algún pico distinto y los casos en que el alternativo
es positivo y el activo carece de picos. Los últimos podrían parecer una
ventaja del segundo canal aun con entradas idénticas. No acumular los
dos órdenes como si fuesen hablantes independientes. Mantener el análisis
separado del enrutador y de cualquier decisión de producción.
