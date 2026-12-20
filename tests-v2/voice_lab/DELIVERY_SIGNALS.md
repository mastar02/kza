# FT64 — La misma entrega con once tratamientos de señal

## Pregunta y límites

Protocolo cerrado el 20 de diciembre de 2026 antes de ejecutar el lector.
¿Cambian la lectura y la decisión si se conserva toda la voz publicada,
se cambia sólo la señal que recibe el transcriptor y se respetan las
condiciones de origen originales?

Se mantienen los 1.204 ejemplos sintéticos BA1 de FT63. Éste es un ensayo
condicionado a la existencia de una entrega de orden en FJ2 de ida sobre
la versión 2.5.52. Hay 312, de las cuales 132 son pedidos y 180 controles.
Ninguna técnica que empiece aquí puede rescatar los 90 pedidos que no
llegaron. Se conservarán en el total. No hay selección nueva de sala ni
reanálisis del nombre para conceder permisos. Un control de televisión o
conversación no se convierte en pedido por acuerdo de lectores.

## Señales y orden

La tabla de FT64-I (`21e9143a`) vuelve a comprobar los archivos de FT63-I
y BA1 y cada una de las 312 huellas PCM. Para cada señal se usa la
frecuencia de 16 kHz, el primer recorte completo y sus extremos originales.

| Vista | Tratamiento |
| --- | --- |
| `native` | Los mismos bytes f32le que recibió el trabajador |
| `left160`, `left320` | 160 o 320 ms de ceros antes del recorte |
| `both160`, `both320` | 160 o 320 ms de ceros en cada extremo |
| `level` | Una ganancia constante para un pico de 0,80, limitada a cuatro veces |
| `hp100` | Pasaaltos de primer orden de 100 Hz, iniciado en el primer valor para evitar el impulso de arranque |
| `hp_level` | Ajuste de nivel sobre el pasaaltos anterior |
| `level_both160` | 160 ms de ceros en cada extremo después de ajustar el nivel |
| `review_peak`, `review_hp100` | Réplicas de los tratamientos digitales de revisión del producto, con pico 0,75, ganancia máxima de cuatro y redondeo a S16. En el segundo el filtro se inicia en cero |

Se verificaron 3.432 pares de ejemplo y vista y 3.322 ondas distintas antes
de decodificar. El orden canónico de identificadores, vistas y SHA-256 de
PCM tiene huella `c33c228275ff65b92ee1ef687481564bd6e446223073494d5d5ae8f16e14b854`.
Se mantienen también las coincidencias entre tratamientos. Los valores
artificiales de borde nunca modifican el instante de inicio, el nivel RMS,
la longitud original que ve el cerebro ni las decisiones de captura.

El piloto son los mismos 11 ejemplos de ajuste del piloto FT63. La serie
principal usa todas las entregas. En el orden de ida se rota la primera
vista una posición por entrega para repartir los turnos de ejecución. La
vuelta recorre la lista completa de llamadas al revés. Cada dirección carga
un trabajador nuevo y hace una prueba de calentamiento con un segundo de
ceros. No se cuentan dos veces las entradas para estimar precisión.

## Lector y verificación

Se usa el servicio de transcripción de FJ2 con un único cliente de prueba
sobre un socket Unix privado y efímero. Las llamadas son secuenciales y
pasan por el método `Transcribe`, el validador de PCM y la cola de comandos
del producto. Se conserva el modo COMMAND, modelo local Whisper v3 turbo
en GPU 0 FP16, idioma español, búsqueda con ancho 5, temperatura cero, sin
indicaciones, vocabulario añadido ni filtro de voz del motor. Inventario
del lector en Linux con los cinco archivos y la plantilla del repositorio,
huella `0db8178a0d433f746af26b1cca1af6fad58a5649c70c67458f3971dd12c837ab`.
No se conecta a la instancia de la casa. El tiempo de espera de la prueba
de laboratorio no representa el plazo de la aplicación.

Se comprueban por separado los dos extremos de cada llamada, incluso para
vistas de sonido idéntico. Se valida el orden, tamaño, huella de la señal,
intervalo del servicio, modelo, huella del texto, latencia comunicada y los
bits de los tres valores de calidad. Un error de transporte invalida la
serie. Una lectura vacía válida se mide como tal. Se separan cambios de
texto, de palabras normalizadas y sólo de puntajes. La medición comprende
tiempos de cliente, servicio e inferencia, consumo de CPU y máximos de
memoria y de uso de GPU observados. No incluye espera por voz o actuación.

## Resultados previstos y criterio de decisión

El texto esperado de BA1 es la referencia léxica. La lectura observada en
FJ2 y la réplica nativa de cada dirección son comparadores distintos.
Se publicarán por separado coincidencia de frase y nombre, WER, dirección,
omisiones, pérdidas de marcadores en controles, variación entre pasadas,
pedidos literales y variantes, evaluación separada y los apagados de luz.
No se atribuirá una mejora a una vista si ya existe esa diferencia entre
FJ2 y la misma vista nativa, o si se invierte al repetir. La velocidad de
cada lectura no prueba la capacidad de atender peticiones en simultáneo.

La mera ganancia léxica nunca habilita la vista en producción. Para medir
el efecto posterior se necesita el ensayo FT63 con los puntajes emitidos
por el motor, la evidencia original de captura y una casa simulada. Una
relectura ausente, corte, contradicción o falta de recibo no puede contarse
como un éxito. No se introducen etiquetas como texto del transcriptor.
La evaluación separada ya se examinó en estudios anteriores y sirve como
regresión. Haría falta otra reserva independiente para sostener un cambio
de producto.

## Uso

Con los mismos archivos sellados, entorno sin red y árbol limpio, ejecutar
`python -B -m delivery_signal_runs ROOT --preflight` y luego la ejecución sin
ese indicador. Se puede añadir `--pilot` a ambos comandos. El perfil del
piloto se mantiene separado. Con `--verify SHA256` y el mismo commit se
recalculan todas las métricas desde las llamadas conservadas, sin otra
inferencia. La verificación también exige la identidad de los modelos,
archivos y dependencias originales. Sólo se imprime el sello en caso de
éxito. Los archivos sintéticos de diagnóstico quedan en una raíz privada
fuera del árbol. La verificación no envía audio ni mensajes al servicio.

## Simulación de cada decisión

El lector almacena únicamente transcripciones de las señales sintéticas
del inventario. Antes de aceptar una comparación se exige volver a ver
los 1.204 casos y 312 entregas con los mismos sellos. También se exige
reproducir sin diferencias los recibos de la prueba FT63 en ambos órdenes
con el modelo de conversación silencioso. El índice previo tiene huella
`e2cee8446b20b62356d5bff0095527e818396b90e94abb00990c273e063d792a`.
Una diferencia impide guardar el informe de efectos.

Con la misma revisión y entorno del lector, usá
`python -B -m delivery_signal_trials ROOT BINARY SHA256 READINGS`.
BINARY es el ejecutable de prueba compilado como indica
[FT63](DELIVERY_ECHO.md) y SHA256 su huella. READINGS es el sello de la
lectura completa. Con `--verify SELLO` se recalculan los datos publicados
sin arrancar el modelo de voz ni una segunda casa.

Se ejecutan 24 lotes de 312 entradas cada uno. En cada dirección se vuelve
a ensayar el original seguido de las once vistas. Se invierte el orden de
casos al volver. El único cambio de entrada es la lectura del transcriptor,
incluidos sus tres puntajes. Los ceros artificiales no dan más tiempo ni
señal. Las edades, el estado del micrófono, el testigo independiente y la
cola observada permanecen fijos. Se entrega sólo una lectura. Si se
necesita otra, la ausencia queda marcada. El ensayo no calcula qué habría
contestado un detector de continuación si se lo hubiera consultado.

Los grupos conservan sus denominadores aun cuando no se haya publicado
ninguna orden. El informe distingue el efecto respaldado por las
confirmaciones del simulador, la respuesta reproducida y el éxito con
cobertura completa. También señala actos con inicio perdido, resultados
sin comprobante, cambios de destino, duplicados y exposición de controles
a una respuesta o al modelo. Las comparaciones son emparejadas por caso.
Una salida agregada no puede validar sola las señales y los recibos. El
verificador vuelve a reconstruir esas entradas y verifica su orden y
huellas antes de publicar los totales.
