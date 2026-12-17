# SB1 · Energía por banda del recorte privado

**Estado** `proposed`, 17 de diciembre de 2026 UTC. Base `53044d39`.
Fijado antes de integrar o medir. Aplicable sólo a recortes autorizados
en KZA. No se reproducen por parlantes ni se descargan. No cambiar la
selección de canal, el firmware, la autorización, el audio que se envía a
los reconocedores, el historial ni las respuestas habladas.

## Pregunta y alcance

A igual energía total, un tono grave, una señal con banda superior
atenuada y una voz pueden dar niveles parecidos. ¿Cuánto de cada toma
queda por debajo de 125 Hz, y cambia el reparto al filtrar o al elegir
la otra salida del mismo micrófono? Comparar sólo las mismas muestras
y tener en cuenta el nivel, los ceros, el recorte y los bloques con
actividad. La relación entre bandas no es SNR ni permite diagnosticar
un problema físico, la presencia de una persona o el sentido de un pedido.

## Medida congelada

Usar la misma entrada de `Levels` después de preparar cada perfil y
antes de transcribir, fuera del bloqueo de consentimiento. PCM exacto
S16/32768 en F32LE mono a 16 kHz, entre una y 112.000 muestras. Fallo
local o entrada vacía, inválida o toda en cero dejan ausente el dato.
No modificar la entrada ni retener series. Usar muestras cero fuera de
la toma. Incluir todos los inicios -256, 0, 256, … menores que la longitud.
Para n entre 0 y 511, ventana senoidal `sin(π × (n + 0,5) / 512)`.
La suma de los cuadrados de las dos ventanas que cubren cada muestra es
uno. Conservar la continua, sin normalizar cuadros individuales.

Calcular en doble precisión la DFT de 512 muestras de cada ventana.
Sumar el cuadrado de la magnitud, duplicado salvo en continua y Nyquist,
para los índices de frecuencia de 0 a 3, 4 a 31, 32 a 127 y 128 a 256.
Los cortes a 125, 1.000 y 4.000 Hz pertenecen a la banda superior.
Verificar la conservación de la energía contra el PCM completo antes
de proyectar. Normalizar por la energía total y repartir cien puntos
enteros por restos mayores, con desempate por índice menor. Poner a cero
los búferes de señal y espectro tras su uso. Sólo podrán sobrevivir en
la ventana privada cuatro enteros no negativos de suma 100 por variante.
Prohibido conservar fases, picos de frecuencia o magnitudes por instante.

## Contrato privado

Ampliación opcional del panel privado, en último lugar tras
`voice_bounds: true`, con `signal_bands: true`. Para la solicitud interna
a Brain se exige también toda su cadena previa de capacidades. Rechazar
saltos, valores falsos o nulos y consultas ajenas a revisión privada.
La única ubicación de la respuesta es
`signal_trials.<perfil>.levels.bands`, un arreglo de cuatro porcentajes
JSON enteros sin signo entre 0 y 100 que suman 100 en el orden indicado.
Opcional incluso si se negoció y aunque no haya medición Silero.
Requiere niveles y repetición válidos y señal no muda, `peak_abs > 0`
y `zeros < samples`. Nunca aceptar valores nulos, booleanos, fraccionarios,
rangos, longitud o suma imposibles, ni campos fuera del lugar previsto.
Los clientes viejos deben recibir exactamente la proyección anterior.
No permitir `bands` ni `signal_bands` en respuestas ordinarias, anidadas
o enviadas por otros medios. Mantener la pausa con borrado, la caducidad
original, la autorización de sala y el control de vigencia.

La vista privada presentará los cuatro intervalos en español por variante,
la ausencia de muestra y la advertencia sobre señales muy tenues. No
proponer un perfil ganador sólo por el reparto de energía. No guardar en el
navegador ni copiar audio, contenido de conversaciones o texto al registro.

## Evidencia necesaria

Comparar contra un segundo cálculo NumPy independiente con impulsos en
los extremos, ruido, tonos, cambios de signo, ceros, señales apenas
perceptibles, duraciones límite y una matriz de recortes sintéticos.
Exigir igualdad de porcentajes salvo empates numéricos documentados de
una unidad. Verificar también entradas inválidas y supresión por contrato.
Para 100 ensayos optimizados a siete segundos cada uno, exigir p95
inferior a 15 ms y p99 inferior a 25 ms sin llamadas de E/S ni inferencia.
No incorporar el cambio si modifica la señal, la interpretación o los
permisos, aumenta la exposición de datos, deja mediciones después de la
pausa o afecta de forma medible la atención de pedidos.
