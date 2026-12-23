# AP953 · Evidencia de apagado sobre la señal completa

Protocolo exploratorio fijado el 23 de diciembre de 2026 UTC. El piloto
de doce capturas de ajuste de HX904 ya mostró un apagado que WLA1 leyó
como «papá». No tratar esa transcripción como una orden. Queremos saber
si queda evidencia de la diferencia en el audio y si se conserva al pasar
de oraciones completas a los intervalos que entrega el detector.

## Material y separación

Usar sólo síntesis local. Reabrir los 960 WAV, pares y lecturas de Turbo
de [OFF](OFF_CONTRAST.md), con los controles de integridad de WE1. Aplicar
el modelo ajustado en OFF, sin recalibrar, a las 1.204 ondas de BA1 y a
cada recorte original de BA14, como en KS826. Conservar también las ondas
sin entregas y las publicaciones múltiples. No usar las marcas de tiempo
del sintetizador para localizar el verbo. Verificar que ningún recorte de
entrenamiento coincide por bytes con el material de transferencia. No
contar como voces nuevas las dos pasadas ni las dos vistas del mismo caso.

Los conjuntos ya se usaron para estudiar otros métodos. La validación
reutiliza dos voces, la transferencia puede compartir voces y textos con
el ajuste y las capturas dependen del sistema que las produjo. Los números
no son una estimación del rendimiento en la casa. No se accede al archivo
de pedidos, micrófonos, servicios ni dispositivos.

## Señal

Reutilizar exclusivamente en este laboratorio el modelo local mHuBERT-147
de KS817, hasta la capa nueve, CPU con cuatro hilos. Procesar cada señal
mono íntegra a 16 kHz con el mismo frente, sin relleno, recortes nuevos
ni etiquetas. Retener tres vistas de cada matriz de 768 columnas.

* `mean` usa la media temporal.
* `thirds` concatena media y desvío poblacional de cada tercio consecutivo.
* `eighths` concatena las medias de ocho partes consecutivas.

Partir los cuadros con `numpy.array_split`, acumulación en float64 y
salida en float32. Identificar explícitamente las señales sin ocho cuadros.
Verificar las huellas de estados y vistas al recorrer las mismas señales
en el orden contrario. Medir carga, latencias de extracción, memoria y
tiempo por segundo de señal. No guardar audio nuevo, estados, pesos ni
vectores por frase en disco.

## Comparación

Reutilizar el ajuste en 204 pares primarios de WE1 y su normalización,
regresión y umbrales sin búsqueda de parámetros. En OFF medir primero
dejando fuera la plantilla, luego con todo el ajuste. Separar voces de
ajuste y validación, primarios y adicionales. Comparar margen positivo y
umbral estricto con Turbo. Contar por grupo ambos lados, pares completos,
cambios, falsos positivos y negativos. Informar los gemelos de cita
recortada, las preguntas y los homófonos aunque tengan el mismo audio.
Una diferencia casual de prosodia no demuestra una distinción semántica.

Aplicar sólo el modelo de todo el ajuste a BA1 y BA14. Medir por conjunto
y total las alarmas en F02 y F04 por separado, en los demás pedidos y en
cada clase de control. Comparar señal completa con primera entrega y con
cualquier entrega por onda. Informar duplicaciones y omisiones sin imputar
un acierto a un recorte ausente. Los aciertos en acciones no relacionadas,
prohibiciones, citas, cancelaciones y controles sin nombre se cuentan como
falsas alarmas del verificador. No inferir una ejecución ni un destino.

Cualquier alarma falsa, incluso en los gemelos ambiguos, veta el uso de
la evidencia como decisión. Un modelo que rechaza todo tampoco sirve.
Ninguna salida autoriza un cambio en el detector, en las reglas de la
casa o en producción. Se preservan todos los vetos de ensayos anteriores.
