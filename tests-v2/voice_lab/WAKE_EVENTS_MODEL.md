# WN12-M · Cronología de la orden en la representación de Turbo

Propuesta del 17 de diciembre de 2026 anterior al primer ajuste. La primera
pasada de [WN8](WAKE_ENCODER.md) aumentó la recuperación y también formuló
propuestas ante controles. Una etiqueta global puede ocultar una negación
breve, una corrección final o un destinatario ajeno. Se pregunta si exigir
la secuencia completa reduce esa exposición sin perder la recuperación de
apagados. La misma representación ya vio la frase y el relleno de Turbo.
No es un detector causal ni una medición del momento en que habla una
persona. No hay permisos de ejecución, elección de sala ni síntesis.

## Población y objetivos

Fijar la agenda de ajuste de WN8
`e2b54a08b6a51dac6e650e301ac62a5cf3af1f43ed0a51138d91d974342f6bf2`.
Revalidar ambas extracciones con sus pesos, ventanas WN5-E, geometrías,
transformaciones y grupos completos reservados. Usar las 7.344 ventanas
de ajuste y 540 de diagnóstico. Sólo el ajuste contribuye a las escalas y
al gradiente. No cruzar exposiciones ni sustituir ventanas. El diagnóstico
comparte familias de voces y frases. No es una reserva externa.

Cada matriz aporta un objetivo ordenado de eventos del guion WN12-L.
Se mantienen los diez índices de [WN2](WAKE_SEQUENCE_CTC.md) y se añaden
pasado, consulta de estado y continuación en ese orden. El cero es el
blanco. Exigir que solamente los objetivos exactos `name on tail` y
`name off tail` sean ejemplos positivos con el sentido correspondiente de
WN5. No dar tiempos de alineación, voz, índice, perfil, generador, longitud
del archivo original ni transcripciones a la red. Los otros símbolos
aportan supervisión explícita, incluso si el final no se parece a nada que
se pueda ejecutar. El modelo no identifica el objeto concreto.

## Arquitectura fijada

1. Reutilizar íntegramente la normalización, las máscaras, la proyección
   temporal 1280 → 48 y los dos bloques convolucionales residuales de
   [WN8-M](WAKE_ENCODER_MODEL.md). Inicializar un modelo WN8 nuevo en
   PyTorch con la misma semilla que allí, 2026121708, y conservar sólo
   `stem` y `blocks`. No abrir pesos del clasificador anterior. Ninguna
   observación de diagnóstico interviene en la normalización.
2. Tras los dos bloques, promediar grupos consecutivos de cuatro instantes,
   unos 80 ms. Incluir el grupo parcial final usando sólo sus observaciones.
   Un grupo enteramente de relleno no contribuye. Aplicar dropout de 0,15
   sólo al entrenar y una transformación afín de 48 a 13 logits por grupo.
   Fijar a −2 el sesgo inicial del blanco. No queda la atención global.
3. Log softmax y pérdida CTC de PyTorch, reducción media con longitudes
   reales, sin ocultar pérdidas infinitas. Exigir cotas de tiempo suficientes
   incluyendo las repeticiones. AdamW en CPU con dos hilos y algoritmos
   deterministas, tasa 0,0008, betas 0,9 y 0,999, épsilon 1e−8, decaimiento
   0,01, sin foreach. Limitar la norma global a 5. PCG64 con la semilla
   anterior y permutaciones sucesivas sin volver a sembrar. Lotes de 32
   incluido el último incompleto, 18 épocas enteras. Sin selección de época
   ni variación de umbral. Registrar ambas pérdidas por época y repetir en
   otro proceso. Exigir igualdad de pesos, parámetros, historia y diagnósticos.

## Lectura y descarte

Obtener softmax en float64 y acumular por separado la masa de los dos
caminos positivos completos desde el comienzo al final. Sumar todas las
alineaciones con blanco y repeticiones contiguas de la misma unidad.
Una repetición tras blanco es otra unidad. Ni un sufijo libre ni el mejor
prefijo ni un reinicio pueden acumular masa. La suma usa el vocabulario
completo y no se renormaliza entre los dos objetivos. Conservar como
rechazo la masa restante. Conservar el umbral inclusivo 0,99 de WN8.

Comparar por onda con WN5 y con WN8 en las 2.740 señales de transferencia
ya conocidas, agenda
`c95780db5958fd7a3b5ef4c46d9e4246c7d09578a5db4cdbc332dd485a7553a0`. Exigir
idénticas las 2.567 entradas disponibles y conservar las 173 ausentes.
Informar controles, otras solicitudes, sentido equivocado, recortes,
apagados y cambios individuales por banco. Repetir directo e inverso,
cotejar las dos extracciones y medir costes por separado del codificador.
Descartar ante cualquier exposición, inversión, propuesta incompleta,
divergencia de réplicas, pérdida de un apagado correcto de WN8 o falta de
ganancia neta de objetivos con cobertura frente a WN5. No extraer una
conclusión causal sobre la pérdida por separado del cambio de red.
Incluso un resultado favorable requiere señales nuevas y verificación
de toda la cadena antes de considerar cualquier uso fuera del laboratorio.
