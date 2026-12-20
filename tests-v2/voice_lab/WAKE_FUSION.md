# WN14 · Dos representaciones del mismo pedido antes de decidir

## Propuesta experimental del 17 de diciembre de 2026 UTC

WN11 combinó los votos ya emitidos. Entre WN6 y WN8 hubo 116 aciertos
completos en 270 pedidos pertinentes y 35 exposiciones. WN12 enseñó la
secuencia de nombre, verbo y final al lector de Turbo y obtuvo 129
aciertos con 55 exposiciones. Probar ahora si el orden de las emisiones
del español en cada tramo ayuda a un único modelo a distinguir una
orden completa de una mención, una negación o una retirada. Se modifican
juntas la observación y la supervisión. Una mejora no atribuiría causalidad.

Ensayo sintético local y sin acceso a dispositivos, archivos de revisión
ni conversaciones. No se abre la reserva ciega. No se selecciona motor
de producción. Los resultados previos de estos bancos ya se conocen.
Separar las exposiciones de ajuste, diagnóstico y transferencia. Persiste
dependencia entre generadores, voces y familias de frases. La clase
indica el sentido de la orden, sin identificar una entidad.

## Dos relojes, un solo recorte

Fijar las 7.344 ventanas de ajuste y 540 de diagnóstico de WN5-E,
incluida la posición de cada etiqueta WN12-L. Verificar de nuevo los
dos inventarios de entrenamiento, versiones y recibos WN6 y WN8,
exposiciones y huellas de ventanas. Por fila usar una tupla de dos
matrices f32 contiguas e inmutables. Primero la de Turbo, T por 1.280
redondeada exactamente a f16 en origen. Después la de probabilidades
sobre los 41 caracteres de WN6, con T−1 filas por el campo de 400
muestras y paso de 320. Comprobarlas contra sus sellos de origen.
Prohibir coincidencias parciales de orden, cambios en una sola matriz,
longitudes inferidas del texto y sustituciones. El diagnóstico nunca
fija la escala, los gradientes, la época ni el umbral.

Para transferir, reconstruir las ventanas de WN8 y WN9. Comprobar
inventarios, índices, recorte exacto, orden y las dos réplicas opuestas
de cada lector, incluyendo las huellas de todas las matrices. Mantener
las 2.740 ondas (BA15, WN4-V2 y FJ1), con las 173 sin cierre. Sólo las
2.567 restantes reciben una llamada por sentido. El predictor nunca recibe
el texto, voz, índice, grupo, respuestas de otros modelos, ni longitud o
tiempos de la onda original. No fusionar decisiones de recortes distintos.

## Modelo conjunto

1. Mantener la estandarización del ajuste de WN8 y su arquitectura
   temporal. Inicializar primero un WN8 nuevo completo. Semilla 2026121714
   en CPU para PyTorch y PCG64. No leer pesos entrenados. Del segundo
   lector obtener por paso las 41 raíces desplazadas y la probabilidad
   de inicio q de [WN6-M](WAKE_POSTERIOR_MODEL.md). Ubicar la fila t
   en t+1 de Turbo, sin inventar ninguna emisión al principio. Proyectar
   42 a 48 por transformación afín, LayerNorm y GELU. Sumar ambas
   proyecciones tras la activación, anulando el aporte CTC en la primera
   posición y ambos aportes en el relleno. Mantener las dos convoluciones
   residuales y las dos escalas ordenadas de [WN8-M](WAKE_ENCODER_MODEL.md).
2. A partir del mismo mapa tras los bloques, obtener en paralelo los
   eventos de [WN12-M](WAKE_EVENTS_MODEL.md) en grupos de cuatro pasos,
   con el último parcial. Dropout de 0,15 en ambas salidas durante el
   ajuste. Inicializar la nueva salida de 13 logits después de la rama
   de caracteres y el sesgo del blanco a −2. Pérdida de entropía cruzada
   de las tres clases más 0,5 veces la pérdida CTC media. Conservar
   AdamW, límites, lotes de 32 y las 18 épocas de WN12. Exigir gradientes
   y probabilidades finitos. Repetir en dos procesos con dos hilos en CPU,
   algoritmos deterministas y coincidencia de pesos, historial y diagnóstico.
3. Informar tres reglas congeladas. `direction` toma softmax de las tres
   clases. `events` toma la masa de los dos caminos completos de WN12
   y su complemento. La regla primaria `both` toma para cada sentido el
   mínimo de esas dos probabilidades y asigna el resto a rechazo. Es una
   regla de decisión, no una estimación de probabilidad calibrada. Umbral
   inclusivo de 0,99 en todos los casos. No cambiarlo al mirar resultados.

## Puntuación y descarte

Usar las observaciones de referencia con recibos comprobados de WN5,
WN8 y WN12. Por cada regla cotejar por onda las cuatro decisiones,
incluyendo ausencias, controles, otros pedidos, cobertura, dirección y
los 22 apagados literales locales. Separar los tres bancos, las ganancias
y pérdidas por sentido y la latencia del clasificador de los tiempos de
extracción. Rehacer cada pase y comprobar la igualdad de decisiones entre
órdenes. Sin independencia estadística ni autoridad para actuar.

Descartar si aparece una exposición, sentido inverso, propuesta sin
cobertura o pérdida de un apagado literal correcto y completo frente a
cualquiera de los tres lectores. Exigir mejora neta en aciertos completos
frente a cada uno. Rechazar diferencias entre sentidos y artefactos no
reproducibles. Un resultado en una regla secundaria no rescata la primaria.
