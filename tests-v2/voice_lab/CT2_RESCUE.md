# CS166 · Dos recortes de voz ante un pedido sin entrega

Estado experimental. Se fijó antes de las lecturas WT102 de esta campaña.
Los bancos sintéticos y los resultados de otros experimentos sobre ellos
ya se conocían. No es una validación independiente. No hay señal de la
casa, autorización de producción ni observación de acciones físicas.

## Pregunta

Si no hay entrega nativa, ¿cuántos pedidos más podría conservar la
primera ventana de VAD corta, con espera o con acuerdo entre ambas?
¿Qué riesgo aparecería en una conversación, una prohibición o un retiro?
Se compara cada adaptación de Turbo con Turbo base sobre los mismos
cortes. Ni el nombre ni la intención se inyectan en el reconocimiento.

Se incluyen todos los lugares de BA1, VD54 y VD86. Se distinguen las
ondas ausentes, las publicadas y las que no tuvieron publicación nativa.
La ausencia de onda no penaliza a un detector. Una publicación no prueba
la presencia de un pedido. Se conservan las posiciones repetidas, los
casos sin lectura y el solapamiento con el desarrollo cuando se conoce.
No se selecciona el mejor corte conociendo la respuesta.

## Comparación

1. Exigir los seis comprobantes CT2 de WT102, el informe WT102-U y las
   mismas ondas, límites, adaptaciones y versión del doble FT58. Repetir
   en CPU el análisis tipado y verificarlo contra su huella original.
   El comparador no invoca ASR ni dispone de un cliente doméstico.
2. Medir en las ondas sin entrega las lecturas, cobertura, errores de
   palabras, nombre inicial y valores específicos correctos. Sólo BA1
   permite puntuar la sala. Mostrar las dos pasadas y las ganancias y
   pérdidas por posición, incluso si el total neto parece idéntico.
3. Para crédito por acuerdo exigir dos cierres, nombre inicial, aceptación
   y la misma propuesta específica. Separar la señal idéntica de los
   recortes distintos. Ni dos cortes de una misma frase ni dos pasadas
   de un lector cuentan como evidencias independientes.
4. Observar propuestas en controles incluso sin el nombre, propuestas
   aceptadas con nombre y pérdidas de negación o cancelación. Separar
   solicitudes de información de cambios. Para un beneficio exigir
   repetición en ambos órdenes. Para un riesgo basta cualquiera.
   Un riesgo adicional refuta una mejora segura, aunque suba la cobertura.
   La ausencia de riesgo observado tampoco autoriza una acción.

## Reproducción

Con los artefactos fijados por WT102-U, situarse en el checkout limpio
del comparador y usar el Python local de laboratorio con GPU oculta,
HF_HUB_OFFLINE y TRANSFORMERS_OFFLINE en 1. Anteponer a PYTHONPATH las
rutas absolutas workers/nexa-ml/src y tests-v2/voice_lab del lector WT102,
seguidas de tests-v2/voice_lab del comparador. Usar el intérprete con
-BsuP y ejecutar el módulo ct2_rescue_run con directorio privado,
binario de prueba FT58, banco y SHA-256 del informe WT102-U. Repetir
con --verify y la huella recibida. El informe queda fuera de Git y
sólo publica agregados. Los resultados no identifican por qué falló
el detector ni predicen el tiempo de respuesta en producción.
