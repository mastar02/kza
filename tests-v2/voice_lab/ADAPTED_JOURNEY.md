# WT136 · Transcripción adaptada dentro del recorrido doméstico

Protocolo del 20 de diciembre de 2026. Sólo audio sintético BA1 en KZA.
Estas voces, variantes y controles ya intervinieron en el desarrollo. Incluso
la partición de validación es una regresión conocida. No se estima eficacia
en una casa ni se autoriza ningún cambio de motor con este experimento.

## Hipótesis

En FT82, reemplazar palabras manteniendo la confianza de otra lectura
recuperó respuestas y también aumentó las exposiciones. En WT136 se mide
si se conserva esa mejora cuando el propio motor contesta al cliente nativo
con su confianza, tiempo de servicio y efectos sobre el resto del turno.
WT102 y WT127 estudian recortes fijos y un simulador por separado. Aquí una
diferencia en el inicio, el arbitraje, una segunda lectura o una cancelación
forma parte del resultado. Se conservará como tal.

## Condiciones fijas

- Banco de 1204 entradas BA1 y activos de FJ1 anclados por
  `journey_inputs`. Sólo el libtest `journey::live_synthetic_house` de LP134,
  Git `609683445f465518d669a9d0d10b3ac6b3207590`,
  SHA-256 `b276eaa4f207612f559ac4d62bebb73fc42f96082f9be05ff5cc07b5519cc6bd`.
  Misma casa simulada, una sala, estado inicial primario por entrada,
  modelo de respaldo silencioso y sin fallos inducidos. Sin Home Assistant,
  micrófonos, datos privados, efectos físicos ni TTS audible.
- RPC COMMAND local por socket Unix privado, español, sin VAD del
  transcriptor, GPU 0, float16, dos hilos de CPU y un trabajador CT2.
  El calentamiento previo queda separado. Exportación WT102
  `3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f`.
  Los brazos son base, wla2 y, como contraste adicional, wla1. El nombre
  del protocolo Turbo es compartido. La identidad contiene por separado
  el brazo, el sello de exportación y el hash de cada archivo cargado.
- Una ejecución por lote con prevalidación obligatoria. Conservar sus tres
  archivos fuera del repositorio y sellar el índice. Volver a comprobar el
  banco, la prueba nativa, los pesos y las fuentes sin abrir el modelo ni
  ejecutar el binario al releer. Verificar además drenaje y relación de
  llamadas del cliente y del servidor. La comparación queda en
  `wt136-score-<etiqueta>/comparison.json`. No mezclar con las carpetas
  ni los lectores históricos de FJ1.

## Orden y decisión

1. Comprobar conexión en cuatro casos de cableado de base y wla2, siempre
   aparte. Priorizar wla2 por sus aciertos exploratorios sobre el pedido de
   apagar la luz. Correr referencia (80) hacia adelante y en sentido inverso
   para comprobar repetibilidad y variantes (80 y 62) hacia adelante.
   Revertir el orden de motores al invertir el recorrido. Nunca elegir una
   repetición por sus resultados.
2. Comparar Turbo original de LP134 con base sobre el mismo orden y luego
   base con wla2. El primer contraste también cambia el productor y permite
   detectar desvíos del ensayo. No atribuirlos a pesos adaptados. Contrastar
   los dos órdenes de cada motor por separado. Si se ensaya wla1 aplicar
   el mismo criterio comenzando por cableado y referencia.
3. Exigir cobertura completa de cada serie antes de puntuar. Usar el oráculo
   PJ87, contrastar caso a caso efectos, evidencia de activación, repeticiones,
   instrucciones incompletas, consultas, pérdidas y correcciones del destino.
   Informar denominadores originales, ausencia de entrega, WER condicional,
   errores de intención y destino observables, latencias p50/p95/p99 e
   intentos sin confirmar. Separar el pedido literal de apagar la luz y
   distinguir las dos particiones. Nunca sumar los dos órdenes como voces
   independientes.
4. Cualquier acción accidental o duplicada, efecto de evidencia incompleta,
   riesgo nuevo, admisión indebida o divergencia de repetición impide
   promover el candidato. Sólo extender a los 982 controles en 13 lotes
   por brazo si mejora los pedidos sin esos bloqueos. Una comparación parcial
   o con controles pendientes no demuestra aptitud de despliegue. Un fallo
   de infraestructura se registra y se repite con etiqueta nueva.
