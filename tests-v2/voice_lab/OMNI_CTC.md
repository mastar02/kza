# OM54 · Lector independiente para comprobar la palabra de invocación

## Protocolo del 19 de diciembre de 2026 UTC

¿La transcripción CTC de otro codificador recupera el nombre inicial y el
verbo sin crear una orden frente a un pago, un verbo opuesto, una cita o
una negación? El primer uso de esta respuesta es medir errores. Un texto
acertado por sí solo no establece intención de la persona.

* Conservar el inventario de [GR5](GRANITE_CTC.md). Son 521 intervalos
  sintéticos, tal como se recibieron en tres recorridos sobre BA15.
  Verificar otra vez las dos adquisiciones, el identificador de la señal,
  los límites y todos los bytes. Este material ya se conoce. Una ausencia
  de entrega se cuenta en su denominador y nunca se completa por guion.
* Usar [omniASR CTC de 300 millones](https://huggingface.co/facebook/omniASR-CTC-300M/tree/8e35f0cc28fa6099e0c14d56db85ce0423baa691)
  de Meta, con su tokenizador, en la versión 0.2.0 de
  [omnilingual-asr](https://pypi.org/project/omnilingual-asr/0.2.0/).
  Los dos archivos se validan antes de cargarlos. La lectura sólo admite
  tensores de PyTorch con pesos verificados. Sin GPU, descargas durante
  la inferencia, entrenamiento ni indicaciones de vocabulario.
* CPU en precisión simple, cuatro hilos y uno de interoperabilidad, una
  señal mono a 16 kHz por vez. Decodificación CTC de máxima probabilidad
  por cuadro y colapso del paquete original. Verificar la paridad del
  texto y el número de llamadas al lector. Leer todo el banco en orden
  directo e inverso, con la ida como referencia. Ninguna excepción,
  anomalía numérica, corte o divergencia autoriza escoger la otra pasada.
* Conservar por separado los resultados en pedidos, controles y apagados
  de luz. Medir el texto exacto, WER, presencia de nombre inicial,
  polaridad, cambios respecto a Turbo, pérdida de «no» o «cancelá»,
  exposición de órdenes, duración y consumo de CPU y memoria. Son
  transcripciones y señales de riesgo, sin simulación de ejecución.
  Descartar la sustitución directa por regresiones o ausencia de ganancia
  neta en pedidos y apagados. Tampoco promover si se recupera un pedido
  a costa de añadir un control en riesgo.
* Sólo se realizará una prueba adicional con otros pesos si se documenta
  por separado la procedencia y la réplica. Ninguna decisión puede usar
  el índice de onda ni las respuestas del guion. Sólo se escribirán
  mediciones y artefactos sintéticos en el laboratorio privado de Linux.
  No se leen ni exportan audios de las salas.
