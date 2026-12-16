# SC1 · Evidencia del nombre y la dirección en una red CTC en español

## Prerregistro del 16 de diciembre de 2026 UTC

En [SI1](SOLO_ISLAND.md), segmentar por voz antes de buscar el nombre
conservó casi todos los pedidos sintéticos. Turbo perdió parte de los
nombres y verbos en las primeras lecturas. Cambiar el segundo verificador
tampoco mejoró los apagados locales del banco. La pregunta es si quedaron
indicios del inicio en caminos menos probables del reconocedor español.

### Comparación pareada

* Usar exclusivamente los intervalos por voz de SI1, reconstruidos desde
  los tres bancos sellados. Incluir señales sin intervalo en los denominadores.
  Orden fijo de ajuste, guardia y contraste. Estos bancos se vieron en otros
  ensayos y no constituyen una validación ciega nueva.
* Contrastar Turbo de SI1, la ruta voraz de Sherpa y la suma CTC del mismo
  FastConformer español INT8 de SM1. La decodificación propia usa ONNX
  Runtime en CPU y banco de filtros de kaldi-native-fbank 1.23.3, a 16 kHz,
  80 bandas, pasos de 10 ms, normalización por característica y pasos de
  salida completos de 80 ms. Comparar su lectura voraz con Sherpa sobre cada
  entrada antes de interpretar las diferencias. Registrar por separado las
  discrepancias de ambas implementaciones, la coincidencia de texto completo,
  WER y nombre inicial sobre la primera lectura. El cálculo posterior
  no produce una transcripción completa.
* Predecir sin vocabulario contextual por señal, sin reordenar lecturas,
  fusionar recortes o completar destinos. Nombre si su masa es al menos
  0,01 y supera tres veces la de los rivales. Para una dirección exigir
  además el mismo piso para la masa conjunta del nombre con el verbo y
  superar tres veces la suma de la dirección contraria y la negación.
  Informar sensibilidad con 0,001, 0,1 y 0,5. No elegir el piso por resultado.
* Como contraste adicional, retener solo los casos donde también Turbo
  considera inequívoca esa dirección tras el nombre y sin marcadores de
  negación. Este filtro tampoco confiere autoridad. Aplicar el mismo
  criterio léxico de SM1 a todas las lecturas de texto.
* Medir el acierto sobre el primer intervalo. Para cada señal contabilizar
  cualquier dirección contraria, señal de acción en un control o en una
  petición distinta, así como varias propuestas. Separar controles que
  incluyen citas, negación y ausencia de vocativo. Medir por separado los
  apagados de luz local, con sala explícita y del grupo del escritorio.
* Comparar ganancias y pérdidas frente a Turbo. Descartar como sustituto
  cualquier variante que pierda aciertos de dirección en un pedido, no gane
  apagados locales tanto en ajuste como en contraste, exponga controles,
  proponga acciones extra o invierta el sentido de un pedido. Una lectura
  voraz distinta entre ONNX directo y Sherpa impide atribuir todo el cambio
  a la suma de caminos. Ningún resultado autoriza publicar una orden.
* Repetir con los intervalos en orden inverso. Verificar huellas, evidencia
  por señal y resúmenes sin incluir los tiempos en la igualdad. Medir p50,
  p95, p99 y CPU. No guardar representaciones de voz ni transcripciones nuevas.
  No intervienen micrófonos, datos reales, servicios ni dispositivos.
