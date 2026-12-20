# FT82 · Lectura y consulta del fin de voz

## Hipótesis y límites de la comparación

Registro anterior a la simulación, 20 de diciembre de 2026 UTC. En FT78
las cuatro entregas del apagado literal fallaron. En una, adelantar la
fase dio acuerdo de texto entre lectores pero el doble no disponía de una
respuesta para el fin de voz. Aquella lectura original no lo había pedido.

Repetir los 312 casos de BA1 para desenredar las dos etapas. FT68 consultó
la cola explícitamente sobre cada onda completa. Exigir que publicación,
intervalo, audio, estado del disparo, lectura secundaria y contexto de sala
coincidan con la entrega histórica. Usar cada consulta del sentido
correspondiente. No convertir una estimación o un vencimiento en silencio.
Una réplica sin resultado explícito conserva la incertidumbre. Este cruce
de versiones de prueba sólo aporta una entrada a la simulación.

## Brazos y resultados

* Repetir la referencia de FT78 con sus consultas originales y exigir los
  mismos recibos. Después revelar el fin observado por FT68, sin tocar la
  transcripción, incluidos los controles. La diferencia mide el efecto
  del dato que faltaba en el doble. Para una lectura primaria sin cambios
  no debería afectar a los pedidos ya resueltos.
* Con esa misma respuesta contrastar Turbo al agregar 5, 160 y 165 ms
  a la izquierda, con sus tres parámetros de calidad de FT69. La otra
  serie cambia sólo las palabras por las de Turbo voraz sin adaptación,
  WLA1 y WLA2 sobre los bytes de la entrega nativa de WLA6. Una lectura
  truncada se sustituye por un vacío. En esta serie conservar las tres
  medidas de calidad del lector histórico. **No son las probabilidades de
  los lectores candidatos.** Esto mide el efecto de las palabras en la
  decisión manteniendo constantes los demás datos.
* Usar una sola lectura primaria, sin inventar una segunda, sin rescate
  de la siguiente frase, sin cambios de edad, permisos, eco o confianza y
  con modelo silencioso. Usar la misma compilación D de FT78. Las dos
  direcciones se verifican y se informan separadas. Para dar crédito,
  exigir cobertura completa y éxito en ambas. Para contar el riesgo,
  incluir cualquier exposición, cambio parcial, confirmación indebida
  o duplicado en una de ellas. Separar pedidos y controles, ausentes,
  apagados literales y variantes, partición de reserva y coberturas
  incompletas. Informar ganancias y pérdidas por posición.
* La prueba es sintética y descriptiva. Las ausencias originales no se
  rescatan. Las réplicas no son usuarios independientes ni el resultado
  de una nueva medición de latencia. No autoriza producción ni acciones.

## Reproducir

En el mismo entorno local de WLA6, con los inventarios verificados y
el doble `voice_lab` de FT78 dentro del checkout limpio, ejecutar desde
la raíz. El primer comando con el módulo crea una carpeta privada nueva
y el segundo vuelve a validar los recibos sin ejecutar el doble.

```sh
export PYTHONPATH="$PWD/tests-v2/voice_lab:$PWD/workers/nexa-ml/src:$PYTHONPATH"
pin=$(python -BsP -m delivery_tail_words "$LAB" "$BIN" "$SHA256")
python -BsP -m delivery_tail_words "$LAB" "$BIN" "$SHA256" --verify "$pin"
```
