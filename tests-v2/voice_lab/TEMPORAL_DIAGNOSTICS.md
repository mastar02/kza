# HX894 · Por qué una oportunidad no termina en una captura

Plan de laboratorio del 23 de diciembre de 2026 UTC. Únicamente material
sintético de BA1 y las huellas de [HX856](TEMPORAL_ENDPOINT.md). Ningún
acceso a micrófonos, conversaciones ni dispositivos. Todas las acciones
domésticas quedan fuera del ensayo.

## Pregunta e información previa

Sabemos que el aviso incondicional `geometry` en modo normal añadió
37 capturas completas en 40 pedidos ausentes de ajuste y 44 en 50
ausentes del conjunto reservado. Una sonda que avisara siempre también
expondría muchos controles. Además los contadores compartidos por el
detector ordinario y el de laboratorio no identifican la etapa del
rechazo de una propuesta. El ejemplo HX883 con PCM y votos inventados
abre siempre en el mismo cuadro con tres demoras distintas. Al quitar
un voto del prefijo no hay envío. No sabemos cuántas oportunidades se
pierden por ese motivo en las ondas completas.

## Reproducción fijada

* Volver a emitir el pulso incondicional en f + 14 cuadros consumidos,
  sin retocar el corte, los tiempos, la condición de voz ni las colas.
  Usar el mismo banco de tres partes, la lista de máscaras comprobada,
  los audios completos y las tres presiones iniciales de HX856. Dos
  procesos por combinación en orden opuesto. No ajustar parámetros en
  función de este informe.
* Mantener el verificador Parakeet y el suscriptor simulados de HX856.
  Observar la regla literal de BA14 sobre la lectura disponible, sin
  vetar ni modificar su contenido. Distinguir el reloj de captura de las
  duraciones reales de cada proceso. No esperar a que termine un trabajo
  pendiente si el ensayo original no lo esperaba.
* Instrumentar solamente el código de laboratorio. La sonda no recibe
  etiquetas, no retiene permisos ni audio y no interviene en la decisión.
  Usar cifras, indicadores y causas de un vocabulario cerrado. No registrar
  el texto del verificador en el diagnóstico de etapas.
* Separar cruce programado, oportunidad gastada antes de la señal,
  vencimiento de la espera, validez del comienzo, votos del prefijo,
  resultado del endpoint, cola, encolado, verificación y publicación.
  Una sola causa terminal por onda. Conservar por separado hechos
  posteriores como la revocación de un permiso. Si el estado final es
  incierto, informarlo así. Una entrega ordinaria no acredita la vía
  adicional. Un prefijo con menos de tres votos no implica por sí mismo
  que se haya perdido el pedido.
* Contrastar contra los mismos brazos no instrumentados. Exigir recibos
  de consumo íntegro, los intervalos únicos del PCM, las trazas, los
  contadores y las publicaciones en orden, salvo el tiempo de verificación.
  Mantener visible cada discrepancia, incluida la de motivo entre
  repeticiones. No atribuir una causa única a una posición discordante.

## Lectura

Contar primero las 1.204 ondas por presión y luego los pedidos ausentes
en la captura base, los apagados F02, las prohibiciones, las cancelaciones
y los controles sin nombre. La segunda pasada no aumenta el denominador.
Distinguir detección del nombre, aviso artificial, entrega e interpretación.
El filtro literal sólo aporta una cota retrospectiva. Una publicación no
es una orden. El resultado no elimina ningún veto de HX856, no mide la
precisión con la población de KZA y nunca habilita un cambio de producción.
