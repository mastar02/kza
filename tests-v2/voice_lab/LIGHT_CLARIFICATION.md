# CV1 · Aclaración de un verbo incierto en una frase de luz

## Protocolo previo

Evaluación sintética sobre `43f2f8a16e2b930b86d2f785bb323c8d2417a376`.
En dos de 16 pedidos de apagado de una reserva ya evaluada, el ASR produjo
una forma no reconocida y la ruta de voz recurrió al modelo. La hipótesis
es que se puede pedir localmente una frase nueva sin elegir verbo, entidad
ni operación. Este contraste no recupera la orden al primer intento. No
usar los dos casos de descubrimiento como validación independiente.

| Forma delante de «la luz por favor.» | Wake | RMS | Logprob media | Compresión |
| --- | ---: | ---: | ---: | ---: |
| apalame | 0.436217 | 0.049454 | −0.14209 | 0.79487 |
| apaladme | 0.4972958 | 0.015856 | −0.20495 | 0.8 |

En ambos casos la frase empieza por «Nexa, », el tipo es comando directo,
hay un solo ganador, la cola es silenciosa, la probabilidad de silencio
es cero y faltan tanto un segundo texto como marcas de corte. La prueba
de integración inyecta la transcripción y los indicadores con PCM de ceros,
en una casa y con un modelo simulados. El umbral de voz de la configuración
de pruebas es 0,40. Mantenerlo intacto, junto con todos los filtros de
calidad, confianza, antigüedad y admisión.

## Regla candidata y objeciones

- Limitar el examen a una interacción aceptada, ya clasificada como
  `SlowLlm` y ajena a los fragmentos débiles ya resueltos. Excluir
  cualquier efecto que el enrutador permita proponer al modelo, así como
  consultas de estado y demás lecturas locales posibles.
- Exigir la forma completa y literal `nexa, ` o `nexa `, una palabra,
  `la luz` o `las luces`, un eventual `por favor` precedido de espacio
  o coma y espacio, y como máximo un punto final. Rechazar para esta
  regla preguntas, citas, destinatarios, destinos, negaciones, otros
  signos, horarios, atributos y frases compuestas. Conservar mayúsculas
  normalizadas y permitir acentos agudos de a y e en el verbo.
- Distancia de Hamming exactamente uno entre consonantes interiores de la
  raíz. Preservar la inicial, las vocales, la longitud y la terminación
  con pronombre. Considerar `apag` con `ame` o `adme`, `prend` y `encend`
  con `eme` o `edme` y `enciend` con `eme`. La comparación devuelve sólo
  un booleano. No añadir formas al léxico de acciones. La extensión de
  la regla a ambas direcciones permite contrastarla sin depender de una
  lista de errores vistos.
- Exigir para hablar el nombre inicial verificado, el comando directo
  de confianza, ganador único y cola comprobada. Abstenerse ante duda
  de sala, cualquier texto secundario incluso puntuación, vínculo a
  otro turno, continuación, corte, timbre, voz ocupada o vencimiento.
  Usar la respuesta privada de repetición existente y cerrar el permiso
  de seguimiento. No enviar texto al modelo, no recurrir a otra lectura
  ni admitir una inferencia de acción a partir de esta coincidencia.

Una palabra válida puede diferir en una consonante. Un umbral de edición
general admitiría más verbos de conversación, inserciones y pérdidas
de contexto. Una regla específica de «apa…» ajustaría la prueba a dos
fallos observados. El costo de CV1 es su cobertura limitada y el riesgo
de interrumpir una conversación válida. El tiempo para solicitar una
repetición sigue incluyendo la comprobación del final de frase.

## Criterios para conservar o descartar

1. Medir antes y después el número de solicitudes al doble del modelo
   en los dos descubrimientos y en ejemplos de ambas direcciones.
   Exigir cero solicitudes posteriores, cero POST a la casa, una sola
   lectura, una sola consulta de cola, una repetición local y ningún
   permiso para continuar sin nombre. El doble propone una acción con
   alta confianza para detectar cualquier desvío.
2. Verificar abstenciones ante falta de evidencia, sombras en conflicto,
   timbre, colas pendientes o fallidas y nuevas frases fuera de contexto.
   Comprobar controles de consultas, charla, falsos amigos, citas y
   negaciones, colores y verbos válidos. La prueba cuenta decisiones
   y peticiones observables, además de la clasificación del candidato.
3. Repetir los 2.283 recibos sintéticos bajo el mismo protocolo del
   integrador. Comparar por entrada el camino, la admisión, el modelo,
   las aclaraciones, los destinatarios y todos los efectos simulados.
   Descartar ante cualquier cambio de acción, permiso nuevo, regresión
   en consulta o control, fuga de texto, o falta de beneficio comprobado.
   Separar esta medición de cualquier resultado en producción.

## CV1b · Contraste previo de alcance reducido

CV1, fijada en `0cba4cd4`, sirvió de control para una nueva objeción.
En Linux el ensayo sintético de `d57ac79e` produjo ocho llamadas al
modelo en ocho casos. La candidata `6a26e8a3` produjo cero y pasaron
los 13 casos de integración de aclaración de luz. La enumeración de
sustituciones en las siete formas sin acentos dio 440 palabras distintas.
La prueba `e8651928` conserva ese conjunto como comparación. Incluye
«entendeme», «entendedme», «entiéndeme» y «amagame». Una coma omitida
por ASR podría convertir una frase como «Nexa, entendeme, la luz…»
en una solicitud indebida de repetición.

La nueva hipótesis conserva sólo una sustitución de la consonante
final de la raíz. Exigir el resto de la palabra intacto, incluidas la
inflexión y la terminación con pronombre. Examinar entre siete y diez
letras latinas básicas en minúsculas tras la normalización NFC, más la
posibilidad de una sola tilde aguda sobre a o e. Contar letras. Por
ejemplo, «enciénteme» ocupa diez letras y once bytes en UTF-8.
Excluir otras marcas y letras como ñ antes del plegado para evitar
incorporar verbos como «apañame».

1. Mantener las 440 variantes de CV1 y cruzarlas con el enrutador y las
   posibles propuestas de acción en dos superficies por variante.
   Deberían quedar 140 candidatas léxicas y 300 descartadas.
2. Conservar los ocho casos de descubrimiento y contraste sin cambiar
   sus entradas. Exigir la misma cobertura de aclaración, cero efectos y
   cero llamadas al modelo en esos ocho. Medir por separado conversación
   en los falsos amigos identificados. Exigir que cada uno mantenga la
   ruta de conversación sin acciones. Probar las formas acentuadas más
   largas, las tildes múltiples y las palabras exactas.
3. Repetir los controles y los 2.283 recibos bajo los criterios anteriores.
   El conjunto residual aún puede contener palabras reales como «apáname»
   o «prénseme». El objeto «la luz» limita su plausibilidad sin descartar
   usos figurados. No usar listas de excepciones para ocultar ese riesgo.
   Ninguna coincidencia autoriza una operación.

Los falsos amigos surgieron de inspeccionar el primer ensayo. Constituyen
controles de regresión y carecen de valor como estimación de frecuencia
en conversaciones naturales.
