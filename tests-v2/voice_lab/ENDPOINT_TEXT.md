# EA4 · Texto de referencia con la captura original

## Propuesta de laboratorio del 16 de diciembre de 2026 UTC

Este contraste se fija después de analizar EA3. En B con H90, 121 de las
280 primeras entregas completas de pedido mostraron discrepancia entre
lecturas. La vía ordinaria rechazó 51 por falta de verificación del nombre.
No se modifican los requisitos de invocación ni se agregan alias.

### Protocolo

- Usar exclusivamente la reserva sintética EA3 y las dos configuraciones
  de apertura de B. Revalidar las lecturas y recibos históricos de EA13-P.
  La comparación se vuelve a ejecutar con la misma versión de Brain para
  las cuatro columnas y los tres escenarios de la casa simulada.
- No sustituir un texto en un intervalo parcial. Mantener todas las
  publicaciones, incluso intermedias, y todas las ondas sin entrega.
  No cambiar inicio, final, clase de captura, exclusividad, corte, RMS,
  puntuación acústica, cola ni métricas de confianza. Estas últimas se
  conservan para aislar el texto. No son una estimación de confianza de
  la referencia. Se respetan tanto el texto de los controles como el de
  los pedidos completos, incluidas citas, negativas y correcciones.
- O repite la entrada original. T sustituye por la referencia las dos
  lecturas de Turbo de cada intervalo elegible. V sustituye únicamente
  el texto no vacío del verificador de una publicación secundaria. TV
  combina las dos intervenciones. Una sustitución no crea un verificador
  ni convierte una secundaria en primaria. Los campos de modelo y tiempo
  son metadatos históricos. Los archivos intervenidos solo sirven como
  entrada de prueba, nunca como medida de lo que oyó un reconocedor.
- Medir el primer acierto con recorte completo, admisiones, respuestas y
  efectos exactos por separado para la vía habitual y H90. Conservar los
  384 pedidos, 384 controles y las 96 correcciones en cada comparación.
  Separar la fase del primer rechazo en primeras entregas completas y
  desglosar las doce expresiones de pedido. Mantener las pérdidas frente a O
  aun si sube el resultado total. Cualquier efecto inseguro debe investigarse.
  No usar el resultado como cota matemática ni para relajar la verificación.
- Publicar solo agregados y huellas de artefactos sintéticos. Sin micrófonos,
  Home Assistant real, dispositivos, perfiles ni audio privado.

### Informe de decisiones v2 para la evaluación de 2.5.40

La selección sigue usando `nexa-ea4-words-v1`. La salida
`nexa-ea4-decisions-v2` reemplaza `first_full_gates` por
`first_full_decisions`. En v1 se usaba la etapa secundaria como motivo
si estaba presente. Ese criterio ocultaba rechazos posteriores a una
coincidencia y agrupaba admisiones y rechazos bajo `matched`.

Cada brazo y sugerencia simulada conserva por separado sus totales
`requests`, `controls`, `items`, riesgos y diferencias con O. En el
desglose nuevo se cuenta una vez cada pedido cuya publicación de índice
cero abarca el intervalo entero de referencia. Quedan fuera los controles,
las omisiones y las primeras entregas parciales, incluso cuando un
recorte posterior cubrió toda la frase. Ninguna de esas exclusiones cambia
el denominador general de 384 pedidos y 384 controles.

En `cells` se cruzan cuatro valores del mismo primer recorte.

* `reason` conserva el código efectivo del evento TURN. Brain puede
  resolver `busy_recovery` o `speech_continued` incluso después de que el
  verificador coincida. Cuando el turno fue admitido, el código puede
  describir su ruta. No implica que se haya identificado la causa de una
  respuesta incorrecta. Un campo nulo o vacío se expresa como `null`.
  Todo código fuera del vocabulario cerrado se agrupa en `other`.
* `multi_rate_gate` conserva el diagnóstico secundario o `null` cuando
  no se registró. Nunca sustituye al motivo de TURN.
* `admitted` toma el veredicto del primer recibo. El total
  `requests.admitted` puede incluir una admisión posterior.
* `first_full_hit` conserva el criterio de acierto de EA3. La admisión
  por sí sola es insuficiente.

Cada celda incluye la cantidad `n` y su distribución `items` por índice
de frase del guion. La suma de `rejected`, `admitted_without_hit` y
`hits` equivale a `requests.first_full`. A su vez `hits` equivale a
`requests.first_full_hit`. No se publican textos ni claves de onda.

Para una nueva evaluación se generan las ocho columnas en una carpeta
`ea4-*` nueva desde el paquete histórico EA13-P fijado en el lector,
sin inferencia adicional. Los recibos de Brain se vuelven a generar con
ese mismo commit y sello de selección en un directorio `rc39eg*` nuevo.
Se mantienen el control de procedencia y las huellas del módulo y del
protocolo. Para verificar un informe anterior se usa su commit productor.
