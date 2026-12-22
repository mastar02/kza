# WK475 · ¿Qué recupera P12 antes del cierre de la misma orden?

Contraste de regresión sintética registrado el 22 de diciembre de 2026 UTC,
antes de adquirir las ondas. No incluye audio real, permisos adicionales,
automatizaciones ni contactos con la instalación. Las posiciones de BA1 se
han utilizado en experimentos previos y no constituyen validación independiente.

## Intervención

En [WK366](SECONDARY_CONFIRM.md) se reprodujeron 117 publicaciones adicionales
cambiando lecturas y suponiendo un instante de entrega. Aquí se pregunta si
el mismo procesador de voz puede publicar a tiempo, con un reloj observado,
y si esa ganancia llega al destino. Una posición que nunca se publicó cuenta
desde el comienzo. Se conserva también cualquier orden perdida por competencia.

Usar como base el simulador nativo de [WT307](ADAPTED_CLOCK.md) en
`333d5f0a5717e9d6aa9ab5ec0d34d7139f698f3c`. Añadir la característica de
laboratorio `journey-p12` sin habilitar `journey-late-prefix`. Ambas ramas
usan el mismo ejecutable de prueba, con la misma elección de contexto
silencioso, verificación Parakeet, puntuación de banco y reserva secundaria.
Una discrepancia con WT307 puede deberse a activar `voice-lab`, al reloj
o a la carga. Por eso el control se vuelve a ejecutar.

* Control `ordinary` con `journey::live_synthetic_house`.
* Candidata `probe` con `journey::live_synthetic_p12` y la cabeza P12
  (`9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184`).
  Leerla una vez por cuadro sobre la misma historia del primario de
  escritorio, nunca sobre una entrada transformada. Pasar la puntuación
  por el canal subordinado de laboratorio, separado del cruce primario
  a 0,40 y de las dos velocidades a 0,55. Mantener el umbral de 0,90,
  los vetos y la verificación originales, sin rearme, filtro de texto,
  recorte dirigido, cambio de testigo ni permisos nuevos. No se atribuirá
  a P12 una publicación individual por el mero hecho de ser secundaria.

En ambas ramas fijar el lector de pedidos WLA1 de WT102, español, CT2
float16 en GPU 0, un proceso y dos hilos como en WT307. Se eligió por su
mayor número de aciertos sobre los 222 pedidos de WT307, no por el
resultado de sus controles. Un veto de WLA1 en cualquier prueba se conserva.
Sólo experimentación. El simulador FJ2 usa una sala, estado inicial primario,
modelo conversacional silencioso y ningún fallo inyectado. Comprobar la
identidad del árbol, ejecutable, plan, matriz, ondas, lector, sonda y servicio
antes y después. Conservar cualquier intento de infraestructura fallido
con nombre distinto. La verificación sólo vuelve a leer las evidencias.

## Comparación cerrada

1. Probar cableado con las cuatro posiciones de FJ1 en cada brazo. No usar
   esas cuatro como muestras adicionales. Comprobar que se observa la sonda
   durante el recorrido nativo y que la lectura no reemplaza al detector.
2. Para las 80 referencias y después las 142 variantes, medir en orden
   `ordinary`, `probe`, repetir con las ondas y los dos brazos en orden
   contrario. Cada otra condición debe ser idéntica. Informar las posiciones
   con publicación extra, pérdida o sustitución, el inicio del nombre y
   cobertura, WER condicional, activación, admisión, efecto en el destino,
   respuesta, acierto integral, incidentes y demora. Las discrepancias de
   reloj conservan el veto WT307. No se promedia una regresión entre pasadas.
3. Para cada cohorte comparar por posición canónica la transición de los
   17 indicadores y las rutas entre brazos y entre repeticiones. Un acierto
   recuperado exige fracaso de ambos controles y acierto de ambas candidatas.
   Separar mejoras tras una ausencia de las que cambian una publicación
   anterior. Desglosar F02 y F04. Para continuar se requieren cinco aciertos
   recuperados entre las dos cohortes y al menos uno en F02 de referencia.
   Vetan una pérdida de éxito, efecto, respuesta, publicación de comando
   o detección, una nueva admisión o efecto en un pedido no cubierto, un
   incidente, una inconsistencia de reloj o de repetición y todo bloqueo FJ2.
   Este umbral sólo decide si vale la pena adquirir más controles.
4. Si se supera ese filtro, medir 982 controles en los dos brazos hacia
   delante. Conservar vetos FJ2 y WT376, incluso cuando la exposición
   previa o la categoría de respuesta se mantenga. Si hay cualquier nueva
   exposición, activación admitida, cambio físico simulado o contacto en
   controles, descartar. Un resultado favorable tampoco autoriza producción.
   Antes de considerar una migración harían falta otros hablantes, controles
   nuevos, competencia real entre salas y mediciones locales autorizadas.

La comparación es del recorrido completo con el verificador nativo y no
equivale a combinar aciertos de WK366 y WT307. Los indicadores de exposición
en controles no son falsos positivos por hora de audio doméstico.
