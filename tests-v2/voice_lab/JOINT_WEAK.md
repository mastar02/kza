# NV712 · Coincidencia de tres lectores en ventanas cortas

Estudio exploratorio del 22 de diciembre de 2026. Sólo se usan bancos
sintéticos ya estudiados. Sin conexión a la casa ni permiso de promoción.

## Por qué otro estudio

El análisis [NV684](WEAK_PHONETIC.md) terminó en su cota teórica, sin
invocar su verificador. El informe sellado
`0e70cd8010a41467aef7ad444859fac55eb0145bc14e1d4c73eb418581ce5025`
encontró 82 oportunidades en BA1. Incluyen 16 pedidos recuperables y
66 controles. P12 ya llegaba a tiempo en los 24 apagados de ajuste.
Era imposible mejorar ese grupo. Sigue vigente el descarte de NV684.

La pregunta nueva es si dos clasificadores de invocaciones y un lector de
fonemas que sólo reciben el fragmento ya disponible coinciden al recuperar
algún apagado de reserva sin incorporar controles. Conocer esta distribución
impide presentar el resultado como validación independiente.

## Política congelada antes de evaluar

* Primera ventana WN4 sobre la onda completa con la misma historia de P12
  y los límites binarios f32 de NV684. Preservar el cruce ordinario aunque
  llegue mientras se evalúa la ventana. Sólo una propuesta por señal.
* Las entradas de los tres lectores son exactamente los 19 cuadros S16LE
  originales con el relleno izquierdo prescrito. Reiniciar la extracción
  de características por ventana. No añadir contexto de la cola.
* Cargar las dos réplicas selladas de [WN4](WAKE_ADDRESS.md), comprobar
  su identidad y usar los pesos de la primera en el recorrido directo y
  de la segunda en el inverso. Usar ambos brazos, original y aumentado.
  El puntaje de invocación de cada brazo debe ser al menos 0,99. Rechazar
  solapamiento de la onda original con sus exposiciones de entrenamiento.
* En la misma ventana obtener con dos hilos la evidencia del motor IPA de
  [BA3-C](P12_PHONETIC.md). Exigir su regla fija `Rule(0.025, 8, 0.25)`.
  Evaluar todos los lectores aunque otro rechace. Medir las coincidencias
  parciales como diagnóstico. Sólo la coincidencia de los tres puede
  proponer un cruce adicional. Sin seleccionar umbrales por resultado.
* Medir en CPU el tiempo desde la disponibilidad de la ventana hasta la
  decisión, incluyendo la extracción y las tres lecturas consecutivas.
  Sumar al cierre de la ventana los cuadros consumidos, redondeando hacia
  arriba. Si no cabe en la señal, la propuesta no existe. Informar por
  separado los percentiles y el coste del recorrido de referencia. No
  deducir latencia de producción de una evaluación offline.

## Controles de integridad y criterios de descarte

Recorrer BA1, HF2 y WN4 en orden directo e inverso. Usar las definiciones
de los bancos, cruces y paneles de [WK266-A](SEGMENTAL_BA1.md) y
[WK264-E](SEGMENTAL_GRID.md). Contrastar con los puntajes de referencia
y, en BA1, con el informe NV684. No usar etiquetas para inferencia.
Conservar ambos sentidos aunque la decisión se descarte. Verificar en
cada posición la misma señal, ventana, cierre, decisión y cruce. Una
variación por demora es una regresión. No promediar cambios de decisión.

Publicar intactos los vetos originales. Para interpretar el diagnóstico
de NV712, en cada partición con apagados ya saturados exigir que sigan
todos oportunos. En las demás exigir ganancia estricta. Además exigir
ganancia oportuna en F02 de reserva. Mantener todas las demás condiciones
de descarte de ambos bancos. Vetar cualquier control con un cruce nuevo
o anterior, incluso en órdenes negadas o retiradas. No admitir pérdidas
o nuevos cruces prematuros o tardíos. No hay segunda búsqueda tras un fallo.
