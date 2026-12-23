# HX856 · Del aviso al cierre en el capturador nativo

Protocolo del 23 de diciembre de 2026 UTC. Sólo laboratorio sintético,
sin capturas de la casa, sin HA y sin ejecutar acciones. La procedencia del
ensayo temporal está en [KS840](SSL_TEMPORAL.md). La captura usa el mismo
[guard de sala](GUARD_PRESSURE.md) que GP789. BA14 designa la versión de
la caché de BA1 con el adaptador actualizado, no un conjunto de prueba
independiente. La unidad es una onda y cada sala comienza en frío.

## Qué se conoce antes de simular

* Se conocen los resultados de GP789 y del ajuste cruzado de KS840.
  En BA1 las 1.204 ondas tienen primer cuadro Silero f entre 25 y 34
  (base cero). La ventana de KS840 está completa cuando se han consumido
  f + 13 cuadros. Una buena puntuación no garantiza la publicación de una
  frase y puede existir sin el final de la orden.
* Se fijan los dos procesos de adquisición y el ajuste correspondientes
  a `rc840mh1`, con sello SHA-256
  `f5f58395b963c40b57b4bcf10ddfb47da82399bca3c62a1e41788573ab872dbd`
  de la lista de resultados. Usar sólo el criterio principal estricto,
  sin ajustar por banco, sala, papel o acción. Los dos procesos deben
  coincidir en los tensores, el ajuste y el margen de cada onda. Exigir
  verificación por KS849, incluso si hay vetos.
* Comparar cada vez contra las nueve capturas de GP789, con sello
  `cd0f9045fc20a2184f81bb873f258a5c058b9910040e43f04087ca92f0ca8da2`.
  Antes de leer resultados del nuevo capturador, fijar el inventario de
  avisos sobre todas las ondas. El capturador recibe un cuadro de aviso
  opcional y desconoce tanto los textos como las metas y los resultados
  de la referencia.

## Intervenciones

Congelar las entradas, el verificador de Parakeet y la configuración
ordinaria de GP789. Reproducir sólo cachés autenticadas con los selectores
`ba14/0`, `ba14/3` y `ba14/9`. Mantener los umbrales 0,40 y 0,55, el
historial, el arbitraje, el silencio de cola, las exigencias de VAD y
el cierre nativo. La sonda auxiliar de laboratorio es subordinada y usa
la interfaz de prueba de P12, sin el modelo de P12. Emitir 0,0 desde el
primer cuadro válido y 0,90 una sola vez si corresponde. Este valor es una
marca binaria para explorar la mecánica, nunca una confianza acústica.
La tabla da el número de cuadros consumidos incluyendo el del pulso.

| Brazo | Cuándo se emite el pulso |
| --- | --- |
| silent | Nunca. Verificar paridad con la captura de referencia. |
| geometry | Todas las ondas con ventana completa en f + 14. Sólo diagnóstico. |
| instant | En f + 13 si el margen supera el corte. Cota sin coste. |
| budget | En f + 14 bajo el mismo criterio. Comparación principal. |
| delayed | En f + 15 bajo el mismo criterio. Sensibilidad a 160 ms. |

Omitir un aviso fuera del PCM. No añadir silencio, etiquetas al flujo ni
segundas oportunidades. En particular, no adelantar una señal para ayudar
a un cierre. Repetir en procesos nuevos invirtiendo brazos, modos, bancos y
ondas. La inversión es sólo de recorrido. No invertir muestras. Contrastar
por identidad de onda. Cada brazo debe consumir todas las tramas.

## Lectura y motivos de descarte

Comprobar integridad del terminal, sus tiempos lógicos y las huellas de
entrada, paridad del control, captura y contadores de cada repetición.
Dar por separado cruces, selecciones, descartes, publicaciones, cobertura
del inicio y del final. Una selección sin publicación no da crédito.
Extraer los intervalos únicamente de coincidencias exactas y únicas
con el PCM. Preservar todas las publicaciones y órdenes ordinarias.
No atribuir un origen sólo por el tipo de clip, compartido con otras
vías. Clasificar ganancias entre ausentes, sustituciones, competidores
y duplicados por comparación con el control. Una repetición no aumenta
el denominador. Desglosar los controles sin nombre y, entre los que lo
contienen, las negaciones y las cancelaciones.

El éxito para considerar otra prueba exige que el brazo principal añada
capturas completas de pedidos y de apagados F02 ausentes tanto en Normal
como en Strict. Cualquier control nuevo expuesto sin nombre, cualquier
nuevo control publicado, desplazamiento, duplicado o pérdida en cualquiera
de los tres modos impide avanzar. Siguen vigentes los vetos de KS840.
Una frontera temporal favorable nunca revoca un fallo de reconocimiento.
Los relojes son acelerados y los retardos son supuestos. Ningún resultado
mide una ejecución ni habilita producción.
