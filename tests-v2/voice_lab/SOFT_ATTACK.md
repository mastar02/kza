# LP284 · Inicio suave y palabras conservadas

## Pregunta y límites del 22 de diciembre de 2026 UTC

Después de observar en un pedido sintético dos lecturas con 140 ms
nominales ausentes al inicio de la entrega, LP278 ensaya conservar
240 ms antes de un voto suave seguido de tres votos fuertes. Se exige
una subida en ventanas de 20 ms y continuidad. Se descartan picos
separados aunque el fondo sea muy bajo. La hipótesis nace de BA1.
Se conocen los resultados de cobertura de un piloto. Los tres bancos
fueron examinados antes y no proporcionan validación independiente.

Comparar el recorte anterior y el nuevo sobre cada posición modificada
sin omitir controles. ¿Se gana cobertura de la referencia sin empeorar
el texto, perder propuestas correctas ni convertir una negativa en una
propuesta? La etiqueta temporal procede del sintetizador. No indica
qué proporción de una sílaba, si alguna, quedó afuera.

## Procedimiento congelado

1. Usar las ondas e inventarios de [LP200](EDGE_READS.md) en VD54, BA1 y
   VD86. Mantener también las posiciones que faltan. Usar su **segunda**
   captura como S0. Rehacer el contraste del ejecutor
   `4854d5d7b363c6d0794495923c3cef4bd696a9a0` contra la captura S3 de
   `68389b26ebdb9a8db9a506dc9ffabfdd7157ed43`. Fijar ejecutables y los
   nueve sellos en el lector. Se excluye el prototipo sin veto de picos.
   Comprobar identidad del flujo de entrada, del brazo desactivado y de
   cada informe. Registrar la deriva histórica y rechazar su intersección
   con el conjunto modificado. Incluir el banco aunque no cambie nada.
2. Seleccionar **todas** las posiciones que cambiaron con la función
   activada, antes de mirar la lectura. Aceptar sólo una ampliación por
   delante de tres cuadros del primer recorte primario íntegro según sus
   vetos, no ambiguo, sin cambiar el final ni otros campos. Mantener el
   tope de 64.000 muestras y las marcas de FT97. Fijar dos inventarios
   antes del reconocimiento. S1 y S2 son simulaciones intermedias de
   [LP206](EDGE_MARGIN.md). No son capturas del ejecutable.
3. Usar los mismos tres lectores locales de LP200 en CPU con un hilo,
   int8_float32 y float32 por separado. En cada precisión, ejecutar
   S0/S3 y S1/S2, orden directo y reverso de muestras y lectores. Unir
   únicamente lecturas de bytes idénticos dentro de la misma columna.
   Revisar tanto la palabra como el nombre, la intención, la propuesta
   inerte, exposición, recursos y deriva. Los tiempos observados se
   preservan, no se sustituyen por los de verificación.
4. Aplicar los descartes de LP200 y LP206 por precisión y lector.
   Una pérdida de cobertura frente a S3, una lectura inestable, una
   regresión o una exposición nueva impiden preferir ese margen.
   Conservar los riesgos absolutos incluso si ya existían. Si cambia
   sólo la cobertura, informarlo sin atribuir ganancia de palabras.
   El recorte contrafáctico se evalúa fuera del servicio y el intérprete
   carece de dispositivos. Ningún resultado autoriza cambios de permisos,
   un despliegue o una acción. No inferir éxito funcional del simulador
   ni comportamiento de la casa real a partir de estas lecturas.
