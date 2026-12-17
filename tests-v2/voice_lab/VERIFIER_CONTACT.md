# VT4 · Llegada de dos solicitudes sobre los mismos cuadros

17 de diciembre de 2026 UTC. Propuesta para el simulador de audio de VT3,
sin transcripción real, configuración del servidor ni dispositivos.

## Hipótesis y contraste

El instante de fin del verificador puede afectar la sala ganadora.
El simulador de cuatro salas reproduce a 80 ms por cuadro. Escritorio
abre una detección adicional en el cuadro 24, completa en el 37 y exige
silencio de primarias hasta 1500 ms desde la apertura. Living cruza el
detector primario en 44, unos 100 ms después del fin del silencio. Ambos
caminos entregan fragmentos de prueba. No se infiere la identidad de una
persona, el nivel acústico real ni la intención de las señales sintéticas.

* VT4-A en `085ae729`. Fijar los órdenes del verificador antes y después
  de decidir la primaria. En contacto, voz en 35–37, se espera una sola
  publicación. Caracterizar si se invierte la sala. En el control 39–41
  sin contacto, la segunda solicitud puede invalidar una entrega aún
  pendiente. Si escritorio ya publicó deben sobrevivir las dos.
* VT4-B. Mismos dos órdenes y escenas. Agregar contacto continuo 35–43 y
  una marca previa al cierre seguida por dos posteriores. Exigir que se
  publique únicamente living ante contacto. Mantener los resultados del
  control. No cambiar el PCM, el umbral ni la política de deduplicación.
  Comprobar tiempos, contadores y el registro completo de ambas salas.
  En el brazo adicional temprano con contacto se espera una barrera de
  entrada en retención para liberar living. Esperar la publicación de
  escritorio haría imposible ensayar el nuevo orden.
* Usar una ventana de quince cuadros de las demás salas. Antes de emitir
  una entrega adicional cada sala debe haber avanzado efectivamente más
  allá del cierre y haber descartado todas las marcas VAD anteriores o
  simultáneas. Incluir voz parcial, aunque aún no complete el mínimo de
  tres marcas. Perder una sala, cambiar de sesión o agotar el límite de
  1280 ms desde el cierre sin resolver esa incertidumbre debe impedir el
  envío. No alterar la prioridad ni el límite de CPU de la verificación.
  No agregar espera a la publicación primaria. Usar un estado efímero
  con tiempos de llegada y actividad, sin audio, texto ni identificadores
  de una persona. Habilitarlo exclusivamente en instancias de simulación.
* Verificar el registro con todas las máscaras de voz de quince cuadros.
  Comparar también el caso sin primarias de VT3. Descartar el candidato
  si pierde una entrega en ese caso, permite un duplicado, cambia el
  audio entregado, altera la primaria en ausencia de la adicional o
  introduce una espera sistemática cuando no hay contacto.

Los quince cuadros cubren el prefijo ordinario. Un inicio extendido,
una actividad previa sin voz detectada o dos hablantes independientes
siguen siendo límites de la inferencia. El resultado no basta para
habilitar el cambio en producción.

## VT4-C con los cuatro flujos a tiempo real

Repetir sólo el brazo de cuatro hilos en ambos sentidos. Se fija por el
ensayo de contención VT2 y las cuatro primeras series ya disponibles de
VT3. Se trata de una comprobación exploratoria. No cambiar después de
observar el resultado el número de hilos ni los umbrales de VT3. Verificar
la misma asignación de ondas, los tres fondos, los 129 intervalos y el
contenido frente al inventario original. Se conservan las seis series de
VT3 para la comparación emparejada. Un solo caso de espera por voz ajena
en los fondos sin voz impide concluir que no se agregó espera en esta
prueba. Cualquier pérdida, cambio, repetición o activación de fondo veta
el candidato. Mantener la reducción mínima del 15 % en los dos p95 y
la ausencia de retroceso del p99 de entrega frente a un hilo por orden.
Informar también las diferencias frente a cuatro hilos sin guarda. El
ensayo no mide el comportamiento en las habitaciones físicas.
