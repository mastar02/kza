# CV162 · Inicio y cierre junto a una detección nativa

Protocolo exploratorio del 20 de diciembre de 2026 UTC. Se usan sólo
las voces sintéticas de FT97. BA1, VD54 y VD86 ya se observaron.
Las particiones sirven para medir regresiones. No hay una validación
independiente, micrófonos en vivo, texto, ASR ni casa conectada.

## Hipótesis

Parte de las pérdidas de comienzo y de final podría evitarse conservando
el primer tramo de voz con pausa larga junto a la primera entrega.
Se quiere medir también cuánta voz adicional y espera introduciría.
Las envolventes del sintetizador incluyen sus pausas. Cubrirlas es una
prueba de geometría y no demuestra que los fonemas sean inteligibles.

1. Reconstruir las tres cintas verificadas FT97, con las 1.204, 240 y
   1.536 posiciones originales, incluidos los huecos. En cada posición
   legible usar exclusivamente la primera publicación del brazo habilitado
   de LP159-Q, capturado por LP160-Q. Preservar todos los vetos.
2. Aplicar a los mismos cuadros el primer intervalo de actividad Silero
   de FT56-V con la receta fija 6 / 14 / 4. Se abre con dos positivos de
   tres de al menos 0,5. Se retienen hasta seis cuadros previos y cuatro
   de los catorce negativos necesarios para cerrar. El tope de 80 cuadros
   y el final de pista sin cierre no sirven como prueba de silencio.
   El cierre se conoce diez cuadros después del extremo retenido.
3. Combinar sólo con solapamiento positivo y cierre observado a más tardar
   catorce cuadros después del extremo nativo redondeado al cuadro superior.
   El nuevo intervalo contiene la unión de ambos. En cualquier otro caso
   se conserva exactamente la primera entrega. Nunca se intenta la segunda.
   La comparación sólo conoce los bordes de la captura. El coste de espera
   usa su extremo redondeado como referencia, sin tiempo de transporte.
4. Una detección de voz cerrada sin publicación nativa se cuenta por
   separado. No acredita que se haya dicho Nexa y no habilita acciones.
   Ninguna mezcla de intervalos cambia permisos ni borra un veto. Se usan
   los mismos grupos de FT97 por intención, distancia y partición, con el
   apagado literal explícito. Se distinguen pedidos y controles.
5. Informar la ganancia de coberturas completas, la pérdida de cada borde,
   los casos parciales sin veto, el audio extra y la espera. La aparición
   de una pérdida de cobertura, el cambio de un veto o la sustitución de
   una publicación ausente invalida esta prueba. Se exige una repetición
   exacta de cada informe. No se evalúan causalidad entre hablantes,
   seguridad de la ampliación, concurrencia ni exactitud del motor.
   No promover una política basándose en esta prueba.
