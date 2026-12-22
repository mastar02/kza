# AR369 · De la elección entre salas a la primera acción comprobada

Protocolo propuesto el 22 de diciembre de 2026 UTC. Prueba de desarrollo
sobre mezclas sintéticas conocidas. No incorpora señal de KZA. Las casas
son dobles locales del ensayo `synthetic_array_brain`. Ningún resultado
autoriza cambios de sala, captura, permisos, modelo o ejecución real.

## Pregunta y población

En [AR226](ARRAY_ALTERNATE.md) cambiar el orden de llegada llegó a cambiar
la sala elegida sin cambiar las cuatro señales. En AR346 se vio que un
testigo de otra sala mejoró a veces una lectura. Faltaba comprobar si
alguna de esas diferencias cambiaba la autorización o el efecto.

Repetir el protocolo de AR226 en el producto 2.5.81
`6f5b40bb0336b8fb02f9acfe421ee48e657244c2`, con el laboratorio AR245 de
`2cbf78d835971f9a2bb88e38082a6c45cf941e90`.
Fijar las 174 ondas cercanas del ajuste de BA1, tres voces por 17 pedidos
y 41 controles. Probar clear, gain, impact y tie, con los mismos dos
órdenes de procesamiento de AR226 por mezcla. Total de 696 mezclas,
204 pedidos (132 acciones y 72 consultas) y 492 controles. Se contabilizan
aunque ninguna sala publique. Mantener todas las entregas posteriores.
No equiparar otra lectura del mismo recorte con una observación adicional.

Reproducir únicamente el detector principal con VAD y contexto silencioso.
La rotación de este estudio es cero. El origen en clear, gain e impact
es el rol 0, escritorio. En tie no hay origen conocido. Sin grabación
doméstica, verificador del detector secundario ni respuesta generativa.
La ejecución concurrente de los cuatro micrófonos es simulada.

## Datos comunes y condiciones de parada

| Identificación anterior | SHA-256 |
| --- | --- |
| Contrato AR226 | `146b0cad8e0a24aae0833e1d88da63fa9ddb2c7c50b16f9449b8a2884b9ae6da` |
| Adquisición AR226 | `212332d78b669a8fc4280c64202a31f4af17c08ff98cde898b68c790c698bb63` |
| 263 intervalos | `e034e28bc460af597e175024398bc55ec34e4f942f40f3b857633b1e936413ef` |
| Lista de huellas de las seis lecturas | `a25ea37fa29d7bdc522d520b0bdb209f547a970e6155b06b0538170a9e1f5418` |
| Resultado AR346 | `03f9e421ea147ca98b7b34d77840f3280ce4e6fc0c3e5c760bfea79c614d2ead` |

Antes de evaluar la casa, verificar el plan y volver a obtener dos veces
las trayectorias nativas, el resultado del arbitraje y los intervalos.
La sonda registra la puntuación y el RMS de la decisión exacta, el tipo
de entrega y el estado de la cola de voz consultado al terminar la
alimentación. Un dato desconocido no acredita silencio. Se conservan
selección, ambigüedad, recuperación, indicador de recorte y duración.
No completar un campo ausente por una constante favorable.

Exigir identidad al repetir la captura. Contrastar el plan, las trazas,
los contadores, los intervalos de las cuatro salas y cada evento con
AR226. Hacer visibles los cambios de los indicadores de corte. Aceptar
los datos de CT2 originales sólo cuando hay correspondencia exacta de
posición, intervalos y contenido de las cuatro señales. La diferencia
de una marca de corte por sí sola no cambia el audio. Una diferencia
en el audio requiere un inventario nuevo y repetir las seis lecturas
antes de puntuar. Si cambia el arbitraje o el material de entrada, no
mezclar los recibos. Conservar la información del desacuerdo.

## Contraste en la casa simulada

Los doce lotes cruzan lectura de ida y vuelta, base, WLA1 y WLA2, y el
micrófono ganador o el testigo. El testigo se elige por el máximo único
de puntuación primaria ajena de al menos 0,40 en el intervalo de AR226.
Cuando no existe se conserva el ganador. No consultar el texto, el
resultado ni el destino para elegir. Sólo sustituir texto y tres medidas
de confianza del lector. La sala de la entrega y toda la información
acústica de admisión siguen siendo las del ganador. Es una prueba
contrafactual. No acredita que se disponga de la otra señal en vivo
ni que los dos lectores sean independientes.

Usar un identificador estable por posición y número de publicación, con
una casa aislada por entrega. Repetir el identificador una vez ante el
mismo servicio para acreditar la supresión del duplicado. Invertir el
orden de los motores, las condiciones y los casos en la segunda pasada.
Conservar el orden de las publicaciones dentro de cada caso. Preparar
los doce guiones completos antes de consultar el simulador. Enviar
una única lectura por entrega, sin rellenar lecturas solicitadas y sin
texto adicional de verificación. Vincular con la huella del lote y su
posición, incluso si algunos guiones son idénticos. El simulador recibe
ceros de la duración de la publicación. El instante de activación y los
tiempos de despacho se modelan como en [el contrato](ARRAY_BRAIN_NATIVE.md).
El tiempo informado por Brain no mide el coste de repetir la inferencia.

En encendidos, activación de escritorio y amarillo empezar con las
luces y Cosmos apagados. En el resto empezar con ambos encendidos.
Comprobar la luz del escritorio en las posiciones 0 a 4 de la lista de
pedidos. Del 5 al 8 comprobar también Cosmos y el orden de los contactos.
En 9 y 10 comprobar RGB [255, 255, 0]. Los destinos de 0, 1 y 9 son
implícitos. No acreditar una acción implícita ambigua, recuperada o sin
origen conocido. Para 11 a 16 observar respuesta sin cambio de estado.
El simulador no certifica el contenido semántico de esas respuestas.

## Medición y descarte

Contar una vez cada mezcla, distinguir alcance en algún pase y éxito
de la primera publicación en los cuatro cruces de orden. Exigir cobertura
del intervalo para ganador y lector, cola quieta comprobada, destino,
operación y comprobantes concordantes. Distinguir efecto íntegro con
respuesta y publicación única. Contar cambios al invertir llegadas y al
invertir el reconocimiento por separado. Desglosar controles, pedidos,
acciones implícitas, explícitas, apagado local, consultas y perfiles.

Vetar cualquier pérdida de acierto, lectura ausente, nuevo riesgo,
exposición indebida, efecto en control o consulta, dirección o sala
equivocadas, repetición, afirmación sin comprobar o deriva de respuesta
al repetir el reconocimiento. Comparar cada sustitución con su ganador.
No usar una ganancia agregada para compensar una pérdida individual.
La falta de vetos sólo permite ampliar las pruebas. Este montaje no
estima tasas por hora, tiempos de extremo a extremo ni precisión en uso.
