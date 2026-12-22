# WT463 · Desacuerdo y cobertura de las publicaciones secundarias

Análisis exploratorio del 22 de diciembre de 2026 a partir de
`a97d0e21b3c89acc4f221c4a97443b62263a09cd`. Los resultados previos de
[WT453](VERIFIER_REPLAY.md) ya se conocen. Este análisis no cambia el
criterio de aquel ensayo, ninguna lectura ni la lógica de la casa.

## Evidencia y pregunta

Revalidar en su revisión exacta los 18 archivos y el inventario de
WT453 con raíz `c9509babcd28d486e380cc3c903f92372a60f9ee37be957005fa7e27a1605b93`.
Mantener las 90 ausencias, 97 entregas primarias y 35 secundarias. En
estas últimas FT63 comprueba la forma de las respuestas de hora pero
no acredita el instante de la simulación WT307. Separar esa limitación
de diferencias en autorización, intento, efecto y éxito fuera de la
hora. No asignar aciertos a la hora por cumplir sólo el formato.

¿Dónde todavía podría servir una segunda opinión? Para cada lector
primario reconstruir ambas direcciones de sus tres verificadores y
medir por separado el subconjunto donde la primera lectura consumida
y Parakeet dan secuencias de palabras no vacías y distintas en los
dos sentidos. Definirlo sólo a partir de las lecturas de control.
Separar acuerdo en ambas, desacuerdo en ambas y otros casos. Mostrar
los cruces entre acierto en el control y acierto con cada testigo,
las pérdidas y los cambios de efecto. No elegir un lector según el
resultado, completar colas desconocidas ni generar nuevos pedidos.

## Reglas del desglose

Contar cada posición una vez. Conservar por separado todos, hora,
resto, acciones, F02 y F04. Para cada uno publicar los tres grupos
de acuerdo y el total. Contar acierto, admisión, intento y efecto
sólo con ambas pasadas. Las diferencias de paridad con WT307, uso
de cola desconocida, incidentes, inestabilidad y vencimientos se
cuentan si aparecen en cualquiera. Separar desacuerdo de texto de
cambio de efecto, y transición de admisión de ganancia de acierto.
No exportar texto ni predicciones por posición.

Se conserva el veto completo de WT453 para cada brazo. El diagnóstico
no consume tiempos de nuevas inferencias, no estima precisión en la
casa, no incluye controles independientes y no habilita promociones.
Las consultas nuevas a la cola de WT456 son otro ensayo y nunca forman
parte de estas 18 entradas. Publicar el resultado sólo si la identidad,
las dos direcciones y los totales se pudieron comprobar.
