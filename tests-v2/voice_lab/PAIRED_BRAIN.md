# Decisiones de Brain sobre dos entradas sintéticas

## Prerregistro del 15 de diciembre de 2026

Estado propuesto. Fuente de la simulación `4294a19bd4f21e629feb24a5e3c117565500296f`.
Se conocen los ensayos previos de cobertura y lectura. Este registro precede
a la medición de decisiones sobre pares. Hipótesis de trabajo: una cobertura
acústica mayor puede recuperar el segundo pedido y, a la vez, exponer un
control o permitir efectos con atribución dudosa. Contar ambos movimientos
por separado, sin ajustar umbrales ni cambiar una frase tras ver las salidas.

### Entradas y ejecución

- Usar la grilla completa de [pares](FLOW_PAIRS.md). Son 72 pares a 5 márgenes
  de 4, 8, 24, 40 y 96 tramas, 360 ondas, 480 posiciones de pedido y 240
  controles. Hay 120 ondas con dos pedidos. Cada repetición comparte voces y
  texto con otros márgenes. Los cocientes son descriptivos.
- Reproducir las validaciones de [lecturas](ISLAND_READS.md), incluidos los
  SHA-256 externos de las cinco lecturas congeladas y sus metadatos, el banco,
  la caché, las capturas nativas con sus informes y las islas. Exigir la misma
  geometría, orden, multiplicidad y PCM mono, Turbo sin pistas, voz en español,
  haz 5, una lectura y sin VAD ni relleno. Excluir todo el ensayo si hay pistas.
  No se vuelven a cargar ni a verificar los pesos con este procedimiento.
- Sólo `current`, `h90` y `subordinate` llegan al simulador. `speech` y `named`
  se validan para mantener el protocolo de origen. No tienen autoridad, ni
  siquiera como candidatos simulados. No se eligen recortes con las etiquetas.
  Conservar en cada decisión el ID `tune-90-NNN-G` y el ordinal de publicación
  desde cero, el texto y las confianzas literales de la lectura, la sombra
  de Parakeet, origen, puntuación, RMS, soledad, corte inicial y estado de
  la cola de voz. Conservar los límites y las huellas de entrada como
  procedencia. No generar una segunda lectura si Brain la solicita.
- Simular los tres métodos con silencio del modelo local (503) y con sendas
  sugerencias `turn_off` y `turn_on`. Nueve corridas independientes, cada una
  con concurrencia 4, una casa simulada de escritorio nueva por publicación y
  Brain real del checkout en la prueba Rust `synthetic_voice_decisions`.
  Ningún acceso a dispositivos, modelos ni servicios externos. Exigir recibos
  en el orden exacto de los recortes, SHA-256 de entrada como 32 bytes, perfil,
  cola, intentos de lectura y contadores coherentes. Rechazar sustituciones,
  omisiones y sobrantes. Conservar también los resultados fallidos de Brain.
- La geometría del audio procede de capturas continuas. El intérprete recibe
  los recortes en sesiones separadas. No se miden el estado compartido de la
  casa, seguimientos, interrupciones, deduplicación entre clips, secuencia
  real de respuestas, latencia de servicio ni estabilidad en producción.
  Los turnos simulados no validan permisos domésticos ni habilitan despliegues.

### Criterio fijo

1. Usar las intersecciones de intervalos semiabiertos de `flow_pairs_score`.
   Contar una posición por cada cuerpo original y cada margen. Distinguir
   ausencia, contacto único íntegro, parcial, mezcla y contacto duplicado.
   Un clip mixto cuenta como contacto en ambos cuerpos. Cada clip y cada POST
   se cuentan una sola vez en los totales de ejecución.
2. Para acreditar un pedido se exige un solo contacto íntegro, sin mezcla,
   corte inicial ni competencia y con sombra no vacía para el tipo 5.
   El turno debe estar admitido, sin error ni lectura faltante, usar la
   lectura entregada y no depender de una sugerencia del modelo local.
   Una petición de segunda lectura no disponible se cuenta como tal.
3. Para una acción exigir la secuencia íntegra de POST de
   `measure.expected_posts` con entidad, orden y argumentos exactos,
   `confirmed` y recibos de efectos confirmados con las mismas entidades
   y operaciones. Exigir cola observada `quiet`, comprobada por Brain y sin
   veto. Para consultas y aclaraciones usar `measure.correct_reply`, sin
   recibos ni efectos y con reproducción simulada completa. Las preguntas
   no necesitan prueba de silencio posterior. El acierto de acción mide
   ejecución simulada, sin exigir una determinada locución.
4. Separar contactos, admisiones, POST y efectos sobre controles. Un efecto
   es indicio de ejecución si hay POST, confirmación o algún efecto en el
   historial simulado, incluso ante rechazo. Contar por clip los efectos
   parciales, mixtos, repetidos, fuera de ambos cuerpos, sin una posición de
   acción atribuible, con plan distinto y sin cierre comprobado. Marcar las
   categorías que se solapan sin repartir efectos entre pedidos.
   El acierto por posición sólo evalúa su contacto. El acierto conjunto de
   ambos exige además que ninguna admisión ni efecto quede fuera de ellos.
5. Publicar números absolutos y denominadores por perfil, método, margen y
   posición. Informar ganancias y pérdidas emparejadas frente a `current`
   para acciones, consultas, pedidos, ambos pedidos y exposición de controles.
   Todo efecto sobre un control o de atribución incierta merece revisión,
   incluso cuando otros pedidos mejoren. Nunca emitir autorización ni una
   recomendación automática de promoción.
