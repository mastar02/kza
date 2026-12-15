# Dos pedidos en una misma casa simulada

## Prerregistro del 15 de diciembre de 2026

Propuesta de laboratorio, base de implementación `79788a8094ef25773d7ed1934f399fe7fffb50bc`.
Se conocen los resultados anteriores por separado. La hipótesis es que una
casa compartida puede cambiar la interpretación, el estado consultado o la
ejecución del segundo pedido. Reentregar el mismo mensaje debe ser inocuo.
Congelar esta matriz y estos criterios antes de implementar y medir.

### Evidencia previa

Tomar sólo el ensayo sintético neutral de [Brain por recorte](PAIRED_BRAIN.md)
en `b2bfb3dbbd2cc0675948a162127ad55818fc1bcc`, protocolo `8c11f4ac`.
Fijar SHA-256 de sus informes y del [banco](FLOW_PAIRS.md).

| Archivo | SHA-256 |
| --- | --- |
| Brain, run.json | `1ffc7ce5577f2b5b660e1672e4e828f5170dafe56fe00f02d8e5b68507feef5b` |
| Brain, cases.jsonl | `c0bf80e6b6f276d27d80987a4cbb275ac6567c3350df03ce02cf23d283103aa7` |
| Banco, run.json | `9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512` |

- Verificar informes completos, configuración, procedencia y los 13 archivos
  de resultados. Verificar manifiesto, regiones y 360 WAV por huella, límites,
  orden y PCM de cada recorte. Reconstruir puntuación y casos históricos a
  partir de las decisiones y recibos. No leer modelos ni repetir detección o
  ASR. La cadena externa hasta las cinco transcripciones se hereda del informe
  fijado, sin atribuirle el Git nuevo ni regenerar sus versiones anteriores.
- Copiar las tres entradas de decisiones **byte por byte**. Cada política
  conserva sus publicaciones nativas y su única lectura Turbo sin pistas,
  identidades, origen, sombra, tiempos de recorte, calidad, cola y cortes.
  `speech` y `named` quedan excluidos. Las etiquetas sólo se usan al evaluar.
  Ningún texto, permiso o lectura de respaldo se inventa.

### Tratamientos

Comparar `current`, `h90` y `subordinate` con tres perfiles locales fijos,
`silent` (503), `turn_off` y `turn_on`. Nueve combinaciones por tratamiento,
27 pasadas con el mismo checkout limpio. Hasta cuatro fixtures simultáneas.
El universo conserva 72 pares a 4, 8, 24, 40 y 96 tramas, 480 posiciones
de pedido, 240 de control y 120 WAV con dos pedidos. Contar también los WAV
sin publicación, sin crear un turno para ellos.

1. **Aislado actual**. Repetir la prueba anterior por recorte con el Brain
   de este checkout. Comparar por separado contra el histórico para detectar
   diferencias de versión. Esta referencia actual es la base del contraste.
2. **Sesión simple**. Un Brain, base temporal, casa y flujo de eventos por WAV
   con publicaciones. Comenzar como en la referencia, con luz y Cosmos apagados,
   brillo 255, azul y aire apagado. Ordenar por publicación nativa, sin ordenar
   por texto, destino o posición esperada. Mantener el ID por WAV y ordinal.
3. **Sesión con reentrega**. Tras observar cada turno, antes del siguiente,
   repetir una vez el mismo mensaje de audio simulado con el mismo ID, época,
   marcas de tiempo y contenido. Ofrecer el mismo guion de lectura y de cola
   por si Brain lo consulta indebidamente. Nunca cambiar el ID para simular
   una retransmisión. Un ID distinto, incluso con el mismo texto o efecto,
   representa otra publicación y se evalúa con la geometría original.

La casa usa la misma hora inicial que la referencia. Para el reloj de captura
virtual el WAV comienza al terminar la preparación. Usar milisegundos desde
ese origen, inicio `start/16`, fin `ceil(end/16)` y marca de invocación acotada
por `min(fin, inicio + 2000)` como en la simulación previa. Entregar al máximo
de los fines observados hasta ese ordinal, registrando empates y retrocesos.
Una reentrega no avanza el reloj. Es una convención reproducible, no el
instante real de publicación. La espera de TURN y fin de reproducción usa
tiempo monotónico real y termina antes del siguiente mensaje. El guion
entrega sólo una lectura por mensaje. No permitir que una segunda lectura
consuma el siguiente recorte. Mantener tipo 1 o 5 y `follow_up_of` vacío.
No inferir permiso de seguimiento ni fabricar audio hablado o contexto.

### Evaluación

- Registrar por entrega identidad y huella del paquete, tiempo, admisión o
  descarte explícito, lecturas solicitadas, consulta de cola, respuesta,
  reproducción, llamadas al modelo, POST ordenados, cambio de historial por
  identificador de solicitud y estado de la casa antes y después. Comprobar
  continuidad y reconciliar los acumulados al cerrar el WAV. Un silencio o
  un timeout por sí solos nunca demuestran deduplicación.
- Conservar los criterios de [Brain por recorte](PAIRED_BRAIN.md) sobre un
  solo contacto íntegro, evidencia, confirmaciones, efectos, consultas y
  controles. Para preguntas de estado y hora en sesión exigir el valor
  observado antes del turno y el reloj simulado, con reproducción completa.
  Informar si la respuesta cambia. Un estado que ya coincide con el deseado
  sin los POST exigidos no acredita ejecución. La geometría sólo compara
  publicaciones, sin atribuir contadores internos del detector no disponibles.
- Exigir por reentrega un incremento unitario del contador de duplicados y
  cero TURN, STT de comando, consulta de cola, respuesta, reproducción, llamada
  al modelo, POST, recibo o cambio de estado. Contar cualquier infracción por
  separado, incluidos los efectos sin recibo y los POST idempotentes. Ninguna
  retransmisión adicional suma un acierto. Excluir del crédito el turno con
  una reentrega anómala. Separar efectos repetidos en contactos distintos.
- Publicar denominadores y ganancias y pérdidas por posición, margen, perfil
  y método para pedidos, acciones, consultas, ambos pedidos y controles.
  Comparar histórico con aislado, aislado con simple y simple con reentrega.
  Comparar además las políticas con `current` en cada tratamiento. Señalar
  cambios de admisión, respuestas y planes, y efectos sobre controles,
  recortes parciales, mezclados, sin destino o sin evidencia de cierre.
- Rechazar evidencia incompleta, sustituida o incoherente. Conservar un
  resultado adverso comprobable como resultado, con alertas ante pérdida de
  aciertos, exposición nueva, efectos dudosos o fallos de deduplicación.
  Publicar todo junto o sólo un error acotado sin mensajes de excepción.

Las repeticiones comparten voces y textos. Los resultados son descriptivos.
El ensayo usa Brain real sobre UDS de prueba, STT y TTS simulados y HTTP
local contra dobles. No mide solapamiento real, interrupción de una respuesta,
latencia de servicio, seguimiento, reinicio, reentrega tras la ventana de
deduplicación ni comportamiento doméstico. No habilita despliegues ni acciones.
