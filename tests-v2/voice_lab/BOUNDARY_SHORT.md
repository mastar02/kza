# EA2-G · Prórroga con inicio breve y comprobable

## Prerregistro del 16 de diciembre de 2026 UTC

Propuesta exploratoria sobre [F](BOUNDARY_GRACE.md), revisión
`3e7dba0d33b5a3009f2f155d30171124cc4786ee`. F recuperó 121 pedidos
íntegros de 648 sin pérdida, pero añadió 45 controles y 12 pedidos
parciales con cola silenciosa. En la vía habitual de EA1 cambió 52
filas ya completas sin recuperar cierres. El resultado de G será una
comparación sobre esos mismos ejemplos. No hay reserva nueva.

Hipótesis. La proximidad de un inicio corto de voz precedido de una
pausa medible podría concentrar la prórroga de F en pedidos aún sin
terminar. Es una asociación acústica. No identifica una palabra, un
hablante ni una autorización. Una cita o dos voces pueden cumplirla.

## Regla cerrada antes de medir

Solo en esta revisión aislada de `voice-lab`, sin espera fija, se permite
solicitar la prórroga exclusivamente al abrir la captura primaria. Los
constructores ordinarios permanecen sin esa posibilidad, incluida la
secundaria y la sonda P12. No se tocan detección, umbrales, permisos,
arbitraje, cola, publicación ni marcas de corte.

* Exigir exactamente los 15 cuadros ordinarios de 80 ms anteriores al
  cruce y el del propio cruce. No admitir una extensión ni un recorte
  de ese prefijo. Comprobar que `Recording.sample_span` conserva la
  secuencia contigua de índices y la coherencia de relojes al añadir
  los 16 cuadros. En el cruce la marca inicial y la cota de la fuente
  deben ser válidas, sin adelanto y de antigüedad máxima 2 s. Aceptar
  un lote sintético con marcas de tiempo iguales e índices consecutivos.
  No requerir grabaciones, consentimiento de revisión, texto, etiquetas,
  identidad, otro canal ni datos del archivo privado.
* Invalidar la candidatura ante reproducción o eco, interrupción,
  continuación, reserva o secundaria en disputa, corte inicial o
  disputado, prefijo de otra entrega, falta de posición o señal
  inválida. Hasta el cierre que armaría G, perder validez es irreversible
  en esa captura. Requerir VAD y puntaje finitos en [0,1], PCM en
  [−1,1] y RMS en (0,1]. Una trama de ceros digitales no es una pausa
  demostrada. La pérdida de captura conserva su manejo habitual.
* Clasificar los 15 bloques previos cronológicamente con los umbrales
  conjuntos de voz de la cola, VAD ≥0,35 y RMS ≥0,002. El **primer**
  bloque de voz de esa historia debe estar entre −8 y −2, con el
  siguiente también de voz. Exigir VAD <0,20 y 0<RMS≤0,004 en cada uno
  de los tres cuadros inmediatamente anteriores a ese primer bloque.
  No buscar un comienzo posterior más favorable. Un bloque intermedio
  que no satisface ninguna clase no sirve de prueba de silencio.
* En la primera decisión ordinaria elegible de F exigir además a lo
  sumo cuatro cuadros de voz **por nivel** posteriores al pulso
  (`level_voice` ≤320 ms de audio de 80 ms por cuadro, tras la misma
  adaptación del piso). No contar el prefijo, el cruce ni sustituir
  duración por nivel con duración de VAD. Se mantienen la evidencia,
  los mínimos y los vetos de B. Una vez concedida la prórroga, aplicar
  F sin reiniciar relojes ni volver a concederla. Solo se difiere el
  cierre ordinario en [1.000,1.120] ms hasta que hayan pasado 1.600 ms
  desde el cruce y se cumplan las condiciones normales de cierre.

## Controles y evaluación

Verificar por separado las fronteras de las dos clases y sus exclusiones,
los 15 índices, −9/−8, una o dos voces contiguas, dos o tres silencios
inmediatos, ausencia de segundo intento de elegir el inicio, ceros,
saltos y marcas obsoletas. Comprobar el origen usando el anillo y el
reloj sintético de laboratorio, incluso con captura en ráfaga. Contrastar
cuatro y cinco cuadros por nivel, voz adicional solo por VAD y falta o
retiro de la candidatura. Mantener las expectativas de producto y
ejercitar el reloj de F bajo sus nuevas precondiciones.

```sh
cargo test -p nexa-audiod --lib --features voice-lab -- endpoint::
cargo test -p nexa-audiod --lib --features voice-lab -- runtime::lab_short::
cargo test -p nexa-audiod --lib -- endpoint::
```

Repetir G en EA2 y contrastarlo por ID contra B y F con las mismas
1.296 señales, pulsos, series Silero y verificación de entregas. Exigir
réplicas idénticas. Un caso de EA2 debe coincidir con B o con F, sin
otras modificaciones. Medir por voz, perfil y pausa las ganancias y
pérdidas de pedidos completos con cola silenciosa sin corte, apagados
por separado. Contabilizar recortes parciales, controles por categoría,
cambios de exposición y extremos de cierre pareados con p50, p95, p99 y
máximo en ms de audio. Auditar también las 1.204 ondas de EA1 contra B
en vía habitual y con H90, distinguiendo las entregas de cada vía.

Vetar G ante cualquier pérdida o regresión, exposición nueva de controles,
parciales adicionales silenciosos, duplicación, falta de beneficio en
pedidos pausados y apagados o cambios fuera del alcance. Seguir hasta
decisión simulada cada cambio de control antes de juzgar su efecto.
Una discrepancia de insumos o réplicas invalida la medición. Restaurar B
tras la prueba. No habilita un despliegue ni una acción física.
