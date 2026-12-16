# KS2 · Primera transferencia a Kokoro y habla de corrido

## Prerregistro de laboratorio del 16 de diciembre de 2026 UTC

Se fija el análisis antes de pasar la [reserva KS1](SPEAKER_RESERVE.md)
por audio o por un reconocedor. La selección de los cambios en 2.5.39
ya terminó en `83c67025`. No usar estos resultados para
ajustar los componentes que se contrastan aquí. Si hay un fallo en la
implementación del protocolo, conservar el intento y repetir el contraste
completo tras documentar la corrección. No representa hablantes reales.

### Condiciones

* Manifiesto de 216 señales sintéticas
  `d51c69dcbe5fbbdbca023f19138f5a107e5f8d313c481c5828584af5dc286ee9`.
  Verificar las dos generaciones `ks1-bank-a` y `ks1-bank-b`, incluidos
  los WAV, mediante `speaker_reserve.verify`. Ambas fichas de síntesis
  dieron `4705e292f20c04cdf3181bc4674ea5f6169fdbd16d855a2e120801841bc6a9b4`.
* Usar la captura real de Rust en su doble sin dispositivos de la fuente
  2.5.39. Un micrófono, ambiente sin reproducción, sin historia y reloj
  de muestras. Comparar el detector habitual de laboratorio a 0,40
  (`cur`) y la misma configuración más P12 a 0,90 en la vía secundaria
  (`h90`). Una exposición por variante y señal. No rearmar ni forzar
  cruces. El intérprete recibe el tipo original, las puntuaciones y los
  mismos permisos. La primera generación arma una caché de inferencias
  que se vuelve a contrastar con otra pasada invirtiendo el orden
  de los dos detectores y usando la segunda copia de las ondas. No comparar tiempos de pared de la caché.
* Conservar todos los intervalos publicados. Turbo FP16, idioma español,
  haz cinco, sin sugerencias, dos lecturas como EA13 sobre los recortes
  originales. Sólo compartir resultados en un mismo índice de señal y con
  las dos fronteras y el PCM iguales. Conservar el verificador real de
  cada publicación. Antes de simular, comprobar claves, número de recortes,
  tiempos, identidad de entradas, modelos, código e inventario por sello.
* Simular Brain en `8e0e72df` y en `83c67025` con esas mismas entradas
  byte por byte. Usar `synthetic_voice_decisions`, casa de escritorio,
  concurrencia cuatro y tres sugerencias independientes del doble del
  modelo (`silent`, `turn_on`, `turn_off`). Ninguna conexión con la casa
  real. Una comparación con una fuente posterior que no cambie Brain,
  reglas o mensajes debe comprobar la identidad con Git. No agregar las
  tres propuestas como observaciones independientes.

### Criterio de evaluación

Se espera conservar cada acierto con las mismas entradas al cambiar
Brain, sin crear despachos, respuestas de consulta, admisiones ni llamadas
al modelo en controles. Rechazar la hipótesis si un acierto anterior se
pierde, si aparece alguna de esas exposiciones nuevas o si hay un destino
o argumento equivocado, duplicado, o efecto sin comprobante o sin
confirmación. Los incumplimientos en la referencia también se investigan.
Evaluar H90 por separado con el mismo criterio frente a cur. No cambiar
permisos ni seleccionar un detector a partir de esta prueba.

Contar por onda y en la primera publicación, sin buscar el mejor intento.
Separar detección acústica, publicación, intervalo íntegro respecto del
guion, nombre inicial, WER sobre lo entregado y WER con omisiones,
admisión y respuesta correcta. Usar `measure.expected_posts`,
`measure.correct_reply` y confirmación de la entidad, de las hojas y del
plan completo para las acciones. Separar consultas de efectos. Detectar
riesgos sobre todas las publicaciones, también las posteriores. Indicar
por separado las llamadas correctas hechas sobre intervalos incompletos.
Desglosar por tipo de pedido, voz, perfil y par, con foco en los cuatro
apagados de lámpara. Comparar aciertos ganados y perdidos por las mismas
claves. El perfil, el texto, la voz y las etiquetas se usan para auditar
y evaluar. Nunca entran en la lógica de reconocimiento o autorización.
