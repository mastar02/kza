# QE1 · Vencimiento de una captura sin indicios de habla

## Protocolo registrado antes de probar

**Candidato de laboratorio. NO APTO PARA PRODUCCIÓN.** Referencia A
`9d74becdaadb6b1366dd940e5dff9adcdef2a21b`, [protocolo LP1](LATE_PRESSURE.md).
[Resultados de LP1](LATE_PRESSURE_RESULTS.md) en `88df15e5`. La primera
reserva ya se examinó. Toda comparación sobre esos bancos es exploratoria.
Mantener cerrada la reserva ciega. No ajustar parámetros con los resultados.
Sin red, dispositivos, audio privado, ASR ni autorización de órdenes.

**Hipótesis.** Una activación primaria aislada de fondo puede ocupar el
endpoint antes de una orden y dividir la voz entre dos publicaciones. Si
tras 1,20 s de audio posterior al pico aún sigue sin haber indicios de
habla, terminarla como `NoSpeech` podría dejar libre la vía primaria para
otro cruce natural. Se eligen 15 cuadros por la longitud del preámbulo
ordinario. El riesgo es descartar un nombre auténtico que el VAD y el nivel
omitieron, sobre todo con una pausa larga antes de un verbo sin otro pico.

### Regla fija

- Doble activación explícita mediante la feature `voice-lab` y la variable
  de **compilación** `KZA_VOICE_LAB_QE1=isolated`. No se consulta ninguna
  variable de entorno en el servicio. Un constructor con `.with_arbiter`
  veta el ensayo aunque no haya competidores visibles. El árbitro sólo
  puede ser el privado de `RoomPipeline::new`, como en LP1. Los constructores
  compartidos de `src/main.rs` quedan excluidos. Evitar retirar una toma
  que pueda estar bloqueando una reserva de otra sala.
- Una oportunidad para la primera primaria del primer flujo. Sólo a 0,40,
  guard inicial sin siembra ni otro experimento de fin de voz. Consumir la
  oportunidad aunque el primer pico no reúna los requisitos. No rearmar
  ante cortes, reinicios de modelos, cambio de demanda, cierre ni reapertura.
- Exigir 24 cuadros previos consecutivos de fondo, el mismo fondo durante
  el pico y otros 15 cuadros completos de fondo posteriores. Para cada uno
  exigir VAD en [0, 0,10), RMS positivo ≤0,002 y por debajo del umbral de
  nivel del momento. El cero digital invalida la ventana. La exigencia
  de VAD usa el umbral más bajo de evidencia de nivel de `endpoint.rs`.
  El techo absoluto conserva el de LP1. Fuera del único pico exigir scores
  primarios por debajo del piso diagnóstico de 0,15. Excluir también señales
  auxiliares de 0,15 o superiores y entradas inválidas.
- Exigir procedencia temporal continua. Vetar reproducción, eco,
  interrupción, seguimiento, captura secundaria, actividad ambiental
  suscrita, comparación privada, marcas de inicio recortado y cualquier
  pérdida de continuidad o permiso. Al vencimiento comprobar también que
  el endpoint original sigue escuchando sin voz, incluso después de sus
  ajustes de nivel. Un indicio de habla en el cuadro 15 conserva la toma.
- Dejar que la ruta ordinaria contabilice un rechazo. Conservar sensibilidad,
  permisos, límites, arbitraje y contadores. No crear otra detección, guardar
  ni empalmar muestras, trasladar el score, extender una toma ni utilizar
  una etiqueta para decidir. Medir también la posible admisión de una
  segunda activación natural que el primer endpoint habría absorbido.

### Comparaciones y límites

1. Probar la misma suite con y sin la activación de compilación. Incluir
   flujo aislado y compartido, 14/15/16 cuadros, solicitud posterior con y
   sin cruce propio, evidencia previa y en el pico, silencio digital, ruido,
   VAD limítrofe, pausa larga tras el nombre, interrupción de la prueba y
   veto por demanda. Comprobar el caso adverso de voz tardía sin segundo
   pico. Si se pierde, medirlo y conservarlo como objeción al despliegue.
2. Ejecutar sin cambios [LP1](LATE_PRESSURE.md) frente a A y con el mismo
   plan sellado. Las 1.204 ondas y los 1.147 pulsos se conservan. Auditar
   la activación antes de ejecutar porque el encabezado de LP1 sólo
   identifica el código, sin registrar esa opción de compilación. Además,
   contrastar capturas normales de ajuste, guard y primera reserva sin
   pulso ni prefijo artificial. Examinar pausas y controles por separado.
3. Informar por banco y distancia aperturas y rechazos, cobertura íntegra
   del primer pedido, muestras perdidas, tomas incompletas, cortes, dobles
   publicaciones y exposiciones de controles. Separar cambios sin presión.
   Una detección acústica o publicación no acredita una acción. Exigir
   mejora de integridad en ambos bancos de pedidos y cero nuevas pérdidas,
   multiplicidades, exposiciones, aperturas dudosas o cambios de los
   controles comunes para considerar otra prueba. Una regresión en la
   demora sin segundo pico impide recomendar la regla para la instalación.

La [observación histórica de 2.5.28](../../docs/research/2026-12-15-nexa-laboratorio-de-voz.md)
registró VAD máximo menor de 0,20 en 126 de 127 cierres sin voz. Faltan
los datos conjuntos de nivel, VAD desde antes del pico y segundo cruce,
además de intención independiente. Ese agregado no permite atribuirlos a
falsas activaciones ni estimar cuántos cumplirían QE1. Un impacto de nivel
alto, un canal congelado o voz de fondo requieren otra hipótesis.
