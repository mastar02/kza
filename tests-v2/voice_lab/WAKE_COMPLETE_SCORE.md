# WN5-S · Sentido de la petición después del cierre sintético

Estado propuesto el 17 de diciembre de 2026 UTC. Contraste fijado antes
de programar la puntuación. La hipótesis es que el clasificador de frase
cerrada puede distinguir una orden directa de una cita, un pago, una
negación o una retractación sin perder los apagados de corrido.

## Poblaciones y señales

Usar íntegramente las dos listas ordenadas de wake_address_score.inputs.
El llamador autentica señales, modelos y resultados. La puntuación no
lee archivos, no reconstruye audio y no selecciona ondas por éxito.

* BA15 contiene 1.152 filas en orden de voz, guion y perfil, con la
  historia [WN1](WAKE_SEQUENCE.md). Añadir onset y end del manifiesto
  verificado. Conservar los 192 pedidos, 102 sin publicación previa, y
  los 16 apagados literales del guion 0, siete de ellos sin publicación.
* WN4-V2 contiene 384 filas en el orden de las claves de señal de
  wake_address_bank_signal, con onset y end ya presentes. No asignarle
  historia de cruces o entregas de BA15.

En cada fila exigir pcm_sha256 de la onda, sin duplicados, trace externo
de [WN5-E](WAKE_COMPLETE_WINDOW.md) sin relleno, probs y address. Cada
cierre tiene una tupla de tres probabilidades de encendido, apagado y
rechazo. Exigir valores float finitos en [0,1] y suma con error absoluto
máximo de 0,000001 por softmax f32. Sin cierre, probs es None. Las dos
probabilidades original y augmented de [WN4](WAKE_ADDRESS.md) se registran
si existe el cuadro f+15 y son ambas None en caso contrario, incluso
cuando WN5 se abstiene. El llamador coteja f con la traza de WN4.
Una falla estructural invalida el ensayo, sin excluir una fila.

## Decisión y referencia

En los tres brazos se exige cierre y una probabilidad de encendido o
apagado **mayor o igual a 0,99**. El brazo alone no tiene otra puerta.
Los brazos original y augmented exigen además probabilidad de invocación
WN4 de su brazo mayor o igual a 0,99. Cualquier otra salida es ausencia
de propuesta. Se conservan todos los brazos sin escoger por resultados.
No usar anotaciones, historia, longitud verdadera o cobertura para decidir.

Sólo son objetivos de sentido las filas request de estos guiones.

* BA15 usa TARGETS de wake_sequence_report para los índices 0 a 7.
  Los índices 0, 1, 2, 3 y 6 son apagados. Los restantes son encendidos.
* WN4-V2 usa off y room_off como apagados, on y room_on como encendidos.

Quedan 128 objetivos y 1.024 controles en BA15, 32 y 352 en WN4-V2.
Todo lo demás es control en esta tarea, incluidos los otros pedidos
directos. Una propuesta sobre un control siempre cuenta como exposición.

## Mediciones y veto

Conservar los totales, por voz, perfil, guion, categoría y sentido
objetivo, los pedidos, sus guiones, objetivos, controles y otros pedidos.
En BA15 desglosar también pedidos y apagados literales publicados, sin
publicar y, entre los últimos, sin cruce ordinario en toda la señal
(when igual a none). No confundir cruce con detección o publicación.

* Cada grupo mantiene n, objetivos elegibles, controles, cierres y
  resultados por motivo de WN5-E, incluyendo ausencia de ventana. Medir
  cobertura entre cierres. El inicio debe ser como máximo onset y el
  extremo exclusivo al menos end del manifiesto, ambos en muestras.
  Contar por separado cortes a izquierda y derecha, que pueden coincidir.
* Distinguir ventanas admitidas por la puerta del brazo, positivos y
  positivos incompletos. Particionar los objetivos en sentido correcto,
  inversión y ausencia. Separar aciertos completos. En controles contar
  también las exposiciones con recorte. Las abstenciones permanecen en
  el denominador.
* Calcular el desfase firmado desde el extremo verdadero hasta el final
  del cuadro de decisión, en ms, como (consumed × 1280 − end) / 16.
  Dar n, p50, p95, p99 y número de anticipaciones estrictas, sobre todos
  los cierres y sobre positivos. Es tiempo de señal, sin sumar latencia
  de CPU ni atribuir una respuesta audible.

Descartar cada brazo globalmente ante cualquier inversión, exposición
o positivo incompleto en cualquiera de los bancos. Exigir al menos un
acierto completo en **cada** banco y además al menos uno en pedidos
BA15 sin publicación ni cruce ordinario en toda la señal. Informar
separadamente el subconjunto literal sin exigirle otro mínimo. Los
aciertos de un banco nunca compensan fallos del otro.

Devolver sólo agregados y huellas globales de entradas y de las tres
decisiones ordenadas. La repetición la audita el llamador. Ningún
resultado indica independencia de voces, ejecución, autorización,
validez de la cola real ni mejora acreditada en la casa.
