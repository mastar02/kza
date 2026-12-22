# WK264-E · Primer cruce segmental en HF2 y WN4

Prerregistro sobre `2368e9356d7c01cc69b079d611be5e5d0a23bc52`. Se fija antes
de evaluar la propuesta. Sólo se usan ondas sintéticas ya conocidas. El
ensayo en sombra no abre una reserva, atribuye independencia, mide acciones
ni autoriza uso en producción. Ajuste, coste y contaminación del entrenamiento
se verifican fuera de este módulo.

## Bancos y reloj

* HF2 conserva las 512 ondas de `fresh_run.inventory` y `signal`, la grilla
  y los primeros cruces P12 de `fresh_score.summarize`. Se exigen los sellos
  `adapt_eval.BANK` y `adapt_eval.ORIGINAL` del manifiesto y la comparación.
  Hay 192 solicitudes, 192 rivales fonéticos, 64 menciones y 64 no órdenes
  con nombre. Los 192 pares solicitud/rival se vinculan por voz, par y perfil.
* WN4-V2 conserva las dos réplicas verificadas por `wake_address_bank.verified`
  con `temporal_held.HELD` y `PRODUCER`. Cada una de las 384 ondas distintas
  cuenta una sola vez. P12 recorre el mismo PCM con `wake_contrast` en CPU,
  historia nueva por onda, ventanas de 12 cuadros y umbral inclusivo 0,9 f32.
  Sólo 64 pedidos directos dan crédito. Las 128 negaciones y cancelaciones
  dirigidas se cuentan aparte de las 192 exposiciones posibles en citas,
  nombres rivales y habla sin nombre.
* Se valida cada banco antes y después. Se llama a `observe` una vez por
  onda íntegra, sólo con sus muestras mono de 16 kHz S16/32768 en float32
  contiguo de sólo lectura. Se conserva el primer cierre positivo en cuadros
  de 1280 muestras, base 1, o la ausencia. La unión toma el mínimo disponible
  entre P12 y segmental. No se fabrica un ancla SC2, ni se recorta, reinicia
  o corrige un cruce por la referencia. Invertir el recorrido afecta sólo
  al orden de las ondas.
* El cierre es prematuro si cae en el inicio o antes, oportuno desde la
  muestra siguiente hasta el fin más 12 800 muestras inclusive y tardío
  después. Se mide sobre el reloj original de cada onda. Los controles
  nunca suman aciertos. Los valores históricos de comparación de P12 son
  100 pedidos oportunos en HF2 y 38 directos oportunos en WN4.

## Pares y descarte

Se contrasta cada alternativa por separado con P12 sobre las mismas ondas.
Se cuentan los cuatro estados de cada par, con ganancias y pérdidas separadas,
para cruce, oportunidad de pedido y apagado, exposición y cruces fuera de
ventana. Se desglosa por grupo y perfil. El resumen publica agregados y una
huella SHA-256 de los registros canónicos por onda en orden del inventario
que liga banco, identidad, PCM, referencia y primeros cierres de los tres
brazos. Una segunda pasada debe reproducir todo el resumen.

Se veta una alternativa ante cualquiera de estas condiciones.

* Pierde un pedido oportuno de P12, aunque otra ganancia lo compense.
* Introduce un prematuro o tardío por onda en cualquier grupo, aunque P12
  también haya cruzado en otro momento.
* En HF2 gana menos de cinco oportunos netos, carece de un apagado oportuno
  con P12 ausente o expone un control nuevo. Se veta además todo cruce nuevo
  o adelantado que sea prematuro o caiga en el inicio del nombre o antes,
  incluidas las menciones.
* En WN4 falta mejora neta en directos o se expone una onda no dirigida
  antes omitida. Se veta también adelantar un cruce de P12 si el nuevo es
  prematuro o la onda es no dirigida, según `temporal_held`. Las exposiciones
  dirigidas de negación y cancelación quedan visibles por separado.

Pasar estos filtros no demuestra reconocimiento de la orden ni garantiza
seguridad o eficacia en otra población.
