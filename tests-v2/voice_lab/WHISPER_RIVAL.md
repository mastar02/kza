# WLA5 · Verificar una lectura adaptada con un modelo de caracteres

## Prerregistro del 19 de diciembre de 2026 UTC

En [WLA2](WHISPER_CONTRAST_FIT.md) el adaptador mejoró la lectura de
apagados, pero propuso órdenes ante controles. En [WLA3](WHISPER_LATERAL.md)
exigir coincidencias por posición con las dos lecturas neutrales eliminó
también la ganancia. Se contrasta ahora una hipótesis acústica distinta.
Si el verbo está en la onda, un segundo modelo podría preferir la frase
adaptada completa frente a hipótesis de pago, cita, cambio de sentido,
otro destinatario y negación. Se mantienen los parámetros publicados en
[Rival CTC](RIVAL_CTC.md). No se entrenan pesos ni se busca un umbral.

## Material fijo

Usar las 521 primeras entregas distintas de GR5, con el mismo inicio,
fin y SHA-256 del PCM que WLA3. Verificar sus dos réplicas de BA15, la
codificación de Whisper, los tokens, el informe anterior y los recorridos
de ida y vuelta. De las 1.152 ondas, 192 son pedidos y 960 controles.
Cada uno de los tres brazos conserva sus publicaciones y todas las
ausencias. Los brazos comparten fuentes. Este banco ya se conoce.

Sólo el audio entra al modelo CTC español de caracteres. Comprobar los
archivos de `initial_ctc.PINS["char"]` y su vocabulario de 41 símbolos.
Ejecutar `rival_ctc_paths.infer` en CPU con dos hilos, una sesión por
orden. Requerir matrices finitas idénticas byte a byte al invertir las
entradas. Sellar las matrices y medir los costes de las dos pasadas.

## Reglas de comparación

Conservar el texto neutral inicial de Turbo salvo cuando una regla
seleccione el texto completo de WLA2. Sólo comparar frases de cuatro
palabras con nombre literal inicial, imperativo directo de iluminación
de Rival CTC y objeto «la luz» o «el escritorio». Usar plegado de Rival
CTC para la forma. Exigir que los tres decodificadores de WLA3 terminen,
que la primera lectura tenga palabras y que las cuatro carezcan de las
alertas de cita, corrección, pregunta o negación y de incompatibilidad de
sentido de Rival CTC. No reconstruir una salida palabra por palabra.

1. **Contraste**. Exigir la vista final de Rival CTC para WLA2 frente
   a la primera lectura. Incluir la ruta libre completa, la masa absoluta
   y las variantes rivales del protocolo. Sólo diagnóstico del coste
   de cambiar el nombre o el destino.
2. **Ancla**. Además, exigir el mismo nombre, número de palabras,
   artículo y destino en la primera lectura, y el mismo texto plegado
   en ambos adaptadores. Rechazar toda mención de pago o verbo de signo
   contrario, incluso homófonos de WLA3, en ambas lecturas neutrales.
   Descartar también una primera lectura con varias cláusulas o nombres.
   Ésta es la única alternativa principal.

Las decisiones no reciben referencias, casos, estados de cobertura ni
etiquetas. Las alertas y las hipótesis son medidas de transcripción.
Ni un resultado perfecto confiere permiso para realizar una acción.

## Descarte y trazabilidad

Aplicar a cada alternativa los vetos de WLA3 en todos los brazos. Añadir
veto por cambiar cualquier entrega parcial o sin solapamiento y por
cambiar una lectura de pago. Informar la cobertura del filtro por etapa,
el WER, aciertos, pérdidas, riesgo léxico, negativos, señales sin publicar,
texto exacto en apagados y resultados sobre intervalos íntegros. Exigir
ganancias netas tanto en pedidos como en apagados literales entregados e
íntegros. Toda divergencia entre sentidos impide declarar una mejora.
Verificar el informe reconstruyéndolo desde los insumos sellados. No usar
audio de la casa. No hay puerta de promoción, ejecución ni modificación
de los umbrales de Nexa.
