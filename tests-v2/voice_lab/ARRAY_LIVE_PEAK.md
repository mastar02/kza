# AR429 · Qué grabación se publica cuando sólo una sala conoce su nivel final

Propuesta del 22 de diciembre de 2026. Sólo laboratorio de ondas
sintéticas. No permite decidir la habitación, abrir un seguimiento,
invocar una acción ni modificar el comportamiento del servicio instalado.

## Pregunta previa

En la primera pasada de [AR413](ARRAY_CLOCK.md), posición 12, los dos
primeros cierres están en el mismo cuadro. El resultado osciló entre
dos grabaciones ambiguas. Las marcas son anteriores al arbitraje. El
control AR426 reproduce un mecanismo suficiente al invertir sólo dos
cierres separados por 200 microsegundos. La sala que cierra ya conoce
el RMS del intervalo completo, las demás sólo su pico en vivo. Un ruido
breve en el prefijo puede aumentar mucho el primero.

Probar, mediante constructor explícito bajo `voice-lab`, una comparación
de picos en vivo en lugar de comparar el RMS final de una contra los picos
de las demás. Sólo en el desempate por nivel cuando hay constancia de al
menos dos rivales (peers > 1), ningún contendiente actual con voz sostenida
y no corresponde el criterio de voz. Conservar todas las demás pruebas
y las mediciones originales, incluidas RMS para la publicación, veto,
retención, grupo, reserva y deduplicación. No cambiar el resultado de
una entrega anterior. No usar nombre de sala, orden de entrada, identidad
de muestra, origen conocido ni reloj sintético para esta regla. No esperar
por señales futuras. Es una prueba de sensibilidad, no una justificación
para considerar confiable un pico débil.

## Comparación registrada

- Usar las mismas 1.392 posiciones de AR369, activación primaria,
  contexto previo y recibos. Son dos órdenes por combinación sin
  rotación. El primer foco son 12 y 13, voz de apagado con un impacto.
  Confirmar si la grabación del rol 0 sobrevive a los dos órdenes.
- Usar además las 11.200 posiciones de [AR231](ARRAY_RESERVE.md) si se
  reproduce el caso aislado. Cinco mezclas de 280 entradas, cuatro
  rotaciones por dos órdenes. Las salidas históricas ya son conocidas.
  Es una comparación de regresión, no una estimación ciega. No sumar
  rotaciones, órdenes, repeticiones o mezclas como personas distintas.
- Exigir identidad del plan, muestras y probabilidades cuadro a cuadro.
  Repetir control y candidata con el mismo binario y las mismas entradas.
  Comparar cada salida con la de su pareja. Distinguir elección del audio,
  certeza de origen, comienzo y longitud en muestras, recorte, recuperación,
  contadores, cesiones y rechazos, incluso si no hay publicación. Verificar
  SHA-256 de los intervalos contra los cuatro PCM. Nunca transferir una
  confirmación a una grabación distinta.
- Contabilizar además el cambio entre órdenes y entre rotaciones una vez
  por grupo. Medir ganancia y pérdida de grabaciones del rol fuente entre
  publicaciones únicas de pedidos, aparte de los controles. Vetar si
  pierde cualquier publicación anterior, añade una publicación o duplica,
  cambia una grabación clara, permite pasar de ambiguo a claro, añade una
  recuperación o corte, deteriora la conservación del intervalo, pierde la
  sala fuente en un pedido, aumenta la dependencia del orden, no mejora
  el foco o no se sostiene la ganancia fuera del foco. Un acierto aislado
  no permite promover la variante. Revisar de forma separada cualquier
  cambio en controles aunque siga ambiguo. Si hay resultados no
  deterministas, informarlos y no usar la corrida como respaldo.
- Mantener separados el reloj acelerado de estos bancos y el reloj real
  de AR413. Ninguno acredita sincronía de dispositivos ni mejora de
  transcripción, ejecución, destino o seguridad en la casa.

## Entradas históricas

| Banco | Plan | Trayectorias | Observado |
| --- | --- | --- | --- |
| AR369 | `6db8839a263cb5129d4a22030b079242b22ec763f285c2ddbfea46d812d07819` | `879554db199fe591253acec54ed2298336bc0fc943f9f53fd525cb2c39a70b5d` | `b5d9cff5ebac25b13f31ba36a4a5403e3c30be0325c5a91fd280b55a5d5e8cca` |
| AR231 | `7624cd82643cd2e2cc6bae3c2ed2d7e7cc767635b3d589b47a1cfc06e668ded3` | `6797def828da531736a0374f5d7a24df15ce4fdc536097734d2cce1bfd61640b` | `e7079835c90d70dade1c2fa067ebb6f502296acde08bb3fa68016e9ddf129222` |
