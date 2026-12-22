# WT277 · Coincidencia de propuestas locales en el primer recorte

## Pregunta congelada el 22 de diciembre de 2026 UTC

En un pedido de luz sin destino explícito, ¿cuántas veces dos lecturas
conservan el sentido entre sí y frente al guion? Medir qué perderíamos
si exigiéramos acuerdo con Turbo y qué quedaría al exigir en su lugar
un lector de otra familia. Comprobar aparte las omisiones del nombre.
Una cita, un rival o una negación pueden perderse en más de un motor.
No se considera que el acuerdo sea una prueba de invocación.

Esta prueba sólo cuenta propuestas de un simulador sin dispositivos. Se
mantiene el veto de FT58 incluso cuando todas las lecturas coinciden.
No hay autorización, escucha en vivo, reconocimiento adicional, llamada
a la casa ni medición de una ejecución física. No interviene audio privado.

## Identidad de cada entrada

Reproducir los informes de [WT102](CT2_TRANSFER.md) desde el lector
`d11eea34dd5334bccfee16bcf56c516b2b338f49` con el ejecutable FT58-I2
`3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed`.
Requerir inventario FT97, exportación, seis cintas, sus comprobantes y las
mismas garantías de lectura antes y después que [CS166](CT2_RESCUE.md).
No promediar el ida y vuelta. Sólo interesa `native`, la primera entrega,
sin atribuirle fin verificado ni extrapolar a otra versión del servicio.

- VD54 usa los 240 lugares originales, incluido todo fallo de síntesis,
  con informe WT102 `33755bc7517d026ed1077874c07d056311bb25fab6fb754aa542ce59bf3b8bae`.
  Vincular las dos pasadas FT56 como en [CR187](CROSS_READER.md).
- BA1 usa las 1.204 posiciones y el sello externo del informe WT102.
  Confirmar cada caso y los bytes de la entrega anterior FT59. Cuando
  falte uno de los dos cortes o difiera su comienzo, fin o identidad,
  no imputar lecturas de otro intervalo. Si se reutiliza la misma clave
  en varias posiciones, exigir identidad en todas para que tenga voto.
  Contar la pérdida de cobertura y documentar los sellos del lector.
- Contrastar CT2 base y WLA2 en cada sentido con los mismos cinco
  lectores por separado, RNN-T, CTC español, Q17, Nano y Cohere. Los dos
  primeros comparten representaciones en WK232. WLA2 es una adaptación
  de Turbo. No sumar votos ni elegir el mejor modelo según el ejemplo.

## Máscaras fijas, sin información del guion

Cada máscara devuelve encender luz local, apagarla o abstenerse.
En todos los casos se exige una sola frase imperativa local con objeto
luz, con o sin artículo, nombre inicial y cortesía opcional. Excluir
negaciones, interrogaciones, menciones, citas, cláusulas adicionales y
destinos o ajustes. Verificar la forma antes de normalizar palabras.
Exigir una propuesta tipada y aceptada por el oráculo inerte, con veto,
marca de nombre coherente y el contexto fijo de escritorio sin destino
explícito. El caso sin nombre admitido como evidencia se detalla abajo.
No se consultan la verdad, la cobertura, el reloj ni la otra pasada.

| Columna | Condición |
| --- | --- |
| base | Sólo la lectura de Turbo CT2 |
| adapted | Sólo la lectura de WLA2 |
| joint | Ambas, con propuestas idénticas en todos los campos tipados |
| peer | WLA2 y el revisor completo con el mismo requisito de igualdad |
| bridge | Se cumple peer y además joint o la excepción estricta de nombre |

Para la excepción, Turbo debe haber omitido sólo el nombre y su
separador. El resto de los tokens normalizados debe ser idéntico al de
WLA2 y constituir por sí solo el imperativo. El recibo de Turbo debe
conservar la misma propuesta con el nombre ausente. Vacío, sin lectura
o truncado no corroboran. Las discrepancias de signo nunca se compensan.
El lector se estudia sólo como corroboración. La pérdida de actividad
o el recorte posterior no se presumen seguros.

## Resultado y veto

Marcar un acierto estable únicamente si en ambos sentidos están la orden
íntegra y la propuesta del signo correcto en F01 o F02. BA1 requiere
también la coincidencia tipada estricta con el destino. VD54 no comprueba
habitación. Contar por separado propuesta en cualquier otro pedido, signo
o destino incorrecto, cobertura parcial y controles con propuesta en
cualquier sentido. Desglosar ausencias, discrepancia entre sentidos,
cambios individuales frente a la base y riesgos de ambas lecturas.
Las columnas de un mismo audio son observaciones dependientes.

Separar las posiciones de ajuste o diseño de las de reserva o evaluación
y conservar los controles propios. Informar F02 literal y variantes.
Mostrar también el grupo sin coincidencia conocida de texto, onda ni
recorte con los conjuntos de ajuste de WLA2. No hay independencia de
generadores, voces ni exploración previa. El literal de BA1 procede de
ajuste. No elegir una receta nueva en las reservas.

Descartar una alternativa si aparece una propuesta de riesgo en cualquier
posición, existe deriva de decisión, se pierde un acierto de la base o no
hay ganancia de apagado local estable en la reserva. Un banco sin soporte
suficiente no ofrece evidencia para promoverla. Incluso sin estos motivos
de descarte, esta prueba nunca habilita una acción. Conservar sólo
agregados y huellas. Reconstruir todo al verificar un sello existente.
