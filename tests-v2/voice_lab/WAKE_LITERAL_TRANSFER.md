# WN9 · Comprobar una fórmula completa sin generar palabras

Propuesta del 17 de diciembre de 2026 UTC, anterior a la prueba. En la
primera lectura de [WN7](WAKE_JOURNEY.md) el clasificador dio el sentido
correcto en los seis apagados locales literales, pero asignó un sentido
también a 39 de 982 controles y a siete pedidos de otro tipo. No basta
para autorizar un encendido o un apagado. Probar si exigir evidencia de
**toda** una fórmula de iluminación, con artículo y destino, evita esas
confusiones y conserva alguna recuperación. Es una hipótesis restringida,
complementaria de la comprensión abierta. No se impone un guion a la casa.

## Prueba fijada

Usar las dos pasadas en CPU del reconocedor español de caracteres de
[WN6](WAKE_POSTERIOR.md) sobre la población de transferencia y la
guarda de [WN8](WAKE_ENCODER.md). Revalidar el inventario y sus huellas
en cada paso, incluido el SHA-256 del manifiesto de transferencia
`c95780db5958fd7a3b5ef4c46d9e4246c7d09578a5db4cdbc332dd485a7553a0`.
No generar otras ventanas, saltarse las ausencias ni abrir la reserva
ciega. Conservar dos extracciones CPU en sentidos opuestos y requerir
igualdad canónica de las 2.567 matrices float32, además de todos sus
vínculos de banco, posición y PCM. Separar esos tiempos del coste adicional
del verificador y registrar máximos residentes y versiones. Todos los
datos son sintéticos. No hay medición ni publicación en servicios reales.

1. Aplicar [WN9-L](WAKE_LITERAL.md) a cada una de las ventanas. Orden de
   las cuatro masas absolutas sobre todos los caminos de CTC, incluyendo
   los que no terminan en una frase aceptada en el denominador. Primero
   encendido y apagado de luz local, luego encendido y apagado de escritorio.
   No considerar una frase que sólo sea prefijo o sufijo de lo reconocido.
   No repartir el resto de la masa entre los cuatro destinos.
2. Regla principal, exigir una masa de al menos 0,01 y estrictamente
   mayor que cuatro veces la suma de las otras tres. En los demás casos
   abstenerse. Informar también los pisos 0,000001, 0,0001 y 0,1 sin
   elegir conforme al resultado. En una regla adicional exigir además
   el mismo sentido de WN6 con su umbral inalterado de 0,99. Los dos
   métodos comparten entrada y modelo de caracteres. No atribuir
   independencia ni interpretar las masas como confianza calibrada.
3. Recalcular el acuerdo con las dos copias de WN6. Exigir equivalencia
   del resumen de decisiones con los recibos de WN6 y WN7 y la huella de las
   dos representaciones. Repetir todas las predicciones, con orden inverso,
   sin usar el primer resultado como entrada. Sellar los cuatro valores
   por ventana con su identidad y la decisión del clasificador.
4. Comparar exactamente las mismas ondas. En BA15 hay 1.152 con 128
   objetivos de sentido. Sólo los pedidos con índices 0, 4, 6, 7 están
   dentro de la gramática (64). El encendido local corresponde al 4, el
   apagado local al 0, el encendido del grupo al 7 y su apagado al 6.
   En WN4-V2 hay 384, con 32 objetivos y ninguno literal. En FJ1 hay
   1.204, con 110 objetivos de sentido. Son literales únicamente las
   referencias F01 a F05 (30). F01 y F02 controlan la luz, F03, F04
   y F05 el escritorio, F02 y F04 apagan. El resto conserva su etiqueta
   como en WN7. Conservar separados los 982 controles de los otros 112
   pedidos y desglosar los apagados locales literales y las coberturas.
5. Informar abstenciones, pérdidas de sentido, nuevas propuestas,
   inversiones, confusión entre luz y escritorio, propuestas en pedidos
   fuera de gramática y controles, coincidencias y divergencias con WN6.
   Una propuesta fuera de gramática sigue siendo tal aunque coincidan
   sentido y objetivo de una variante. Distinguirla de una inversión de
   verbo y de proponer actuar ante una retractación. Mostrar los fallos
   de cobertura aunque en la ventana parezca haber palabras suficientes.
   No estimar acciones ni ejecución a partir de estos resultados.

## Límites

Descartar como verificador literal si falla la repetición o el cotejo de
referencias, si aparece alguna propuesta en una entrada fuera de gramática
o incompleta, cualquier objeto o sentido erróneo, o si no se comprueba
ningún apagado literal de la luz en BA15 o en FJ1. Informar pérdidas
individuales contra WN6 sin compensarlas por otras ganancias. No sustituye
al intérprete, no asigna habitación y no decide por aproximación que un
relato, cita, pregunta o cancelación sea una orden. Los bancos son conocidos
y hay sintetizadores comunes. Aun sin fallos el ensayo no autoriza acciones
ni despliegue. No se conservan transcripciones ni matrices de voz humana.
