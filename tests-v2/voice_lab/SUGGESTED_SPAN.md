# HV344 · Coincidencias con la pista de vocabulario

Esta es una auditoría retrospectiva de los ocho cruces de [FA1](FACTOR_READS.md).
Se comprueba si la presencia de fragmentos de la propia pista sirve para
identificar lecturas dudosas. La pregunta surgió después de conocer FA1.
Aunque se mantengan sus particiones y se use la misma versión de las
lecturas, ninguna de ellas vuelve a ser una reserva independiente.

## Lecturas y contraste

Mantener fija la frase sugerida de trece términos de `recognize.HINTS`.
Comparar cada recorte consigo mismo. Dentro de cada pareja de celdas sólo
cambia el bit inferior, que incluye o excluye esa frase. Presentar cada
combinación de relleno y VAD por separado. Repetir las cuentas antes y
después del control de calidad histórico. Conservar el primer recorte por
onda y los totales de recortes como denominadores distintos. Contar las
ondas sin entrega en la cobertura y exigir los tres grupos completos,
1.204 ondas y 1.230 recortes con ocho lecturas cada uno.

Además de los grupos de FA1, mostrar el subconjunto literal de apagados
locales. No inferir una correspondencia de índices con FJ1. Medir secuencias
de al menos 3, 5, 9 y 13 términos contiguos en el mismo orden, igualdad
total y una señal de concentración. Esta última exige al menos cinco
términos distintos de la pista y que representen al menos cuatro quintos
del vocabulario distinto observado. Distinguir nombre en cualquier posición
del nombre al inicio. La mención conjunta del nombre, un verbo de apagado
y luz o luces tampoco acredita una instrucción. En las señales de
coincidencia se usa NFD, minúsculas, sin acento agudo y los bloques
`[a-z0-9]+`. Conservar intacta la evaluación léxica original de FA1.

## Criterio de descarte

Medir por cada indicador cuántos aciertos literales suprimiría, cuántos
controles dejarían de mostrar exposición léxica en el primer recorte y
cuántos seguirían expuestos al incluir los recortes posteriores. Un control
con exposición residual basta para descartar la señal como defensa
suficiente. Informar también ganancias y pérdidas por pareja. Los recuentos
no identifican el origen de una palabra aislada. Ningún cambio en el
vocabulario de producción ni autorización doméstica depende de esta tabla.

## Reproducción

Verificar el informe original desde el checkout FA1 registrado. Desde el
checkout limpio del nuevo análisis usar `python -B -m suggested_audit RAIZ`
en el mismo entorno local sin GPU, con `tests-v2/voice_lab` en
`PYTHONPATH`. La lectura usa los archivos sintéticos privados ya calculados,
reconstruye las entradas y compara los resúmenes históricos antes de
publicar. La salida se crea una sola vez en `RAIZ/hv344-synthetic.json`.
Agregar `--verify SHA256` para reconstruirla y comprobarla byte a byte.
