# WK340 · Aclaraciones y respuestas audibles a controles

Esta comparación es posterior al examen de WK334. Se observó que tres
aclaraciones F12 ya no coincidían literalmente con FJ1. Se contrasta la
política que ya estaba registrada para cada binario en PJ87 y VD54.
Conservar los puntajes publicados antes de este examen.

## Insumos

Usar únicamente los dos directorios originales de [WK334](LOST_DELIVERY.md).
El código y los índices se fijan en `delivery_lost_pair.py`. Reconstruir
los 16 lotes de cada directorio con sus 131 posiciones, sus lecturas y las
mismas entradas. Verificar los dos resúmenes originales completos, incluso
sus vetos, antes de reinterpretar los recibos. Cada lote conserva la huella
de entrada en las dos versiones. No ejecutar reconocedores ni el binario
de casa. Prohibido aceptar recibos de otro origen o recalibrar sobre ellos.

## Dos criterios de evaluación

Repetir FJ1 en ambas columnas. Presentar aparte la lectura por versión, FJ1
en 2.5.60 y PJ87 en 2.5.81. Lo único que puede cambiar en la segunda
lectura es el literal esperado de una aclaración sobre climatización o
escenas. Mantener todas las obligaciones sobre las acciones, la respuesta
hablada, el destino y las consultas, incluida la excepción sobre la hora.
Contar el cambio contra la misma columna FJ1, separado de cualquier cambio
de comportamiento entre versiones.

Medir por condición las salidas habladas sobre controles, el inicio de
síntesis y la finalización simulada, las admisiones y las consultas al
modelo. Contar cada posición una sola vez al reunir ambos sentidos. Mostrar
también su desacuerdo y separar cambios de literal de los cambios de ruta.
Que el simulador haya terminado la reproducción no comprueba que haya
sonado un parlante. Una abstención hablada sigue siendo una respuesta.

## Alcance

Conservar todos los vetos de WK314 y WK334. Las entradas suponen un evento
de activación y no miden captación, aciertos en la casa, seguridad por hora,
colisiones ni autorización de órdenes ambientales. Cualquier promoción
exigiría otras pruebas independientes. El nuevo resultado sólo contiene
huellas y agregados de simulación. El lector vuelve a construirlo con
`python -B -m delivery_lost_pair DIRECTORIO --verify SHA256` desde el mismo
checkout limpio de laboratorio. Omitir `--verify` sólo para publicarlo una
vez dentro del directorio privado de trabajo, fuera de Git.
