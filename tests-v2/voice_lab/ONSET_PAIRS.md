# OF2 · Verificar qué cambia al conservar el inicio de la voz

## Alcance

Ensayo propuesto el 16 de diciembre de 2026. Sólo usa las señales
sintéticas de [EA13](ENDPOINT_READS.md). Se observó en EA3 que el inicio
anotado de una frase de brillo quedaba 152 muestras antes del recorte.
OF1B intenta conservar un bloque de 80 ms en la primaria, cuando no
implica reabrir una intervención previa. La modificación se contrasta
con el brazo B para las dos configuraciones. No se usa para autorizar
una acción ni se conectan dispositivos.

Se congela la comparación antes de decodificar OF1B. La igualdad se
exige en la onda, el detector, la traza de cada cuadro, la cantidad y
el orden de las entregas, la decisión sobre el final y los campos de
cada entrega, salvo tiempos de cómputo. Una diferencia de inicio sólo
es válida si agrega exactamente 1.280 muestras a la izquierda en una
publicación primaria sin verificador. Cualquier otro cambio invalida
la comparación. La rama de laboratorio se identifica en la entrada,
junto con el inventario completo y las huellas del código. Esta prueba
no mide atribución de sala, saturación o el coste de captura en vivo.

## Lecturas

Reconstruir primero las seis columnas de la referencia firmada. Para un
mismo identificador, WAV, comienzo y final, conservar las dos lecturas,
incluidos tiempos y puntuaciones. Volver a consultar Turbo sólo para los
intervalos nuevos. Cada intervalo se lee una vez sin cambios y una vez
con el mismo silencio antepuesto de EA13. Se comparten esos resultados
entre brazos cuando el intervalo coincide. Reconstruir el lote completo
y cotejar de nuevo los bytes de entrada y de salida. Los contadores de
trabajo y telemetría de la ficha miden sólo las nuevas lecturas. En la
validación no se carga el motor. Una copia ya existente se rechaza
salvo verificación con un sello externo.

    python -B onset_pairs.py ROOT ROOT/of2-prueba-ea3 --bank ea3 \
      --capture rc40of1b1 COMMIT PIN
    python -B onset_pairs.py ROOT ROOT/of2-prueba-ea3 --bank ea3 \
      --capture rc40of1b1 COMMIT PIN --seal SHA256

Para ajuste, distractores y primera reserva se indica respectivamente
`tune`, `guard` y `holdout`, con el mismo lote de captura para los tres.
El contraste debe incluir las tres propuestas de la casa simulada, los
controles, los pedidos perdidos y los recuperados, separados por banco.
Conservar el mismo Brain y las mismas condiciones en ambos brazos.
Descartar ante un efecto nuevo sin autorización, un duplicado o una
pérdida de un acierto sin resolver. Una mejora del recorte no demuestra
una mejora de interpretación.
