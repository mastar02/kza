# OF10 · ¿Cambia el reconocimiento si el sintetizador dedica más tiempo al verbo?

Protocolo del 16 de diciembre de 2026 previo a la intervención.
[OF9-A](FOLLOWUP_DURATION.md) observó 8, 12 y 20 cuadros del sintetizador
entre la segunda y la última vocal de «apagá» en la frase con nombre y coma.
Los cuatro lectores acertaron juntos solo en la tercera voz. Difieren voz,
acento, duración y posiblemente timbre. El contraste es exploratorio y solo
sirve para conocer el generador. No corregir etiquetas de la referencia.

## Comparación emparejada

Usar las doce frases originales del banco de ajuste de OF8-P. Mantener los
tokens de entrada, voces, escalas, semilla, mezcla, nivel y ruido de fondo.
Generar cuatro señales por combinación de frase y voz mediante una copia en
memoria de cada grafo. La intervención suma cuadros a la duración después
de redondear, antes de construir la alineación. El paso es de 256 muestras
a 22.050 Hz. Los ocho cuadros suman 92,88 ms antes de remuestreo y recorte.

| Brazo | Últimos cuatro símbolos del verbo y sus separadores | Últimos cuatro símbolos de «luz» y sus separadores |
| --- | --- | --- |
| original | Sin cambio | Sin cambio |
| verb | Un cuadro por identificador | Sin cambio |
| lamp | Sin cambio | Un cuadro por identificador |
| both | Un cuadro por identificador | Un cuadro por identificador |

Se incluye la marca de acento si aparece entre los últimos cuatro símbolos.
«No» se deja intacto en la orden negada. Las duraciones aplicadas deben
coincidir con las de OF9-A más los incrementos fijados. Las doce referencias
deben coincidir con OF8-P hasta los bytes del WAV. Exigir el mismo
desplazamiento teórico para ambas intervenciones simples. Piper puede
modificar timbre, envolvente y pausas al cambiar la alineación y normalizar
cada resultado. Medir la longitud final por separado.

## Lectura y criterio

Aplicar los mismos cuatro lectores de [OF8-R](FOLLOWUP_PRONUNCIATION.md)
incluyendo el segundo paso de Turbo con 320 ms a la derecha. Mantener
los mismos márgenes inicial y final sobre cada cuerpo generado. Verificar
orden directo e inverso. Identificar deriva y exigir los mismos fonemas
de entrada en los cuatro brazos. Separar las cuatro frases, las tres voces
y las pérdidas individuales. No hay activación acústica, rúter ni casa.

La hipótesis primaria es que en las dos voces con el apagado nombrado
fallido, los cuatro lectores sin relleno acierten el texto completo con
`verb` y no con `lamp`. Informar 8 comparaciones separadas y exigir las
ocho para sostenerla. Mantener visible la tercera voz y contar pérdidas de
negación, del nombre, del sentido y de texto exacto para todos los brazos.
Los lectores comparten entradas. No tratarlos como hablantes independientes.

Los datos son sintéticos de ajuste. Prohibido modificar modelos instalados,
usar conversaciones, cambiar la vía en vivo o agregar el término buscado
al reconocedor. Solo se consultan los modelos locales con huellas fijas.
Se escribe un banco externo nuevo con sus informes reproducibles. Cada
invocación debe fallar ante entradas distintas o verificaciones incompletas.
