# SS98 · Efecto de separar la mezcla en la detección de Nexa

## Protocolo del 20 de diciembre de 2026 UTC

Hipótesis exploratoria a raíz de FT96. El brazo ordinario de BA1
entregó 1 de 30 pedidos con superposición y 30 de 30 con pausa. No
hay evidencia de que sustituir la señal por una de las fuentes recupere
el nombre sin eliminar otra voz o una cancelación. No se habilita la
ejecución ni se propone identificar a quién pertenece una fuente.

Congelar antes de puntuar las transformaciones. En BA1 ya se conocen
las medidas del original. El piloto de interfaz de Asteroid en Linux
usó un seno y los primeros WAV de superposición y cercanía de holdout
sin transcribir ni puntuar. Se observó ganancia arbitraria, polaridad
invertida y permutación de fuentes. VD86 sigue en síntesis.

## Material y método

Usar las posiciones originales de BA1 (1.204) y VD86 (1.536)
autenticadas por FT97-V, con huecos y controles. Separar los bancos y
las particiones. Ninguna grabación de la casa interviene. Ondas mono
S16 a 16 kHz en CPU. Conservar cada índice aunque coincida el audio.
La entrada del separador es sólo la onda. Las marcas de palabra y la
etiqueta no se suministran al modelo ni al selector de fuente.

* El brazo principal es [ConvTasNet Libri2Mix sepnoisy de Joris
  Cosentino](https://huggingface.co/JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k/tree/98b76c842d1fae9868f74b331b298a92eee3c12e).
  La clave local es `noisy`.
* Son diagnósticos [Libri2Mix sepclean](https://huggingface.co/JorisCos/ConvTasNet_Libri2Mix_sepclean_16k/tree/e1ef95ab7a037950f3a606b9a56760cf94701d3d)
  y [Libri1Mix enhsingle](https://huggingface.co/JorisCos/ConvTasNet_Libri1Mix_enhsingle_16k/tree/bb8a876bc157b5cf3c405994accb798c49146016)
  del mismo autor, `clean` y `enhance`.
* Las fichas de los tres recursos indican CC BY-SA 4.0 y entrenamiento
  a 16 kHz. Los dos primeros archivos tienen pesos distintos, pero
  ambos contienen `sample_rate=8000` y `task=sep_clean`. No dar por
  resuelta esa discrepancia ni atribuir diferencias causales a la
  etiqueta de entrenamiento. Verificar la inferencia frente a
  [Asteroid 0.4.0](https://pypi.org/project/asteroid/0.4.0/) y
  [asteroid-filterbanks 0.4.0](https://pypi.org/project/asteroid-filterbanks/0.4.0/)
  en los mismos tensores, sin remuestreo. Conservar las huellas, sin
  distribuir ni el peso original ni una versión modificada.
* Para cada salida calcular el valor absoluto de la similitud coseno
  con la mezcla completa en FP64. Elegir sólo el máximo, en empate
  el menor índice. Si la mezcla tiene energía cero, no hay salida
  con energía o el máximo es menor que 0,65, conservar la mezcla.
  Esto también ocurre cuando el segundo mejor queda a menos de 0,05
  del máximo. No aislar una fuente de dos de peso similar.
* Proyectar la mezcla sobre esa única salida multiplicándola por
  su producto escalar con la mezcla dividido por su energía. Limitar el
  pico absoluto del bloque a 0,95 con ganancia común que sólo puede
  atenuar. Redondear al entero S16 más cercano con empate al par.
  La reserva de la mezcla sin tocar es bit a bit. Un dato no finito, una
  mutación, un lote o longitud incorrectos o una salida inconsistente
  invalidan el ensayo. Contar los retornos sin modificar aparte.
* Generar cada vista dos veces, en orden opuesto y sin recurrir a
  la salida anterior. Requerir los mismos WAV y decisiones. Usar el
  detector ordinario con el mismo umbral, prioridad y controles.
  Exigir identidad del recorrido nativo de referencia por onda,
  salvo tiempos, antes de interpretar la comparación.

## Lectura

Medida primaria por banco en superposición, diferencia pareada de
pedidos con **primer** clip que abarca las marcas completas frente a
la entrada ordinaria. Separar ganados y perdidos. Mostrar además
activaciones primarias, secundarias, publicación, cortes, continuación,
ambigüedad, duplicados, apagado local y controles. Las marcas siguen
en el tiempo original. Una ventana podría abarcar las marcas aun cuando
la red haya eliminado la orden. Nada de esto equivale a que el
transcriptor oyera la frase o se conservaran negaciones, el nombre o
el verbo. Cualquier aumento de exposición en controles o pérdida
individual impide recomendar una sustitución. Los dos órdenes miden
repetibilidad y no duplican el tamaño de muestra.

La normalización global y las convoluciones con contexto futuro miran
la onda completa, incluidos los silencios. Es un ensayo sin conexión.
El tiempo de transformación, carga, uso de CPU y memoria se registra
aparte. No estimar latencia de respuesta real desde estos datos ni
elegir la fuente conociendo el resultado. Ningún audio de entrada o
salida va a Git.
