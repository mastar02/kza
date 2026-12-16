# Un eco y dos fuentes con el mismo resumen

Contraejemplo sintético independiente para el límite de
[PRODUCER_PROGRESS](PRODUCER_PROGRESS.md). El control original
`indistinguishable` repite una entrada. Este ensayo construye dos entradas
físicas distintas y compara los mensajes completos que resultan de ellas.
No altera la corrida original ni pretende reproducir sus tiempos.

## Construcción

Cada paso dura 1 ms simulado. Se repiten ocho veces dos secuencias de
signos, `++++----` y `++--++--`. Una envolvente común vale 7 durante los
primeros 32 pasos y 1 durante los otros 32. Las secuencias tienen
producto interno cero aun con esta envolvente. Son linealmente
independientes. Su valor absoluto coincide paso por paso y, por lo tanto,
la suma de cuadrados coincide **en cualquier ventana** a igual escala.
El RMS de la envolvente es exactamente 5.

* En la primera escena sólo emite la sala 0, desde el paso 16, a escala
  100. En las salas 1, 2 y 3 se recibe una copia con retardo de 16, 24 y
  32 pasos y amplitud relativa del 40 %, 26 % y 15 %, respectivamente.
* En la segunda se elimina el camino de 0 a 1. Una segunda fuente en 1
  emite la otra secuencia desde el paso 32, a escala 40. No tiene caminos
  a otros canales. Los demás caminos de la primera fuente se conservan.

La prueba verifica la proporcionalidad de la copia, la ortogonalidad
de la fuente local una vez alineada y la diferencia de las trazas sin
mirar etiquetas. La sala 1 sólo contiene una fuente local en la segunda
escena. La alineación se usa exclusivamente para comprobar la construcción.

## Proyección y resultado

El proyector sólo recibe las cuatro trazas. Calcula los bordes no nulos,
el RMS total dividido por 5, el pico absoluto y el RMS de los últimos
ocho pasos. Emisión y entrega coinciden. Se fija una confianza externa de
74 en todos los cierres. Se usa el actor de `producer_progress_model.py`
con presupuesto de 80 ms y avance común hasta 145 ms.

Los niveles son 100, 40, 26 y 15 en ambas escenas. Los doce mensajes
coinciden exactamente. Su SHA256 con las generaciones es
`262fd3131d36c29ee4a9f3d7e6397f9b9363cf10609092a8bf314af7f36a7365`.
En ambas el actor de avance selecciona el canal 0 como claro y sin relevo
a los 145 ms simulados. Por tanto, esa claridad no identifica si la sala 1
también aportó una fuente local. Para este par, ninguna regla que reciba
sólo esos mensajes puede recuperar los dos conjuntos correctos de orígenes.

Como controles, subir la escala de la segunda fuente a 200 cambia el
ganador a 1. Retrasarla un paso cambia los mensajes sin cambiar el ganador.
Mover su inicio al final de la fuente 0 mantiene la energía y da abstención
por falta de intersección estricta. Se comprueba también la igualdad de
las decisiones entre escenas con la política de temporizador.

```sh
python -B tests-v2/voice_lab/summary_collision.py
python -B -m pytest -q tests-v2/voice_lab/test_summary_collision.py
```

Son señales abstractas y caminos ideales. La independencia es algebraica.
Se supone que ambos canales llegaron a ser candidatos con la misma
confianza. Ningún detector, micrófono ni reconocedor generó esas marcas.
El ejemplo no estima la frecuencia de colisiones en la casa, la
comprensión de órdenes simultáneas ni la seguridad de una acción.
