# FT67. Estabilidad fonética de la primera llamada

## Pregunta

De los 222 pedidos de BA1, 90 carecían de activación en FJ2. En la
primera isla de la segmentación independiente de FT57-B, Turbo y Nano
todavía transcribieron exactamente 45 y 47 de esos 90. Se evalúa si el
clasificador fonético del nombre conserva la señal al mover los bordes
del recorte. Es una prueba de transferencia sobre ondas sintéticas
observadas anteriormente. No agrega ejemplos independientes ni prueba
que el interlocutor se dirija al asistente.

## Diseño previo a la inferencia

Se reutiliza la regla seleccionada en `p12_increment_inputs.RULE` y el
modelo IPA de `ctc_crops` sin entrenamiento adicional. No se ejecuta
P12. Se conserva el primer intervalo de voz con la pausa de 14 cuadros
de 80 ms. Para una misma isla se toman 3 o 6 cuadros de margen previo y
2 o 4 posteriores. Los cortes proceden de la señal existente. Una vista
sin cierre, fragmentaria o incompleta no sirve para elegir una máscara.
Se miden los recortes observables incluso en esos casos.

La reconstrucción de las 1.204 posiciones con `delivery_edges.load`
en `900a32b6` produjo dos veces el mismo índice sobre 4.459 señales
distintas. Son 203.471.360 muestras. La huella incluye el orden de los
casos, los cuatro bordes, la referencia original y el SHA-256 de cada
entrada F32 y de su conversión exacta a S16. El índice se vuelve a
comprobar tras la inferencia y al reconstruir el informe.

- `single` exige cierre del primer y único intervalo y las cuatro vistas
  completas. Nunca usa la marca ideal de voz para seleccionar.
- `default` agrega un voto positivo en la vista 6/4.
- `long` exige además el voto en 6/2. Es la comparación principal.
- `all` agrega los dos comienzos cortos como diagnóstico.

Cada voto exige acuerdo positivo en ida y vuelta, cada una con una carga
independiente y el mismo calentamiento. Se comparan el posterior y la
decisión, el coste en CPU y la latencia por señal. Las diferencias
entre bordes se estiman sobre pares comparables. Se separan los 982
controles de los pedidos y los casos sin detección de los que sí se
detectaron en FJ2. Un control con llamada acústica puede corresponder
a una anulación o una frase incidental. Pasar este filtro no demuestra
intención, silencio, destino ni permiso para ejecutar.

## Repetición

Usar un checkout limpio en el entorno local del laboratorio con sus
activos de BA1, FJ2, FT57-B, FT63 y el modelo de BA3-R. No se usa
GPU ni se abre un servicio doméstico. En Linux, con el laboratorio en
`PYTHONPATH` y la raíz externa privada en `L`, ejecutar lo siguiente.

```sh
python -BsuP -m delivery_ipa "$L" --preflight
pin=$(python -BsuP -m delivery_ipa "$L")
python -BsuP -m delivery_ipa "$L" --verify "$pin"
```

Conservar el sello externamente. La verificación reconstruye los
indicadores desde ambas lecturas sin volver a ejecutar el modelo.
Los indicadores se descartan si varían los datos o el ejecutor.
Cualquier cambio en controles o regresión individual debe investigarse
antes de considerar un cambio de la escucha en vivo.
