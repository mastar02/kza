# WK233-T · Dinámica de la invocación en el prefijo sintético

Protocolo experimental del 22 de diciembre de 2026 UTC, anterior al ajuste.
[SC2](ADAPT_NAME.md) promedió intervalos superpuestos. Su unión con P12
sumó tres detecciones oportunas en ajuste y ninguna en las dos transferencias
([resultados](../../docs/research/2026-12-15-nexa-laboratorio-de-voz.md#L2796-L2809)).
La hipótesis es que el orden de los cambios acústicos al comienzo diferencia
mejor dos nombres parecidos con idéntica continuación. Se fija una sola
receta, sin elegir capas, ventanas o cortes a partir de la evaluación.

## Entrada e hipótesis fija

Usar únicamente las 1.548 filas de [SC2](ADAPT_WINDOW.md) de
`adapt_window.training`, PCM de ajuste con SHA-256
`f6dc75289da087d089b5ca320749417502913c0288f74cb10d7530a58f57b112`.
El lanzador comprueba procedencia, orden y correspondencia de las matrices
con el audio. Exigir la grilla canónica por voz, enunciado y perfil, las
activaciones float32 finitas de forma 1.548 × 3 × 20 × 512 y la máscara
booleana. Una ventana ausente se representa con ceros y sigue en todos los
denominadores generales. El ancla ocupa el índice 5. Las capas internas
pueden ver los veinte pasos. La decisión sigue esperando los quince cuadros
desde el ancla inclusive (1,20 s de señal), más inferencia.

Para las capas congeladas 7 y 12 del CTC español, por separado, convertir
a float64 y normalizar cada vector por su norma L2 con piso 1e−12. Llamar
`u[t]` al resultado. Usar índices desde cero y rangos semiabiertos.

1. Restar al promedio de `u[4:10]` el de `u[2:4]` como contraste con el
   contexto inmediato. Normalizar el vector con el mismo piso.
2. Conservar en orden las nueve diferencias con signo `u[t] − u[t−1]`,
   para t de 4 a 12. Ponderar las seis primeras por 1 y las tres últimas
   por 0,5 para reducir el peso de la continuación. Normalizar juntas
   las nueve diferencias, preservando su intensidad relativa.
3. Concatenar contraste y diferencias por capa, en el orden indicado, y
   dividir por 2. Hay 10.240 coordenadas. No se aprende ninguna
   transformación estadística entre ventanas.

## Contraste y exclusiones

Optimizar una cresta lineal con intercepto libre, objetivo +1 en `initial`
y −1 en los cuatro controles. Conservar los pesos de SC2, mitad de la
masa para positivos y mitad para `rival`, `isolated`, `mention` y `ambient`
en proporción 3, 1, 1, 1. Exigir los cinco roles válidos en cada ajuste.
En los N ejemplos válidos del ajuste, sumar al error cuadrático ponderado
y a la penalización `0,1 × ||w||²` el término

```
N / (4 M) × Σ (2 − (x_inicial − x_rival) · w)²
```

Los M pares completos se identifican por voz, `inventory().pair`
(continuación y puntuación) y perfil, con un máximo de 576. Exigir M > 0.
Los miembros válidos de pares incompletos conservan el término individual.
La escala iguala los errores de ambos objetivos en el predictor nulo.
Resolver el sistema dual con los bloques de dos elementos de la ponderación.
No pasar identidad, anotaciones, reloj, texto ni pareja al predictor.

Reutilizar los doce pliegues externos y seis internos de cada uno de
[SC2-M](ADAPT_NAME.md). Excluir a la vez voz y grupo de plantilla. Cada
prueba externa de 129 señales sólo usa las 774 de ajuste permitidas para
pesos y corte. Cada margen interno sale de entrenar en las 258 permitidas.
Redondear a diez decimales antes de restar el corte. Para cada voz y rol
negativo presente, tomar entre n puntajes válidos el de índice `n // 100`
en orden descendente. Usar el máximo de esos límites como en SC2.
Un empate no cruza. Calibrar el ajuste final con los 1.548 puntajes externos
fuera de pliegue y reajustar en todas las filas válidas. El diagnóstico
anidado, la calibración y el ajuste final se informan por separado.

## Salida y límites

`fit(features, valid, tracks)` devuelve modelo e informe agregado. Conservar
sólo coeficientes, intercepto y corte. `predict(features, valid)` devuelve
márgenes float64 finitos, positivos para un cruce y −1 si falta la ventana.
La huella vincula receta y parámetros. Exigir réplica del ajuste y estabilidad
al invertir el recorrido. No abrir reservas durante el ajuste. HF2 y la
primera reserva ya se midieron. Comparar externamente altas y bajas por onda,
controles, apagados y latencia según SC2. No recomendar avance si se pierde
una detección o se agrega una falsa, si no mejoran apagados o si la ventaja
sólo aparece en voces conocidas. Ningún cruce mide intención ni otorga
autoridad. Una negación tras el nombre también empieza con una invocación.
