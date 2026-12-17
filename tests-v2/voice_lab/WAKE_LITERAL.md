# WN9-L · Masa CTC de mandatos literales

Protocolo previo a las pruebas, sobre el árbol 9225250a. Experimento local
con representaciones sintéticas, sin autorización de acciones.

## Hipótesis y alcance

Una frase íntegra de nombre, verbo y objeto podría dejar masa CTC suficiente
para verificar el sentido sin reconstruir letras ausentes. El contraste debe
incluir pagos, negaciones y retractaciones. Un camino con una palabra extra
no aporta masa. Una distribución incierta aún puede dar masa a otro camino
que omita esa palabra. La separación acústica se mide aparte y no se infiere
de la corrección matemática. Este módulo no lee bancos ni ajusta umbrales.

## Lenguaje y escala

La entrada de `wake_literal.masses(prob)` es el posterior de caracteres de WN6.
Se exige ndarray C contiguo f32 LE de 1 a 512 pasos por 41 columnas, valores
finitos en [0,1] y suma por fila en 1 ± 0,00002 como en
`wake_posterior_cache._prob`. Se divide cada fila por su suma completa en
f64, sin modificar el original. El productor verifica el vocabulario de
`initial_ctc.PINS["char"]["vocab.json"]` con SHA-256
`f73651195659898d08dbeda085d13b249701b83a6731a96213597457cf6cf53f`.
El blanco ocupa 0, los especiales 1–3, la barra 4, apóstrofe 5, guion 6,
a–z 7–32 y áéíñóöúü 33–40.

Se colapsan repeticiones contiguas del mismo índice antes de quitar los
blancos. Se exige coincidencia completa con esta expresión.

```
\|?n[eé](x|cs|ks)[aá]\|(prend[eé]|encend[eé]|apag[aá])\|(la\|luz|el\|escritorio)\|?
```

Hay 576 escrituras disjuntas. Solo se permite una barra opcional en cada
extremo. Dos barras separadas por blanco no son una. El separador entre el
nombre y el verbo es obligatorio. No hay plegado general de tildes ni
reducción del alfabeto antes de la normalización.

## Cálculo previo y verificación

Sumar caminos en logaritmos f64 sobre un autómata acíclico determinista.
Los estados comparten continuaciones solo si coinciden el último índice,
la clase y el futuro permitido. Conservar por separado los caminos
terminados en blanco y en ese último índice. Por paso, el blanco conserva
estado y la repetición contigua conserva únicamente la parte sin blanco.
Los avances consumen letras distintas de la última emisión. Evaluar solo
estados finales al agotar la ventana, sin elegir el mejor camino ni usar
complementos cerca de uno.

Devolver cuatro float de Python en orden encender luz, apagar luz, encender
escritorio y apagar escritorio. Son masas absolutas, sin dividir por la
masa aceptada. Las masas menores que el límite de representación de f64
pueden redondear a cero. No devolver texto, umbral, decisión ni destino real.

Antes de evaluar audios, contrastar con un oráculo independiente de caminos
enumerados y coincidencia completa, escrituras deterministas y controles
negativos. Incluir repeticiones, blancos, pausas, mezcla de clases, evidencia
ínfima, caracteres extra, silencio, formas inválidas y no mutación. Medir
tiempo de CPU por llamada fuera de pytest con matrices sintéticas de 200
pasos, 10 llamadas de calentamiento y 100 medidas. Informar mediana y p95
locales, con objetivo orientativo inferior a 20 ms por llamada.
