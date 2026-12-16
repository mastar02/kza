# HF1 · Corroboración causal de P12 y LM1

## Prerregistro

Propuesta sintética sobre `867aea06`, antes de probar la combinación. En el
ajuste previo de 102 pedidos, LM1 detectó 91 frente a 98 de P12. Hubo cuatro
ganancias, once pérdidas y dos nuevos cruces sin invocación. La hipótesis es
que, al producirse un pico alto, el otro detector conserva evidencia reciente
que distingue algunas ganancias de los cruces indebidos. Es un ensayo
exploratorio sobre ajuste ya observado. No se usan reservas, datos de la casa
ni permisos de actuación.

### Entradas y reloj

El lanzador externo verifica los modelos, las versiones, la misma señal y el
mismo origen temporal, sin recortar ni alargar ninguna entrada. Debe comprobar
los resultados individuales contra las referencias selladas. Usar un par de
vectores NumPy float32 de una dimensión y longitud idéntica, sin huecos, un
valor finito en [0, 1] por cada 1280 muestras mono de 16 kHz. Conservar los
once ceros iniciales de calentamiento y exigir al menos doce cuadros. Reiniciar
la historia en cada señal. Igual longitud por sí sola no prueba sincronía ni
identidad del audio.

`hybrid_wake.scan(p12, lm1)` devuelve `frames` y `first`. Este último asocia
cada brazo con el primer cierre que cruza, numerado desde 1, o `None`. El
índice 0 de cada vector representa el cierre del primer cuadro de 80 ms.
Ningún nombre, etiqueta, marca de inicio ni dato de otro recorte interviene.

### Reglas fijas

Un pico alto exige al menos 0,90 en float32, incluido el empate. Para corroborar
ese pico actual, limitar su valor a 0,99 y llamar p al resultado. Llamar q al
máximo de la otra fuente en el cuadro actual y los cinco anteriores. Es un
horizonte de seis cuadros (480 ms de señal, hasta 400 ms entre cierres). Basta
para contrastar picos próximos sin conservar un máximo de todo el recorte.
Comparar en float64, sin división y con desigualdad estricta.

`p × q > 19 × (1 − p) × (1 − q)`

El factor 19 fija una exigencia equivalente a una razón 95 a 5 en el producto
de las dos razones individuales. Como referencia, para p de 0,95 se exige q
mayor que 0,5. El tope de p evita que un 1 redondeado admita cualquier q
positivo. Aun con p máximo, q debe superar aproximadamente 0,161. Un cero
nunca corrobora. El producto es una heurística. Ambos detectores observan el
mismo sonido y pueden cometer errores correlacionados. No hay supuesto de
independencia estadística ni probabilidad conjunta calibrada.

| Brazo | Condición en el cierre actual |
| --- | --- |
| `p12` | P12 alto |
| `lm1` | LM1 alto |
| `union` | Al menos uno alto, control sin corroboración |
| `supplement` | P12 alto o LM1 alto corroborado por P12 |
| `symmetric` | P12 alto corroborado por LM1 o LM1 alto corroborado por P12 |

Un pico viejo sin respaldo no se convierte en cruce porque llegue después
un respaldo débil. El nuevo cierre siempre requiere al menos un pico alto
en ese preciso instante. Dos picos simultáneos cuentan una sola vez.

### Comparación y bloqueos

`summarize(cases, rows)` recibe dos diccionarios en el mismo orden de ID. Los
casos incluyen `named`, `request`, `onset` en muestras y `samples`. Cada fila
es una salida íntegra de `scan`. Comparar cada brazo con P12, como en
`wake_contrast.metrics`, separando pedidos, controles sin nombre inicial y
controles con nombre sin pedido. Informar por ID ganancias y pérdidas, tiempos
de primer cruce y cambios pareados. Contar como prematuro todo primer cruce
con `1280 × first <= onset`. Informar también pedidos oportunos y premiar
como ganancia sólo un pedido previamente ausente y ahora no prematuro.

Sólo `supplement` y `symmetric` son hipótesis candidatas. Aplicar los bloqueos
previos de ajuste, exigir 102 pedidos y al menos 98 oportunos. Bloquear por
ID cada pérdida de pedido, cada pérdida de un cruce oportuno, cada cruce sin
nombre añadido y cada prematuro nuevo, incluso en controles. No compensar una
pérdida con otra ganancia. Bloquear también si no se gana ningún pedido
previamente ausente de forma oportuna. Los controles con nombre se informan
por separado porque una mención inicial del nombre no concede permiso para
una acción. Un resultado favorable sólo justificaría otro experimento.
No abrir reservas ni ajustar cortes a partir de esta prueba. El resultado no
estima intenciones, acciones, falsos positivos por hora ni latencia de servicio.
