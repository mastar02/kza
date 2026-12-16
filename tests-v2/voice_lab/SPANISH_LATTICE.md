# SC1-A · Masa CTC de prefijos iniciales en español

## Prerregistro del 16 de diciembre de 2026

Base `a153f40c2c49f89abbfe0f5f594a5cc529b78f5a`. Ensayo sintético y
exploratorio con el FastConformer CTC español de `sherpa_models.py`,
entrada `ctces`. Modelo y vocabulario verificados por el lanzador.
Sin acceso a ondas, textos de evaluación, pesos, servicios ni decisiones
domésticas. La hipótesis es que sumar las segmentaciones de una palabra
permite medir evidencia que el texto de máxima probabilidad omite.
El control de citas de SI3 ya mostró riesgo incluso con dos lecturas
concordantes. No fijar un umbral de acción ni deducir autorización.

### Entrada y eventos

`score(logprobs, tokens)` recibe una matriz NumPy float32 o float64
finita de forma `[T, 1025]` con T positivo, aproximadamente 80 ms por
fila. Logaritmos naturales de probabilidades por cuadro. Exigir que
la suma de exponenciales por fila difiera de uno como máximo en
0,00005. Corregir esa imprecisión sobre **toda** la fila en float64.
`tokens` es una tupla de 1.024 piezas no vacías en orden de ID. El ID
1024 es el blanco de CTC. Un contrato inválido genera `ValueError`.

Devolver un diccionario de cinco probabilidades entre cero y uno. Cada
una suma los caminos cuyo **principio** cumple la condición después de
colapsar repeticiones consecutivas del mismo ID y quitar blancos. Un
blanco separa dos emisiones iguales. Se concatenan las piezas completas
sin introducir espacios entre ellas. Una pieza puede completar dos
palabras. No juntar IDs homófonos antes de colapsar ni volver a empezar
tras texto ajeno. Vocabulario fijado por formas ortográficas y variantes
fonéticas previstas, independiente de las etiquetas de los bancos.

| Clave | Evento después del plegado |
| --- | --- |
| `name` | Primera palabra nexa o neksa. |
| `off` | Nombre y segunda palabra apaga, apagar, apague o apaguen. También apaga con un solo sufijo me, la, lo, las o los. |
| `on` | Nombre y segunda palabra encender, encende, enciende, encienda, enciendan, prender, prende, prenda o prendan. También encende, enciende o prende con un solo sufijo me, la, lo, las o los. |
| `deny` | Nombre y segunda palabra no, ni, nunca, jamas o tampoco. |
| `compete` | Primera palabra alexa, aleksa, anexa, aneksa, conexa, exa, lexa, mesa, meza, mexa, nesa, neza, nexo, nekso, nexos, nexus, next o nexas. |

- Minúsculas, NFC por pieza y sustitución de áéíóúü por aeiouu. No
  confundir ñ con n. El carácter ▁ de SentencePiece y el espacio ASCII
  representan separación. Antes de la primera palabra sólo se permiten
  esas separaciones y los signos de apertura ¿ y ¡.
- Una palabra termina ante separación, coma, uno de `.?!:;…¿¡` o fin de
  la secuencia. Sólo separación y coma permiten pasar del nombre al
  segundo término, incluso repetidas. Un blanco CTC no separa palabras.
  No se saltan cortesías, comillas, etiquetas como `<unk>`, dígitos u
  otros signos. Una continuación no admitida antes del límite invalida
  la palabra aún no terminada. Una palabra ya cerrada permanece válida.
- `off`, `on` y `deny` son disjuntos y están contenidos en `name`.
  `compete` excluye `name`. El sufijo después de confirmar cada evento
  es libre. Una pregunta, cita sin marcas visibles o corrección tardía
  puede compartir prefijo con una orden. El resultado no determina
  intención, interlocutor, objeto ni seguridad de la acción.

### Método y comprobación

Construir un autómata de prefijos por vocabulario. Mantener la historia
mínima de CTC con el ID del cuadro anterior. Sumar las alternativas
equivalentes por arco y propagar sólo prefijos aún posibles. Contar
cada evento una vez al cruzar su frontera o al finalizar la onda. Tras
su primera confirmación, toda continuación tiene masa total uno.
No aplicar haz, selección de piezas, umbral de poda ni renormalización
del subgrafo. Se acepta el redondeo de float64 y el subdesbordamiento
natural de masas extremas.

Comprobar con enumeración independiente de caminos en alfabetos pequeños,
incluidos IDs repetidos con y sin blanco, piezas homógrafas, nombres
competidores, palabra incompleta, puntuación y errores de formato.
Exigir error absoluto menor que 1e−12 frente a la enumeración en los
dobles float64. Cronometrar 1.200 entradas sintéticas de 70 cuadros con
el mismo vocabulario y separar la compilación inicial. Ese tiempo excluye
el modelo de voz y no predice la latencia del servidor.

## Implementación y reproducción

Protocolo congelado en `eee9d98cb6c5fdebcdaa0d565a4903b0f807bf3b`.
El módulo no abre ficheros. El lanzador conserva la responsabilidad de
verificar el modelo, los IDs de `tokens.txt`, la posición del blanco y la
longitud válida que emite el motor antes de quitar el relleno del lote.

```python
from spanish_lattice import score

mass = score(logprobs, tokens)
```

Cada nodo activo contiene el prefijo ortográfico, la palabra actual
(primera o segunda) y el último ID del cuadro **sin** colapsar. Para cada
arco se multiplica la masa del nodo por la suma de probabilidades de sus
IDs. La transición de blanco conserva el texto y olvida el ID anterior.
Repetir el mismo ID sin blanco conserva el nodo. Todos los demás IDs
recorren la pieza entera. Sólo se agrupan las columnas que acreditan
el mismo evento después de excluir la repetición de ese nodo.

Una frontera de nombre puede sumar a `name` y seguir propagando masa hacia
la segunda palabra. Una misma pieza puede acreditar dos eventos. Los
acumuladores no realimentan los nodos. Al final se suman los nodos cuya
palabra pendiente coincide exactamente. El grafo se reutiliza para la
última tupla de piezas. El recorrido limita las matrices auxiliares a
256 cuadros por bloque, manteniendo la distribución entre bloques.

### Pruebas locales del 16 de diciembre

Desde la raíz del checkout, con Python, pytest y NumPy del laboratorio.

```bash
python -B -m pytest -q -p no:cacheprovider tests-v2/voice_lab/test_spanish_lattice.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B tests-v2/voice_lab/test_spanish_lattice.py
```

Pasaron 69 pruebas en Mac arm64. La enumeración independiente recorrió
58.176 caminos en ocho matrices pequeñas con error absoluto inferior a
1e−12 por evento. Otra prueba conservó una masa de apagado de 1e−210.
Las columnas inactivas de los dobles usan logprobabilidad finita −10.000,
cuya exponencial es cero en float64.

El cronómetro usa semilla 20261216 y 1.024 piezas artificiales con
divisiones alternativas de palabras. En NumPy 2.5.5 el grafo tuvo 896
posiciones, 6.727 arcos y 60 grupos de columnas. Construirlo llevó 40,49 ms.
Las 1.200 llamadas de 70 cuadros sumaron 5,437 s, con p50 de 2,88 ms,
p95 de 10,56 ms y p99 de 17,60 ms. Se excluyó la generación de matrices.
La forma del vocabulario altera el coste. Quedan pendientes las medidas
con la salida del modelo en Linux y los controles de citas y negación.
