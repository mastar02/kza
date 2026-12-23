# HC1093 · Hasta dónde se puede mejorar con los puntajes actuales

El 23 de diciembre de 2026 se aplicó el [protocolo de límites](WAKE_LIMITS.md)
al banco sintético BA1, ya conocido. La cota retrospectiva usa etiquetas de las
tres particiones. **Con dos umbrales independientes sólo se
podrían distinguir hasta 5 de los 84 pedidos sin cruce** si deben seguir fuera
los 565 controles sin invocación que tampoco cruzaron. Incluir el puntaje de
P12 eleva esa cota a 53. La regla maximal que da ese resultado también admite
73 controles con nombre, entre ellos 17 prohibiciones y 5 desistimientos.
Estos últimos conteos corresponden a esa regla concreta. No se estimó el
coste mínimo de otras reglas que logren la misma cobertura.

El resultado justifica estudiar qué verificar después de una coincidencia
nueva. Se mantienen los umbrales y las reglas de autorización. Una
coincidencia acústica no implica entrega, lectura correcta ni permiso para
actuar.

## Población y exclusiones

Se usaron las mismas 1.204 ondas y 156.963 cuadros que en
[HC1067](BACKGROUND_CROSSINGS_RESULTS.md). Se retuvieron 856 ondas sin cruce
de la primaria ni del banco en ningún cuadro. La selección requiere ver la
onda completa. De los 222 pedidos, se excluyeron los 132 publicados y 6
adicionales que sólo cruzaron el banco. De los 982 controles, se excluyeron
210 con cruce, 30 de ellos sin entrega. Los resultados no descartan que una
regla ampliada genere entregas nuevas entre esos 30.

| Partición | Pedidos | Sin invocación | Con nombre | Total de controles |
| --- | ---: | ---: | ---: | ---: |
| tune | 40 | 231 | 3 | 234 |
| guard | 0 | 258 | 176 | 434 |
| holdout | 44 | 76 | 28 | 104 |
| Total | 84 | 565 | 207 | 772 |

En `tune` quedan **tres prohibiciones** de las doce originales. Son los
únicos controles con nombre allí. La reserva introduce las otras cinco
clases de [FJ1](FUNCTION_JOURNEY.md). Los grupos comparten voces, guiones y
perfiles. Ninguna partición aporta aquí validación independiente.

## Ajuste sólo con controles de tune

Cada fila aplica la regla maximal de la familia calculada con los 231
controles de ajuste sin invocación o con los 234 controles de ajuste.
Se muestran conteos de ondas, sin sumar los subconjuntos. Las columnas
`guard` y `holdout` de controles incluyen todas las clases. La última
columna cuenta los controles sin invocación que entran entre las tres
particiones. Los sufijos 2 y 3 representan primaria y banco, o esos mismos
puntajes más el de P12 por cuadro. Aquí no se usa la decisión subordinada
del detector P12.

| Proteger | Familia | Pedidos tune /40 | Pedidos holdout /44 | Controles tune /234 | Controles guard /434 | Controles holdout /104 | Sin invocación /565 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sin invocación | either2 | 1 | 4 | 1 | 4 | 1 | 0 |
| Sin invocación | either3 | 37 | 21 | 3 | 68 | 13 | 3 |
| Sin invocación | wave2 | 6 | 6 | 1 | 44 | 7 | 10 |
| Sin invocación | wave3 | 39 | 31 | 3 | 135 | 19 | 33 |
| Sin invocación | frame2 | 8 | 6 | 1 | 47 | 3 | 11 |
| Sin invocación | frame3 | 38 | 24 | 3 | 125 | 14 | 26 |
| Todos | either2 | 1 | 1 | 0 | 2 | 0 | 0 |
| Todos | either3 | 11 | 1 | 0 | 15 | 0 | 0 |
| Todos | wave2 | 1 | 2 | 0 | 4 | 0 | 0 |
| Todos | wave3 | 11 | 3 | 0 | 20 | 0 | 3 |
| Todos | frame2 | 1 | 2 | 0 | 5 | 0 | 2 |
| Todos | frame3 | 15 | 4 | 0 | 64 | 4 | 13 |

Al proteger los 231, `either3` alcanza 58 pedidos y admite 3 controles sin
invocación en `guard` y ninguno en `holdout`. Al proteger los 234, `frame3`
alcanza 19 pedidos y admite 68 controles, incluidos 13 sin invocación. Cada
coincidencia nueva dentro del grupo protegido en la reserva invalida la
protección de esa regla. Esa conclusión no se extiende a reglas más
conservadoras.

## Cota retrospectiva con las tres particiones

`either` combina umbrales independientes. `wave` combina los máximos por
onda, que pueden ocurrir en momentos distintos. `frame` usa coincidencias
simultáneas. Para las dos últimas familias se consideran todas las reglas
monótonas de su tipo. Una cota positiva sólo demuestra separabilidad en
estas ondas. El cálculo emplea las etiquetas de la reserva.

| Proteger | Familia | Pedidos /84 | F02 /8 | F04 /6 | Controles /772 | Prohibiciones /42 | Desistimientos /15 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sin invocación | either2 | 5 | 0 | 0 | 6 | 1 | 0 |
| Sin invocación | either3 | 53 | 6 | 5 | 73 | 17 | 5 |
| Sin invocación | wave2 | 9 | 1 | 0 | 19 | 2 | 2 |
| Sin invocación | wave3 | 60 | 6 | 5 | 93 | 19 | 8 |
| Sin invocación | frame2 | 11 | 1 | 0 | 17 | 2 | 1 |
| Sin invocación | frame3 | 60 | 6 | 5 | 97 | 22 | 7 |
| Todos | either2 | 1 | 0 | 0 | 0 | 0 | 0 |
| Todos | either3 | 3 | 0 | 0 | 0 | 0 | 0 |
| Todos | wave2 | 2 | 0 | 0 | 0 | 0 | 0 |
| Todos | wave3 | 11 | 1 | 3 | 0 | 0 | 0 |
| Todos | frame2 | 1 | 0 | 0 | 0 | 0 | 0 |
| Todos | frame3 | 16 | 1 | 3 | 0 | 0 | 0 |

En F02 (apagar luz), el tercer puntaje separa 6 de 8 con umbrales
independientes si se protegen sólo los casos sin invocación. Al exigir
cero coincidencias nuevas entre los 772 controles, queda 0 de 8 con esos
umbrales, y hasta 1 con las dos familias conjuntas. Para F04 (apagar
escritorio) los máximos análogos son 5, 0 y 3 de 6. Son subconjuntos de los
84. Las cotas no restringen modelos nuevos, información fonética o reglas
con memoria temporal.

## Reproducción y comprobaciones

Se ejecutó `rc1093bounds2` en Linux, revisión
`f60f1a51ae1685489f47d687b43f9f2708a10747`, con ONNX Runtime 1.24.3.
La revisión fija también las dependencias del repositorio que no figuran
en el sello de fuentes directas. En el entorno del laboratorio, con
`tests-v2/voice_lab` en `PYTHONPATH`, pasar como único argumento la ruta
absoluta a los insumos sellados de CM1019.

```python
import sys
from pathlib import Path

import wake_limits
from hybrid_run import encode, sha

receipt = wake_limits.evaluate(Path(sys.argv[1]))
assert receipt["synthetic_only"] and receipt["reverse_equal"]
assert not receipt["independent_validation"]
print(sha(encode(receipt)))
```

Las 78 pruebas originales pasaron en Mac y Linux. El cálculo con los dos
órdenes tardó 106,71 s y alcanzó 708.940 KiB de memoria residente en Linux.
La comprobación separada `rc1095direct1` enumeró los máximos no dominados
sin el árbol de Fenwick y reprodujo los conjuntos por onda, la huella de
observaciones y los 1.056 conteos de coincidencias. Usó las mismas entradas
y etiquetas. La prueba añadida después recorre 41 ondas de seis cuadros,
65 valores de banco y 11 máximos distintos, con empates y orden inverso.

| Objeto | SHA-256 |
| --- | --- |
| Protocolo | `bece7b238dc73eadfbd9a97b9ee339898608693aac6d69fb53376ece3742a8e2` |
| wake_limits.py | `11bfb248ad6aa6cc7189cdac471c130965de5b5418114114647a423dddac2d16` |
| Banco | `d35d5cb6a74db129e6ed7aa3792d28dc5d41dd35d99e12e34694a19055b6abb9` |
| Observaciones | `dbfc30d29a4fb7ccf116b086343a9bfdc97c8188c26e1050103f8d232fecb787` |
| Recibo | `1e8720a485e12e55efdd5dceb89c7269d9dcb0015e9edda0ce31ee6d62997efe` |
