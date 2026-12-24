# Cuándo empezar a transcribir durante una pausa

Estudio sintético de laboratorio del 24 de diciembre de 2026 UTC.
`speech_wait.py` compara dos formas de usar el mismo trabajador de
reconocimiento. Una espera el cierre de la señal. La otra puede empezar
una lectura provisional y debe esperar el mismo cierre para usarla.

El problema se ve cuando una frase parece una orden y después llega una
retractación. Si el audio cambia, hay que descartar el trabajo anterior.
El módulo sólo devuelve posiciones, motivos de descarte y una estimación
del tiempo y el trabajo. Carece de texto de salida y de acceso a la casa.
No determina si se dijo el nombre, si las voces pertenecen al mismo
hablante o si corresponde ejecutar algo.

## Reproducir el caso mínimo

Desde la raíz de desarrollo, con el entorno Python del laboratorio, ejecutá

```sh
python -B -m pytest -q -p no:cacheprovider tests-v2/voice_lab/test_speech_wait.py
PYTHONPATH=tests-v2/voice_lab python -B - <<'PY'
from speech_wait import plan, project

voz = [0.0] * 12 + [0.8, 0.8] + [0.0] * 9
pausa = voz + [0.0] * 10 + [0.9, 0.9] + [0.0] * 21
for ejemplo in (voz + [0.0] * 12, pausa):
    print(plan(ejemplo))
    print(project(ejemplo, lambda inicio, fin: 200_000_000))
PY
```

El ejemplo usa un costo ficticio de 200 ms por lectura. Con una sola
voz simulada, los dos cortes abarcan las muestras 6400 a 29440 y se
cobra una lectura. Si vuelve a haber voz en el límite, el corte final
termina en 56320 y se cobran dos lecturas. En todos los intervalos se
incluye el inicio y se excluye el final.

## Contrato para comparar motores

1. Trabajá con una única traza sintética continua por llamada. Usá los
   votos de actividad de voz en orden, uno por cuadro completo de 1280
   muestras a 16 kHz. Conservá los huecos del banco original por separado.
   Una entrada sin muestras tiene otro significado que una traza de silencio.
2. El método abre al segundo voto de al menos 0,5 en tres cuadros.
   Retiene hasta ocho cuadros previos. El parámetro `history` agrega cero
   o siete cuadros al primer inicio disponible. Nueve cuadros consecutivos
   por debajo de 0,25 cierran un tramo. Otra apertura que madura justo al
   vencer la espera tiene prioridad. Si el primer voto llega en el último
   cuadro, la espera termina antes de que pueda madurar la pareja. La voz
   posterior, incluida una retractación, puede quedar fuera sin aviso.
   El estado `closed` no certifica que se haya oído la orden completa.
3. Compará las parejas de espera de la tabla. Cada cuadro equivale a 80 ms
   adicionales a los nueve de cierre. La señal puede incluir varios tramos,
   pero eso no acredita que sean un único pedido.

   | Lectura provisional | Cierre para la medición |
   | --- | --- |
   | 0, 4 u 8 cuadros | 12 cuadros |
   | 8 o 12 cuadros | 20 cuadros |

4. A las 84 tramas de un tramo abierto se exige un cierre por silencio.
   Si lo hay exactamente en la frontera sigue siendo válido. Se rechaza un
   intervalo de más de 112000 muestras con los márgenes y las pausas.
   Al terminar el registro no se agregan ceros para obtener un cierre.
   Los motivos de ausencia se distinguen en `plan(...).reason`.

   | Motivo | Interpretación |
   | --- | --- |
   | `absent` | Nunca se completó la pareja de apertura |
   | `incomplete` | Quedó voz sin cierre |
   | `window` | Faltaron cuadros para completar la espera |
   | `capacity` | Se agotó el límite de un tramo abierto |
   | `limit` | El intervalo completo excedió los siete segundos |
   | `closed` | Quedó un recorte final para la medición |

5. Para usar `project`, vinculá la función de costo a una sola señal
   inmutable y a una sola configuración del lector. Para cada par de
   límites validá que coincidan el SHA-256 del PCM, la cantidad de muestras,
   el modelo y la pasada. Devolvé los nanosegundos de pared medidos para
   ese intervalo como entero positivo. El módulo no abre ni verifica archivos.
   Una lectura truncada o de otro modelo no puede sustituir una duración
   faltante. Si la tabla carece del dato, registrá la ausencia.
6. El trabajador procesa en orden de llegada. La simulación admite una,
   dos o cuatro copias idénticas y cobra toda lectura encolada, incluso
   si vuelve la voz antes de que le toque su turno. Es una estimación
   conservadora frente a un sistema que cancele los trabajos pendientes.
   Si cambia el corte mientras el trabajador está ocupado, la lectura
   descartada puede retrasar la definitiva más que esperar en silencio.
   `sequential_ns` y `overlap_ns` son instantes desde el inicio de la onda,
   hasta la última copia. Si falta el corte final, ambos son `None`, aunque
   haya trabajo facturable. Calculá la demora respecto del fin de voz
   marcado únicamente al puntuar. Registrá por separado los instantes
   anteriores a esa marca. No dupliques el denominador por las copias.

## Evidencia de regresión

En HC1265 se contrastó esta implementación de una pasada con HC1226 y
HC1248. Se conservaron las decisiones sin recorte y el instante en que
se conoce cada límite. Las diez combinaciones de espera e historia por
traza producen dos comparaciones cada una.

| Banco | Trazas utilizables | Límites coincidentes | Ausencias coincidentes |
| --- | ---: | ---: | ---: |
| HC1226 | 768 | 14611 | 749 |
| VD86 | 1528 | 28406 | 2154 |

Se excluyeron explícitamente ocho posiciones sin onda en VD86. Las
69120 proyecciones de costo de HC1226 reprodujeron 900 distribuciones
del cálculo de referencia HC1262. Los archivos siguientes están en el
directorio privado de la sesión del laboratorio. Las huellas SHA-256
identifican informes de regresión, no muestras independientes.

| Archivo | Contenido | SHA-256 |
| --- | --- | --- |
| `rc1265ba1.json` | Validación de HC1226 y sus costos | `6789151729dc3a4b53f5b8da7085f7365a60191bbf5ac7a54f6879f396f56e73` |
| `rc1265vd1.json` | Validación de VD86 | `db94aa11b8897e8d871356448362f34b5894f22a3d3ebfb35979dd01e0c31366` |
| `rc1262cost1.json` | Proyecciones de HC1226 por lector y cola | `bd01bc11f8c8653284d120f12a1c657dbfcea84601052b7b682e2268e2260093` |

Para la pasada de ida de WLA1 en HC1226 se midió desde el fin de voz
marcado hasta la última copia, con un mínimo de cero. Se excluyeron los
cuatro pedidos sin cierre de los 384 originales. Cada fila usa los mismos
380 pedidos y compara esperar doce cuadros contra iniciar la lectura en
el octavo y validarla en el duodécimo. Se informan milisegundos redondeados.
El trabajo extra es la suma de tiempo de trabajador por lecturas descartadas
en esos 380 pedidos.

| Copias | Mediana secuencial | Mediana anticipada | p95 secuencial | p95 anticipado | Trabajo extra |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1971 | 1780 | 3313 | 3120 | 359 |
| 2 | 2162 | 1843 | 3507 | 3187 | 718 |
| 4 | 2550 | 2231 | 3922 | 3602 | 1436 |

Con una copia, se reutilizaron 378 lecturas y se repitieron dos.
En los controles, una fórmula provisional de acción desapareció al
completar la frase. En tres pedidos el cierre con la lectura anticipada
habría quedado listo antes del fin marcado de voz.

Estos bancos ya eran conocidos. La comparación valida la contabilidad.
Quedan fuera la competencia por recursos en la casa, los costos de
red y síntesis, la continuidad real, las garantías de privacidad y la
autorización de órdenes. La reproducción no habilita cambios de captura.
