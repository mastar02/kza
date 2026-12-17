# RW13 · Localidad de CPU en la relectura privada

**Propuesto para laboratorio sobre `f3831f72`.** Ante el coste de Large
v3 en [RW6](REVIEW_PERF.md), medir si limitar el conjunto de CPU mejora
la relectura con cuatro hilos sin subir el coste ni alterar la salida.
No cambiar el sistema, los servicios, sus permisos ni la configuración
de inferencia. Ningún resultado autoriza una promoción automática.

## Máquina y aislamiento

Comprobar por sysfs en Linux x86-64 la topología prevista del 7965WX.
Un paquete, 48 CPU lógicas 0 a 47 presentes y en línea, 24 núcleos físicos,
cada uno con hermanos i e i+24. Las cuatro L3 unificadas agrupan los
núcleos 0–5, 6–11, 12–17 y 18–23 con sus respectivos hermanos.
El lanzador debe tener permitidas las 48 CPU. Abortar ante discrepancias.

Usar un intérprete efímero por bloque. Sólo ese hijo puede restringir su
propia afinidad y bajar su prioridad hasta nice 13 si hace falta. Nunca
elevar prioridad. Antes de cargar site y las bibliotecas, exigir un único
hilo y la máscara completa heredada. En libre conservarla. En las otras
condiciones permitir cuatro núcleos físicos sin sus hermanos. Se limita
el conjunto permitido, sin asignar un núcleo a cada hilo. Mantener CUDA
oculta, modo desconectado, BLAS a un hilo, tokenizador sin paralelismo y
sin ajustes heredados de afinidad OpenMP. Verificar nice y máscara de
todos los hilos observados antes y después de carga, calentamiento y cada
consulta, fuera del cronómetro. Conservar los conteos sin TID. Es un
muestreo de los extremos, sin inferir la residencia entre observaciones.

## Muestra y orden congelados

Reutilizar íntegro el vínculo de RW6 con los 348 WAV sintéticos de ajuste,
captura `rc25pre2-cur-tune`, sus 16 intervalos y el calentamiento distinto.
Usar los cinco archivos locales sellados de Large v3, el cargador operativo
en CPU INT8 con cuatro hilos y un trabajador, y las opciones REVIEW de
RW6. Reutilizar su medición, decodificación y validador por bloque. Las
posiciones históricas 0 y 7 designan exclusivamente recorrido directo
e inverso con cuatro hilos. El calendario efectivo de RW13 es el siguiente.

| Grupo | Una L3 | Cuatro L3 | Ida | Vuelta |
| --- | --- | --- | --- | --- |
| 1 | 1,2,3,4 | 1,7,13,19 | libre, una, cuatro | cuatro, una, libre |
| 2 | 19,20,21,22 | 4,10,16,22 | cuatro, libre, una | una, libre, cuatro |

Ejecutar grupo 1 y luego 2, cada uno ida y vuelta. En cada vuelta invertir
también los 16 cortes, con el mismo calentamiento inicial en cada proceso.
Cada condición ocupa posiciones especulares dentro de cada grupo y se
rota la posición central. Cargar y descargar de forma secuencial.
Son 12 cargas, 12 calentamientos y 192 llamadas medidas sobre 16 cortes.
Comparar por corte contra libre del mismo grupo y sentido. No tratar las
repeticiones ni los grupos como ejemplos de voz independientes.

## Evidencia y descarte

Sellar por SHA-256 el plan, código, paquetes, topología, calendario e
insumos antes de inferir. Revalidar al cierre. Conservar la telemetría
de RW6, SHA-256 de PCM y texto, tres puntuaciones finitas y huellas en
f64 y f32. Separar la carga y el calentamiento de las estadísticas
por bloque. Nunca guardar audio, transcripciones ni logs del trabajador.
Comparar también la repetición de cada condición entre los cuatro bloques
incluido el calentamiento. Cualquier cambio de texto o puntuación descarta
la alternativa afectada. La deriva del control invalida ambas alternativas.
Un fallo de integridad impide publicar el ensayo.

Por bloque informar mediana, p95 por rango superior y máximo, tiempo de
pared y CPU, núcleos equivalentes, memoria y diferencias emparejadas.
Con 16 llamadas el p95 es el máximo. Exigir en cada uno de los cuatro
contrastes de cada alternativa todos los límites de RW6.

* Mediana de hasta 4.200 ms y al menos 5 % menor que libre. p95 de pared
  sin aumento. Cada llamada debe terminar en menos de 18 s.
* CPU total de hasta 105 % de libre y p95 de núcleos de hasta 4,2.
* Añadir máximos de RSS al terminar cada consulta y de memoria máxima
  acumulada del proceso de hasta 105 % de libre, por separado.

Informar los límites absolutos del control sin exigirle mejora relativa.
La afinidad puede cambiar la competencia con otras tareas, la frecuencia
y la distribución del trabajo. No se miden fallos de caché, latencia
de una orden en vivo, rendimiento sostenido, cola, gRPC ni reconocimiento
de una voz real. Una mejora sólo justificaría otra prueba controlada.

## Ejecución

Desde un checkout limpio con el entorno de laboratorio. La carpeta raíz
es absoluta y externa a Git. El primer comando revalida el plan sin
inferir. El segundo escribe un informe nuevo con modo 0600. El tercero
exige su sello externo, reconstruye las verificaciones y las métricas
sin repetir inferencia ni comparar cronometrajes independientes.
El progreso sale por stderr. stdout contiene únicamente el sello.

```sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/workers/nexa-ml/src"
P=tests-v2/voice_lab/review_locality.py
python -B "$P" "$L" "$L/rc49rw13.json" --preflight
python -B "$P" "$L" "$L/rc49rw13.json"
python -B "$P" "$L" "$L/rc49rw13.json" --verify "$SHA"
```
