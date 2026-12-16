# VP3 · Sentido del pedido mediante alineación temporal

Protocolo propuesto antes de inferir, 16 de diciembre de 2026, base
`c1f181c2`. [VP1](POLARITY_PROBE.md) resumía el codificador en tres
medias consecutivas y una dispersión global. Hubo 44 pérdidas frente al
texto neutral, una y dos ganancias de apagado de lámpara en la primera
publicación de ajuste y primera reserva respectivamente. Se pregunta si
un comparador con más resolución temporal puede recuperar esa dirección
sin esos daños. También cambian las características y el estimador,
por lo que el contraste no aísla el efecto del tiempo.

## Entradas y criterio

Usar `polarity_inputs.inventory`, con sus comprobaciones de fuentes,
referencias, WAV, versiones y pesos históricos. No cargar los modelos.
Entrenar **solo** sobre las 2.160 ondas de [VP1-D](POLARITY_CORPUS.md)
en `rc34vp1-training`. SHA-256 de `run.json` fijado
`6663bd5f5043ffaf050cd002e91a1471e80526ca402b6bf8fd9e244d79b7070d`.
Conservar el equilibrio de las tres categorías por voz, frase y destino.
Mantener la exclusión de textos completos y PCM de evaluación.

Medir las 977 anclas sintéticas originales, 112 de ajuste, 185 controles
nativos, 152 de primera reserva y 528 contrastes. No abrir otras reservas
ni datos de una instalación. No usar etiquetas de observación para decidir
nada. La inferencia recibe sólo PCM mono de 16 kHz. No interpreta nombres,
salas, permisos ni acciones. Exigir identidad en las copias de un PCM.

Aplicar [VP1-S](POLARITY_SCORE.md) sin cambios con `polarity_score.report`.
Sólo emitir dirección cuando alcance 0,90. Separar el rechazo por clase
ganadora de la abstención por probabilidad insuficiente. Informar todas
las publicaciones y las primeras por separado, sin elegir el mejor
recorte. Contrastar los aciertos y pérdidas con el texto neutral y las
cifras anteriores de VP1 en la misma población. Una inversión, pérdida,
exposición adicional a controles u otros pedidos o emisión en corte
explícito basta para descartar. También se descarta si no se gana al
menos un apagado de lámpara al primer intento tanto en ajuste como en
primera reserva. Ningún éxito autoriza uso real. Las entradas correlacionadas
y los distintos tipos de tarea limitan la generalización.

## Única receta

1. Convertir F32LE a F64, preénfasis `y[t]=x[t]−0,97x[t−1]` con anterior
   inicial cero. Ventanas de 400 muestras centradas cada 160 desde cero,
   con 200 ceros de margen a cada lado. Multiplicar por Hann simétrica.
   Potencia de FFT real de 512. Aplicar 32 filtros triangulares en Hz
   normalizados a suma uno, con 34 extremos equiespaciados en
   `2595 log10(1+Hz/700)` entre 60 y 7.800 Hz. Logaritmo natural con
   piso máximo entre 1e−10 y 1e−7 del máximo Mel de la onda. Conservar
   coeficientes 0 a 15 de la DCT-II ortonormal.
2. Para cada ventana de la señal original sin preénfasis ni Hann, usar
   RMS `r` y `g=min(1, 3r/max(1e−4, p95(r)))` con cuantil lineal por onda.
   Peso temporal `w=0,05+0,95g`. Estandarizar cada coeficiente por onda
   con media y desviación poblacional ponderadas por `w`, divisor al menos
   0,1. Recortar a ±4 y multiplicar por `g`. Promediar en 40 intervalos
   de igual peso acumulado con solapes fraccionarios, conservando los
   silencios. Añadir 16 diferencias centradas entre vecinos divididas por
   dos, repitiendo los extremos. No omitir observaciones silenciosas.
3. Cada onda de entrenamiento es un prototipo. Alinear las dos secuencias
   40 × 32 por DTW con inicio y fin obligatorios y `|i−j|≤7`. Coste
   local igual al error cuadrático medio de las 32 componentes por
   `2−(i+j)/78`, índices desde cero. Esto da más peso a la primera parte,
   donde suele estar el verbo. Sumar 0,05 por cada paso horizontal o
   vertical y cero por paso diagonal. Dividir el mínimo por 40 y redondear
   la distancia a ocho decimales. No buscar el mejor subfragmento.
4. Dentro de cada clase extraer las distancias de orden 1, 3 y 9, aplicar
   `ln(1e−6+d)`. Para cada orden usar la media de los tres logaritmos y
   sus tres desviaciones de esa media. Calibrar las doce columnas con
   predicciones fuera de pliegue. Cada onda de entrenamiento aporta dos
   ejemplos de igual peso, uno excluyendo todos los prototipos de su voz
   y otro excluyendo todo su grupo de destinos (índice módulo 3). Nunca
   comparar consigo misma para ajustar el calibrador.
5. Estandarizar sólo con esas filas mediante `polarity_fit.scale` y ajustar
   en F64 regresión logística multinomial por Newton. Logit de `reject`
   fijo en cero. Minimizar suma de entropías cruzadas más 5 veces la suma
   de cuadrados de los coeficientes de `off` y `on`, sin penalizar
   interceptos. Inicio cero, paso inicial uno y retroceso por mitades con
   Armijo 1e−4. Exigir gradiente máximo ≤1e−6 en hasta 100 iteraciones.
   Para cada prueba usar sólo los prototipos y el calibrador entrenados
   y el mismo corte de VP1-S.
6. Repetir las seis exclusiones externas de VP1, tres por voz y tres por
   grupo de destinos, recalibrando desde cero dentro de la partición
   restante. Informar las seis matrices. El ajuste final usa todo VP1-D.
   No reponderar, escoger fórmula o cambiar cortes tras la observación.

## Reproducibilidad y costes

Dos pasadas físicas en órdenes de señal directo e inverso. Conservar
sólo en memoria las representaciones, distancias y pesos de cada pasada.
Reordenar por identidad para los ajustes y el informe. Exigir resultados
idénticos y las mismas huellas de cálculos y predicciones. Verificar antes
y después los insumos sellados. Conservar sólo el informe con categorías
y métricas sintéticas, hashes y costes, sin texto, matrices acústicas
ni audio. Ningún fichero de pesos. Medir pared, CPU y máximo de RSS
del proceso. Cronometrar las consultas individuales por PCM único desde
las características hasta la predicción y publicar p50, p95, p99 y máximo.
No extrapolar a latencia de servicio. La verificación recalcula las dos
pasadas y comprueba la forma y los totales de las mediciones selladas.
Los tiempos de pared no son deterministas.

## Linux

Entorno de laboratorio VP1 sin conexión. Directorio externo nuevo y
misma revisión limpia en cada invocación. Un hilo y sin GPU. El comando
`check` comprueba exclusivamente el inventario.

```bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=tests-v2/voice_lab/temporal_polarity.py
out="$L/vp3-temporal-rc43vp3a1"
args=("$L" "$L/rc34vp1-training" "$out")
python -B "$p" check "${args[@]}"
sha=$(nice -n 10 python -B "$p" run "${args[@]}")
printf '%s\n' "$sha"
nice -n 10 python -B "$p" verify "${args[@]}" "$sha"
```
