# VQ1 · Duración efectiva de voces sintéticas

## Protocolo propuesto el 16 de diciembre de 2026 UTC

EA2 ya mostró un contraste en el límite de cinco segundos. Este estudio
descriptivo posterior pregunta si se repite en los otros bancos y cuánto
del exceso corresponde a voz activa, pausas internas o patrones acústicos
recurrentes. No cambiar la puntuación de ningún ensayo. No usar ASR, VAD,
reproducción, pesos, audios de la casa, reserva ciega ni selección por
éxito. No inferir causas lingüísticas de una medición de energía.

### Población y unidades

Verificar los tres manifiestos por SHA-256 antes de analizar y otra vez al
final. Admitir sólo los WAV de sus grillas completas con formato mono
S16LE, 16 kHz, longitud y huella correctas. Las rutas son relativas a una
raíz absoluta fuera de Git.

| Banco | Manifiesto | SHA-256 |
| --- | --- | --- |
| ea2 | ea2-bank-a/manifest.jsonl | 3c7843af9034d703beec3a9002f87f2566b193e9f6c20e833568a149a2603ba4 |
| hf2 | rc36hf2bank1/bank/manifest.json | cadc9492e9891a40a5838af03d57ea81cf983348545aa686d65f6c58232b81da |
| guard | guard/manifest.jsonl | c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07 |

Contar los 1.296, 512 y 576 WAV respectivamente. Separar cada perfil,
voz y clase (pedido o control). Guard sólo tiene controles. El orden
común es 0 mls_9972, 1 mls_10246, 2 carlfm y 3 davefx, esta última
ausente en guard. Medir del inicio al final directo del manifiesto
restando la pausa insertada para comparar tiempos, aun cuando en guard
los bordes incluyan hasta 30 ms adicionales por lado. Contar en EA2 las
filas cuyo final real, con pausa, excede en más de 80.000 muestras el
extremo exclusivo del cuadro de pulso, `ceil((onset + 6400)/1280) × 1280`.

Para la forma de onda usar cada texto en todas las voces en una condición
sin reflexión, otro hablante ni hueco añadido. Son 48 señales natural a
0 ms de EA2, 128 brisk de HF2 y 144 near de guard. Reconstruir el fondo
determinista con la semilla, filtro y escala originales y restarlo antes
de medir RMS. Exigir residuo menor que dos unidades S16 en los primeros y
últimos 100 ms de cada WAV. Medir dentro de los límites directos. En EA2
procesar ambas partes por separado sin unir rachas a través de la
frontera. Complementar con el nombre aislado, los seis cuerpos de pedido
y los 15 fragmentos únicos por voz, tomando la primera aparición de cada
texto. No sumar esos subconjuntos a los totales.

### Lectura de la señal

- Medir RMS en bloques contiguos de 20 ms desde el inicio de cada parte.
  El último aporta su duración real. Definir actividad a partir de
  −60 dBFS y repetir a −48 dBFS como control de sensibilidad. Distinguir
  pausas interiores entre bloques activos de silencio en los bordes. Si
  falta actividad contar toda la parte como borde. Medir porcentaje de
  baja energía, racha interior máxima, cantidad de pausas interiores de
  al menos 500 ms y racha activa máxima.
- Buscar recurrencia de un motivo espectral cambiante dentro de cada
  parte, en bloques completos. Usar ventana Hann y la norma de las
  magnitudes de FFT de 16 bandas de 500 Hz (10 frecuencias consecutivas
  por banda, excluida la continua). Usar tramos de 25 bloques, 500 ms.
  Exigir al menos 20 activos a −48 dBFS y, tras restar la media temporal
  de cada banda, una norma de al menos 30 % de la original. Comparar la
  matriz centrada y normalizada con las de otros tramos sin solape, cada
  100 ms en un lado y cada 20 ms en el otro. Contar casos con similitud
  coseno de al menos 0,97. Si no hay par comparable informarlo aparte.
  Esta señal busca recurrencias casi idénticas, puede omitir repeticiones
  con otra prosodia o desfase y no acredita repetición de palabras.
- Para detectar sonidos sostenidos que la prueba anterior excluye,
  medir la mayor racha de bloques completos activos a −48 dBFS con
  similitud espectral coseno adyacente de al menos 0,995 y cociente entre
  el menor y el mayor RMS de al menos 0,90. Un tono largo también cumple.

### Comparación e interpretación

Informar duración y actividad por letra alfabética, sin puntuación ni
espacios. Dividir también por la escala de duración de Piper en cada
perfil. Es una corrección lineal aproximada. Comparar siempre el mismo
texto de la voz 0 con las otras. Informar la mediana de los cocientes
frente a la mediana de las otras voces y cuántos llegan a 1,5. Excluir
del cociente sólo denominadores nulos y contar los válidos. Para separar
componentes aditivos, calcular la media de las diferencias de ms por letra
corregidos entre voz 0 y el promedio de las otras por texto. Desglosar
tiempo activo, pausa interior y bordes en ambos umbrales.

Exceso activo persistente sugiere habla o fonación más prolongada.
Exceso en las pausas sugiere esperas del sintetizador. Recurrencia y tonos
sostenidos son alertas independientes. Ni el efecto de la escala ni la
identidad fonética se pueden establecer con estas observaciones. No
extrapolar de las cuatro voces a la casa. No tratar los perfiles derivados
como réplicas independientes.

Ejecutar `python -B tests-v2/voice_lab/voice_duration.py ROOT` en CPU
con `OPENBLAS_NUM_THREADS=2` y `OMP_NUM_THREADS=2`. Emitir por stdout
un JSON de agregados sin rutas, enunciados ni series de señal. Guardarlo
sólo fuera de Git. El informe carece de autoridad para promover modelos,
activar la casa o reclasificar las muestras.
