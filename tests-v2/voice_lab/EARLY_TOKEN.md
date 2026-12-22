# WK276-D · Primer ataque acústico en tres escalas

Prerregistro de una única sonda sintética en sombra. El aviso mide parecido
acústico al inicio de «Nexa». No identifica hablantes, no interpreta un
pedido ni concede permisos. Quedan intactos los detectores anteriores.

## Hipótesis y población

Un competidor que suma evidencia a lo largo de trayectorias de duración
variable puede dar un pico alto a un rival o al nombre interior de una
cita. Probar una única decisión de margen discriminativo sobre el **primer**
ataque. Las tres escalas permiten comparar transición y terminación con
ritmos distintos. La normalización por escala limita el peso de la energía
global y el objetivo de margen concentra el ajuste en errores cercanos.
No se reabre una oportunidad después de conversación, ruido o una pausa.

Reutilizar íntegros el inventario y las validaciones de WK262-S. El llamador
autentica ambas réplicas WN3-A, productor
`892e17c23135e1613eaf7e24185400c4f927f12b`, SHA-256
`2a9f5a444150501000cdde919db47d664eaa66a453e1974246672bb91b3fd50d`.
Conservar los grupos 0, 7, 14, 21, 28 y 35 fuera de todo aprendizaje,
extracción y calibración. Son 324 filas de reserva. Ajustar sobre 2916
ondas con tres voces, 54 grupos, nueve roles y dos perfiles. Contar cada
onda una vez, incluidas las que no alcanzan la ventana.

- 648 pedidos on/off y 1296 inicios con nombre en negación, pago o
  retractación forman la clase acústica inicial. Los últimos cuatro roles
  nunca cuentan como pedidos ganados.
- Rival, bare y quote aportan 324 negativos cada uno. Una cita completa
  es negativa aunque aparezca el nombre después.

## Única decisión causal

1. PCM mono S16 dividido por 32768 en float32 a 16 kHz, bloques completos
   de 1280. Sólo al preparar el banco WN3-A completar a derecha con cero
   hasta un múltiplo de 1280. Examinar pasos de 320 muestras (20 ms).
   El ataque es el primer paso de la primera pareja consecutiva con RMS
   de cada paso ≥ 0,003. Es un umbral absoluto fijo por encima del ruido
   nominal de los dos perfiles de formación. Ruido previo puede consumir
   el único intento y un comienzo débil puede perderlo.
2. Desde el ataque inclusive observar exactamente 32 pasos. Puntuar sólo
   al cierre de 80 ms que contiene el paso 32. Sin ventana completa o en
   cualquier otro cierre devolver −1. Si no hay ataque, incluido silencio
   digital, no hay decisión. Ni espera de fin ni segundo intento.
3. LM1 de `mel_causal.features` desde el comienzo de la onda con estado
   nuevo. Usar sólo sus 24 bandas de cada paso de la ventana. En float64,
   para cada prefijo de 16, 24 y 32 pasos promediar en ocho intervalos
   iguales de tiempo y doce pares de bandas adyacentes. Restar a cada
   columna su media temporal. Dividir cada matriz por el máximo de 1e−8
   y su norma de Frobenius. Aplanar por tiempo y banda, concatenar en ese
   orden y dividir por √3. Agregar una coordenada 0,25 para el intercepto.
4. Ajustar un solo vector de 289 coeficientes. En los positivos exigir que
   la ventana contenga al menos 3/4 de las muestras del primer token de
   Piper para entrenar con signo +1. Las ventanas de todos los negativos
   tienen signo −1 incluso si captaron una continuación. Una onda sin
   ventana o un positivo sin cobertura suficiente no contribuye al gradiente.
   Registrar esas cuentas. Las marcas sólo se usan en el ajuste y nunca
   seleccionan decisiones ni quitan filas de las métricas.
5. Pesos uniformes dentro de cada clase con soporte obligatorio y masas
   1/2, 1/4, 1/8, 1/8 para inicial, rival, bare y quote respectivamente.
   Minimizar la suma ponderada de `max(0, 1 − y·(x·w))² / 2` más
   `0,001·||w||² / 2`. Usar 128 pasos de gradiente acelerado de Nesterov
   desde cero, paso `1/(1 + 0,25² + 0,001)`. En el paso k, de 1 a 128,
   evaluar en `w + (k−1)/(k+2)·(w−w_anterior)`. Aprender de nuevo en
   cada pliegue. Sin barrer duraciones, pesos, regularización ni cortes.

## Calibración, coste y descarte

Mismos pliegues anidados de WK262-S. Ordenar los 54 grupos y repartir sus
rangos módulo tres. Cruzarlos con las tres voces. Ajustar sobre 1296 filas
que excluyen a la vez la voz y la familia de las 324 de prueba. En cada
ajuste externo repetir la exclusión dentro del ajuste en cuatro pliegues
de 324 filas de aprendizaje. No compartir parámetros entre pliegues.
El corte interno es el máximo entre cero y los márgenes negativos ciegos
de los pliegues interiores. Informar los resultados externos con esos
cortes. Para el modelo final usar el máximo entre cero y los 972 márgenes
de controles externos y ajustar sobre las 2916 filas. Un empate nunca
cruza. Registrar diagnóstico a cero y al corte final y la composición por
rol de los primeros 1, 10 y 50 controles externos en orden descendente,
incluidos empates de frontera. Ninguno elige otro corte. No confundir el
cero de controles de calibración con validación independiente.

`fit(bank, spans)` devuelve modelo e informe agregado. Huella SHA-256 de
este documento, receta LM1, parámetros y corte. `model.scan(pcm)` devuelve
vector float64 de márgenes tras restar el corte en el cierre elegible y
primer cierre base uno estrictamente positivo o None. Exigir igualdad
binaria al truncar por bloques, PCM intacto y huella repetible. El vector
y el corte ocupan 2320 bytes. En entrenamiento se comparten sólo los
descriptores fijos, unos 6,5 MiB, y hay 46 ajustes lineales en filas y
ancho de descriptor por paso. Medir en CPU por separado ajuste, onda y
primer bloque. La medida por onda no estima el coste de un servicio.

Descartar para adopción ante cualquier exposición nueva de control, pérdida
individual, adelanto inseguro, fuga, deriva al truncar, p95 sobre 80 ms,
menos de cinco ganancias netas en HF2 o ninguna ganancia en reserva o
WN4-V2. El ejecutor verifica el traslado sin ajustar con esos bancos o BA1.
Una mejora sólo justificaría otro ensayo sintético, sin cambios en casa.
