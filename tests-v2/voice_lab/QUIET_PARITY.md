# QD4 · Paridad numérica del detector primario

## Prerregistro del 16 de diciembre de 2026

Base `cc901e90c7911a90eebb5b4b7f48acb9a749a7ab`. [QD3](QUIET_REPLAY.md)
reprodujo los conteos de cruces de [QD2](QUIET_MEMORY.md) en 20.160
posiciones de cola, aunque ninguna de las 18 secuencias de control dio la
misma huella de puntajes. Ya se conoce un primer cruce exclusivo que
incumplió VAD en la ventana de 15. Estudiar la magnitud del desacuerdo y
si cambia alguna decisión de **umbral**, sin ajustar nada. Una diferencia
de un bit basta para cambiar una huella.

Hipótesis. La distribución instalada de ONNX Runtime (ORT) explica parte
o todo el desacuerdo entre el recorrido Python 1.32.0 y el primario Rust
con ORT 1.24.3. Para contrastar, repetir exactamente el recorrido Python
con 1.24.3, si está disponible. Fijar modelo, Python, NumPy, máquina,
señales, preprocesamiento y sesión CPU de un hilo. Una versión coincidente
no garantiza la misma compilación ni los mismos kernels.

### Evidencia cerrada

- Sólo las 522 ondas sintéticas de QD3. Regenerar desde ajuste, reconstruir
  el manifiesto y comprobar todas las huellas, estructura, nivel y traza.
  Verificar QD2 y reproducir los agregados de QD3. Pines SHA-256 obligatorios
  en orden manifiesto, actividad, captura, QD2, QD3 y biblioteca nativa.

```text
c1c6b80ccff5915086bea9ab700f020b5e73f35815dc1e3dc77b7c02ce451ba6
fc58f8c88bea7a740f5c7e8be5bb08076c483726f837ced5f5a218562b35a14e
bae6950a0fe4c657624c3654e879f9bce5275adf5ef371f67e7e231183d81dd9
020a4c476f49d168413157e4072587ef0f93ef9cc463d38a65b7e4080e39017a
b38b4ecb55fa5004e91de46b14593b72f7ee3e5f3b322f9a572be5bc6f2a0ef5
12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b
```

- Leer S16 mono a 16 kHz como float32 dividido por 32768 y comprobar su
  huella. Usar `quiet_memory.scan` con `quiet_floor.load_models`. Mantener
  el orden, el reinicio y el caudal de QD2. Verificar que 1.32.0 reproduce
  las 18 huellas de control y la huella conjunta de los 504 tratamientos,
  incluidas ambas cabezas. El segundo modelo sólo certifica ese recorrido.
  Rust se contrasta exclusivamente con el primario.
- Instrumentar en Python los límites ONNX de la entrada de mel, salida
  de mel, entrada del modelo de representación y salida de ese modelo.
  Calcular huellas por onda, sin almacenar señales, espectros ni vectores.
  El recorrido Rust no expone estos intermedios. La primera divergencia
  entre dos recorridos **Python** acota la etapa donde cambia su salida.
  Verificar integridad, versiones y repetibilidad mediante huellas.

### Reglas de comparación

1. Usar todos los cuadros en su posición original. Los primeros 15 por
   onda son espera sin puntaje en Python y deben ser ceros en Rust. De
   40.368 cuadros físicos, comparar los 32.538 puntuados, incluidos
   prefijo y cola, sin relleno, redondeo decimal ni renormalización.
   Separar los 18 controles físicos y los 504 tratamientos. Desglosar por
   tipo de prefijo, por fondo y por las posiciones de cola +15 a +25.
2. Comparar bits float32 y diferencias absolutas calculadas en float64.
   Medir media, p50, p95, p99 y máximo sobre **todos** los puntuados,
   con percentiles por rango superior `ceil(p*n)`, desde 1. Identificar el
   máximo y la distancia mínima al umbral por cada lado. Medir también
   ondas con al menos un bit distinto y cuadros que difieren.
3. Umbral único `>= float32(0.40)`. Contar cuadros altos y transiciones
   de bajo a alto, incluidas las primeras. Medir para cada par los cuadros
   altos exclusivos de un lado, las ondas con cruce y las diferencias de
   primer cruce, incluso si falta de un lado. Conservar IDs sintéticos
   afectados e índices desde 1. No equiparar un cruce a una apertura.
4. Informar Python 1.32.0 contra Rust, si es posible 1.24.3 contra Rust
   y 1.32.0 contra 1.24.3. Sólo declarar paridad exacta cuando coincidan
   todos los bits. Una divergencia en cualquier alto o primer cruce veta
   equivalencia de umbral. Si sólo 1.24.3 iguala todos los bits de Rust
   y 1.32.0 reproduce QD2, cambiar la distribución de ORT basta para
   reproducir el resultado en este ensayo. Si queda cualquier diferencia
   con 1.24.3 hay un residuo sin explicar. Si falta el segundo motor, la
   causa queda abierta. Ninguna conclusión de autorización, exactitud de
   ASR, comportamiento en hogares ni despliegue se desprende del ensayo.
