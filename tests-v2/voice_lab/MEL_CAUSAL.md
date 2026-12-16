# LM1 · Detección causal del nombre desde PCM

## Prerregistro

Hipótesis para el laboratorio de KZA, fijada sobre `4c3b2317`. Una entrada
de energía logarítmica por banda puede conservar diferencias breves entre
«Nexa» y sus competidores. Mantener la receta de aprendizaje de
[WAKE_NONLINEAR](WAKE_NONLINEAR.md) permite cambiar la representación del
sonido con un costo acotado. Comparar el detector completo con P12 no aísla
el efecto de la representación porque también cambian los pesos aprendidos.
Ningún cruce autoriza una acción ni habilita un cambio de servicio.

### Señal y reloj

1. Aceptar PCM mono de 16 kHz, muestras S16 divididas exactamente por 32768
   en un vector contiguo float32. Procesar cuadros sucesivos de 1280 muestras
   (80 ms). Rechazar vacíos, fragmentos, canales extra, conversiones implícitas,
   saturación fuera del intervalo S16 y valores no finitos. El lector verifica
   frecuencia y formato del contenedor. Reiniciar todo el estado al cambiar de
   señal o perder continuidad. No hay VAD, recorte de inicio ni relleno futuro.
2. Producir ocho espectros por cuadro. Cada ventana contiene las últimas 400
   muestras disponibles al cerrar un salto de 160. Inicializar con 240 ceros a
   la izquierda. Restar la media local, aplicar Hann periódica, FFT real de 512
   puntos y dividir el módulo al cuadrado por la energía de la ventana Hann.
   El relleno de la FFT no desplaza el instante de decisión.
3. Usar 24 bandas triangulares. Sus 26 bordes están equiespaciados entre
   80 y 7600 Hz en la escala `2595 log10(1 + Hz/700)`. Interpolar los
   triángulos en Hz sobre los centros de los bins y normalizar cada suma de
   pesos a uno. Con energía E por banda, piso F = 10⁻⁷ y media previa M
   inicialmente cero, calcular `log1p(E / (F × (1 + M/F)^0.8))`. Después
   actualizar `M ← ρ M + (1−ρ) E`, con `ρ = exp(−0.01/0.6)`. La memoria de
   nivel es independiente por banda y nunca usa el resto del archivo.
4. Promediar pares consecutivos de vectores de 10 ms. Concatenar las cuatro
   medias de 24 bandas en orden temporal y convertir a float32. Toda la
   aritmética anterior y la de la red es float64. Esta entrada de 96 valores
   sustituye completamente los modelos de espectro y embeddings de OWW.
5. Puntuar al cierre de cada cuadro a partir del duodécimo. La red recibe
   sólo las 12 últimas proyecciones de 24 unidades. Se puede conservar la
   proyección ya calculada de cada cuadro. Emitir cero durante los 11 cuadros
   iniciales y si cada uno de los 12 cuadros es constante en todas sus
   muestras. Este veto de silencio digital no presupone que recibir audio
   variable demuestre el buen estado del micrófono. Acotar la memoria del
   flujo independientemente de su duración.

### Aprendizaje y decisión

- Usar `wake_contrast_fit.training_set` con las seis huellas de pesos y
  configuraciones de las tres voces Piper de `tune`. Conservar textos,
  perfiles, parejas, ritmos, semillas y posiciones. Son 172 textos por tres
  perfiles por tres voces, 1548 señales de 76 cuadros. Generar los ejemplos
  en memoria y reiniciar el extractor para cada uno. No incorporar grabaciones,
  WAV de evaluación, lecturas P12 ni datos de las reservas al entrenamiento.
- Reutilizar sin ajustes `wake_nonlinear_fit.calibrate`. Reiniciar desde cero
  cada entrenamiento con PCG64 y semilla 20261216. En cada pliegue excluir una
  voz completa antes de normalizar, aprender o puntuar sus 516 señales. Los
  96 centros y escalas se calculan sobre las otras 1032 señales. Aplicar el
  piso de escala 10⁻⁶ y limitar a [−6, 6]. Proyectar con tanh de 96 a 24,
  concatenar 12 proyecciones, aplicar tanh de 288 a 16 y una salida afín.
  Conservar la pérdida por secuencia y par, soportes temporales sólo para
  entrenamiento, regularización, lotes y las 32 épocas Adam de la receta
  anterior. No explorar hiperparámetros ni semillas.
- Calibrar únicamente con los máximos de las voces excluidas, según
  `wake_contrast_v2.cutoff`. Con costo negativo doble, tomar el mayor valor
  entre cero, la mediana de las tres raíces y el segundo máximo ambiental de
  cada voz más 0,002. Después de congelar ese corte, reentrenar una sola vez
  con las tres voces. Sumar `ln(9) − corte` al último sesgo. Aplicar sigmoide,
  convertir el puntaje a float32 y comparar con 0,90 también en float32.
  No reestimar el corte en la red final ni al ver resultados.
- Sellar las fuentes, dependencias, insumos, PCM, vectores, pliegues, picos y
  pesos. El modelo binario contiene sólo metadatos fijos y arreglos float64
  little-endian, sin objetos Python serializados. Comprobar la recarga por
  SHA-256 y comparar con la red de entrenamiento las 100620 ventanas completas.
  Exigir error absoluto máximo de 10⁻⁶ y cero diferencias de cruce. Rechazar
  fallos de integridad, de causalidad o de igualdad entre flujo y lote.

### Contraste externo y límites

El lanzador sella el entrenamiento antes de cargar el banco de ajuste de
evaluación. Reproducir exactamente las mismas ondas y límites de análisis
que P12. Puntuar con ambas rutas causales, desde estado limpio, registrando
por ID el primer cruce, máximo y posición. Separar pedidos, menciones con
nombre y controles sin invocación. Medir anticipaciones, ganancias, pérdidas,
tiempo de cómputo y consumo sin contar la síntesis como inferencia.

Aplicar los bloqueos de `wake_contrast.blockers` en ajuste, incluido el piso
de 98/102 pedidos. Además, por ID, bloquear cualquier cruce nuevo sin
invocación, cualquier pérdida de pedido y cualquier anticipación nueva. Una
mejora de sensibilidad exige al menos un pedido adicional no anticipado.
Conservar como diagnóstico una corrida bloqueada. No abrir las reservas en
este ensayo ni cambiar la receta después de evaluar. Las voces de ajuste
participan en el entrenamiento con otros textos. Sus tasas sintéticas no
predicen falsos positivos por hora ni desempeño en las salas de la casa.
