# Nivel y graves en recortes sintéticos de voz

## Prerregistro del 15 de diciembre de 2026

**Estado propuesto, exclusivamente para laboratorio.** La hipótesis es que
elevar una señal débil o reducir graves puede recuperar palabras de Turbo.
También puede amplificar ruido y crear reconocimientos falsos. Se fijan dos
perfiles antes de implementarlos o medirlos. Se informarán ambos aunque
empeoren. Nada de este ensayo autoriza una acción ni un cambio de captura.

### Entradas y comparación

Reutilizar el contrato de [RATE_VIEWS.md](RATE_VIEWS.md) en el mismo orden,
sin selección por acierto, confianza o calidad acústica. Correr por separado
los recortes H90 de `tune`, `guard` y `holdout` y la grilla completa de
`ctc-controls` con su referencia `plain`. `tune` permite explorar causas.
Los otros bancos permiten comprobar si se repite el efecto, sin elegir
parámetros a partir de ellos. Excluir `blind`, audio real y bancos arbitrarios.

Verificar antes y al cerrar cada corrida el SHA-256 externo de `run.json`,
las fuentes, opciones, dependencias, pesos, manifiestos y evidencia según el
mismo contrato. Conservar la primera lectura neutral archivada con sus
tiempos, la huella de la fila original, la del PCM y el intervalo exacto de
muestras. En controles usar todo el WAV. No repetir la inferencia neutral.
Comparar siempre sobre las mismas entradas y con el mismo Turbo local FP16
en GPU 0, español, dos hilos, haz de cinco, temperatura cero, sin indicaciones,
vocabulario, contexto previo, VAD ni relleno añadido. Alternar el orden de
los dos perfiles entre entradas. Guardar solo evidencia sintética y métricas,
sin producir WAV, ejecutar detectores, contactar servicios ni simular actos.

### Receta determinista

Entrada PCM16 mono de 16 kHz en unidades enteras con signo. Una sola pasada
de filtrado en precisión binaria de 64 bits, una ganancia común por recorte
y una sola cuantización al final. Procesar **todos** los índices desde el
primero hasta el último, manteniendo N muestras y sus tiempos. Los valores
de los extremos también se transforman. No recortar silencios, adelantar,
estirar, rellenar, concatenar, compensar fase ni emitir cola de filtro.

* `peak` toma directamente `z[n] = x[n]`.
* `hp100` usa un pasaaltos causal de primer orden a 100 Hz por transformación
  bilineal. Con `k = tan(π·100/16000)`, `b = 1/(1+k)` y `a = (1-k)/(1+k)`,
  calcular `z[n] = b·(x[n]-x[n-1]) + a·z[n-1]`. Reiniciar `x[-1] = z[-1] = 0`
  por recorte. El transitorio de arranque y la fase forman parte de la prueba.
* Para ambos, `p = max(abs(z))` y `g = min(4, 24576/p)` si `p > 0`. Para
  silencio, `g = 1`. Redondear `g·z[n]` al entero más próximo, con empate
  al par. Verificar que no se supera el pico objetivo del 75 % de escala
  completa. Convertir a float32 dividiendo por 32768 para el worker. Ningún
  limitador, estimador de voz ni etiqueta interviene en la transformación.

### Métricas y criterios

1. Comparar cada perfil con la neutral y con el otro perfil por recorte.
   Registrar ganancias y pérdidas de `nexa` inicial exacto, coincidencia
   completa, falsos nombres, marcadores negativos y polaridad con las reglas
   léxicas del banco. Informar el voto dos de tres como diagnóstico, sin
   fusionar textos. Medir WER sobre referencias íntegras y contar cuántos
   casos mejoran, empeoran o empatan en errores de palabras.
2. Para H90 separar el primer recorte de cada pedido, las omisiones previas
   a ASR, los recortes adicionales, los que empiezan con habla cortada y los
   negativos con y sin nombre. Mantener WER condicional y con omisiones.
   Para controles separar nombres rivales, citas, negaciones, pausas, nombres
   cortados y contexto parcial o ausente. Excluir el texto incompleto de WER
   y de falsos nombres iniciales intactos.
3. Medir pico, RMS y muestras en los raíles PCM16 a la entrada y salida,
   ganancia aplicada, muestras, huellas, latencias p50/p95/p99 de filtro,
   decodificación, suma y coste adicional en serie, CPU, RSS y pico de GPU
   muestreado. El tiempo neutral proviene de otra corrida. Las diferencias
   de latencia entre corridas se interpretarán como estimaciones.
4. Fallar ante evidencia inválida, cambio de identidad o longitud, señal
   fuera de formato, recorte numérico, omisión, reordenamiento o duplicado
   de resultados. Comprobar silencio, extremos, impulsos, tonos, ruido y
   presión repetida sin estado compartido entre recortes.
5. Considerar favorable para seguir investigando un aumento de coincidencia
   completa sin pérdida neta de nombre ni aumento de WER en cada banco H90,
   sin falsos nombres iniciales nuevos en negativos intactos, pérdidas nuevas
   de todas las negaciones ni inversiones nuevas de polaridad. Examinar los
   cruces aunque el total sea igual. Un resultado favorable requiere todavía
   evidencia independiente en la casa. La frecuencia sintética de un error
   no estima su frecuencia en producción.
