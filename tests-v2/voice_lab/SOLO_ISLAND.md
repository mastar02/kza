# SI1 · Segmentación previa al nombre en pedidos individuales

## Protocolo propuesto el 16 de diciembre de 2026

Se compara la misma frase antes de la selección acústica de nombre y
después del detector habitual. El propósito es separar el recorte de la
lectura al investigar palabras perdidas, sobre todo en el apagado local.
La hipótesis es que buscar «Nexa» en fragmentos de voz que se delimitan
sin atender al detector podría recuperar inicios y evitar pérdidas de
verbos. Una mejora a costa de más exposiciones o de más recortes
ambiguos es una objeción, aunque el WER baje.

### Condiciones fijas

- Reutilizar solo las señales sintéticas ya abiertas de ajuste, guardia
  y primera reserva. Comparar identificadores idénticos con las primeras
  lecturas de la ruta habitual y de H90 de [LL1](LIGHT_LOSSES.md).
  La primera reserva ya sirvió para medir otros algoritmos. No abrir
  nuevos bancos ni el bloque ciego. No leer datos domésticos.
- El método `speech` es la regla causal de [islas](SPEECH_ISLANDS.md)
  aplicada a la señal individual desde cero. Se corta sin etiquetas,
  reloj futuro ni posiciones de la referencia. No rellenar el final.
  `named` reutiliza las mismas lecturas del subconjunto con evidencia
  acústica inicial en la ventana fijada allí. Procesar toda isla,
  incluso si apareció otra antes. No escoger la que mejor coincida.
- Reconocer con el adaptador habitual, Faster Whisper Turbo FP16 en
  GPU 0, español, haz de cinco, dos hilos, sin favorecer palabras,
  sin VAD del decodificador ni márgenes adicionales. Una sola lectura
  de cada recorte. Controlar revisión, archivos, cinco versiones de
  dependencias, huella de pesos y huella del audio float32 convertido
  independientemente desde el WAV S16. Conservar las coordenadas y
  tiempos. Hacer una segunda pasada de verificación sin inferencia.
- Comparar en cada banco el primer recorte cronológico de cada método
  y contar controles alcanzados por cualquier corte, incluidos los
  posteriores. Registrar exposición de fragmentos, inicios al borde,
  riesgo de duplicación, tiempo de la señal hasta el cierre y costo de
  procesar todas las islas. Conservar las pérdidas del detector y no
  imputar latencias de activación ausentes a los métodos nativos.
  Incluir episodios sin ninguna lectura.
- Dar prioridad a nombre inicial literal y dirección correcta sin
  negación en apagados locales. Para progresar hacia una evaluación más
  cercana a producción tendría que mejorar ese indicador en ajuste y
  en primera reserva, sin perder aciertos previos, añadir controles
  expuestos, borrar negaciones ni introducir dobles contactos. Informar
  también regresiones por hogar simulado, voz y grupo cuando estén
  disponibles. Los perfiles y las voces repetidas están correlacionados.

La salida de esta medición describe reconocimiento. No acredita permisos,
intención final, sala, confirmación de la casa ni ausencia de accidentes.
Los campos de referencia permanecen fuera de la segmentación e inferencia.
Ni una lectura ambiental ni una votación entre modelos autorizan el
control de dispositivos. Este ensayo no modifica lo que se captura en
vivo y no se conecta a servicios de Nexa o Home Assistant.
