# Ensayo preregistrado de contraste acústico para Nexa

**Estado experimental.** Hipótesis fijada antes de generar voces o medir la
candidata. Una cabeza de 12 pasos entrenada con pares fonéticamente cercanos
puede reducir las activaciones espurias de P12 sin sacrificar detección.
El ensayo solo usa síntesis y evalúa una señal acústica. Ningún resultado
concede permiso doméstico ni cambia el detector instalado.

## Protocolo fijado

1. Usar exclusivamente las tres voces Piper de ajuste con pesos y
   configuraciones verificados. Generar textos de entrenamiento propios con
   nombres rivales aislados, pares que comparten la misma continuación y
   frases ambientales. Cambiar puntuación, ritmo, distancia, ruido y ecos.
   Incluir menciones de Nexa precedidas de otras palabras. Un inicio con
   Nexa sigue contando como nombre incluso si aparece una negación después.
2. Extraer las representaciones OWW por bloques causales de 80 ms. Reiniciar
   solapamiento e historial en cada síntesis. El único contrato de la cabeza
   será una ventana de 12 × 96 y un puntaje escalar. Conservar P12 intacto
   para la comparación, sin usar sus puntajes ni pesos para entrenar.
3. Ajustar por separado tres modelos, cada uno con dos hablantes. Excluir
   al tercero de todo el ajuste del pliegue, incluida la normalización y la
   búsqueda de ejemplos difíciles. Usar dos regresiones logísticas por
   modelo, una inicial y otra centrada en el pico de cada positivo con mayor
   peso en los picos negativos. Promediar sus logits. Solo se usarán tiempos
   de síntesis para localizar los ejemplos de entrenamiento.
4. Elegir un único corte en los picos positivos de los hablantes excluidos.
   Tomar el mayor corte compatible con al menos 97 % en conjunto y 94 % por
   hablante. Son metas de calibración. Registrar además los cruces de los
   controles excluidos. Ajustar con los tres hablantes y trasladar el corte
   al intercepto para usar siempre 0,90. Congelar el ONNX y la huella del
   informe antes de abrir cualquier banco de evaluación.
5. Comparar la cabeza congelada y P12 a 0,90 sobre cada WAV completo. Ambas
   reciben las mismas ventanas causales. Medir primer cruce, posición y valor
   del máximo, solicitudes acertadas, menciones dirigidas sin orden, cruces
   sin nombre inicial y cambios pareados. Los límites anotados sirven para
   medir retraso y anticipaciones, nunca para escoger la ventana del detector.
6. Bloquear si en ajuste hay menos de 98 aciertos de 102, si baja el total
   de solicitudes detectadas respecto de P12 o si aumentan cruces sin nombre
   inicial o antes del comienzo de una solicitud. Examinar las reservas
   únicamente tras pasar ajuste con el mismo modelo congelado. Exigir en
   `guard` menos activaciones sin nombre que P12 y menos de 15 sobre 288.
   En `holdout` exigir al menos los aciertos de P12 sin aumentar cruces sin
   nombre ni anticipaciones. Rechazar cualquier intento de cambiar la cabeza
   o el umbral entre etapas. La segunda reserva permanece cerrada.

Las voces de ajuste también aparecen en entrenamiento. Los pliegues sirven
para calibrar el modelo y comparten textos entre sí. Las reservas miden la
transferencia a otros hablantes. Los conteos de los ensayos previos de P12
son antecedentes públicos del laboratorio. Una comparación favorable exigiría
todavía evaluar las consecuencias sobre captura, transcripción y acciones
simuladas con los mismos parámetros. No hay promoción automática.
