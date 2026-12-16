# SV1 · Alternativas para la segunda lectura de H90

## Prerregistro del 16 de diciembre de 2026 UTC

**Estado propuesto.** La coincidencia de palabras iniciales no mide si el
cerebro puede completar una orden. Una segunda transcripción local de la
misma señal podría respaldar un apagado que ahora se pierde. También puede
volver aceptable una interpretación equivocada. Comprobar ambos efectos
sin tocar la vía en vivo. Este es un análisis exploratorio de bancos ya
vistos, incluidos los resultados de texto y latencia de SM1R y SI3. No hay
una reserva nueva. Ningún resultado concede permiso de uso doméstico.

### Entradas y única intervención

Reutilizar [el control de VP2](VERIFIER_PHASE.md) y [las lecturas de
SM1R](SHERPA_MATRIX.md) de los 449 recortes de H90, sin revisar de nuevo
ningún audio privado. La grilla comprende los 348, 576 y 280 originales
sintéticos de ajuste, controles y contraste. Solo se publicaron 112, 185 y
152. De estos, 68, 88 y 46, respectivamente, proceden de la detección
secundaria. En los demás la segunda lectura no se cambia.

- Referencia Parakeet con 320 ms de margen a cada extremo. Conservar el
  texto histórico únicamente si coincide con las dos ejecuciones selladas
  en VP2. Manifiesto de VP2 con SHA-256
  `17ae4ab870531f7e7b8d28144155d1fc221ee2b9cdd9f595fa58097566a1ee6d`.
- Sustituir la columna `shadow` en el evento y la decisión, solo para
  tipo 5, por el texto sin cambios del mismo intervalo de cada una de las
  ocho configuraciones de SM1R. Manifiesto de SM1R con SHA-256
  `536fb671f8f3c093cde1e9761286b95cdcd5f0cc73eabb5c08328070381a1368`.
  Son Moonshine, NeMo CTC español, NeMo transductor español, Canary,
  Omnilingual, Cohere Nano y Cohere de 14 idiomas en dos compilaciones.
  Las variantes de Cohere no son dos motores independientes. Canary
  conserva la salvedad de fin de secuencia y no califica para promoción.
  Comparar las cadenas completas medidas, incluido su preprocesamiento.
  El margen artificial de la referencia no se aplica a SM1R.
- No rellenar respuestas vacías, elegir por confianza ni omitir una
  discordancia. Fijar las lecturas de Turbo, el estado de fin, solapamiento,
  inicio, señal, detector, reloj y orden de los ejemplos. No sustituir la
  métrica de confianza de Turbo por la de un sistema distinto. Verificar
  la huella de cada señal y el vínculo con la entrada del reconocedor.
  Los tiempos observados de los candidatos van por separado. Se mantienen
  las duraciones originales en la simulación.

### Prueba

Usar el binario de prueba de Brain de esta revisión, `synthetic_voice_decisions`,
casa de prueba aislada por envío, cuatro turnos simultáneos, respuesta
conversacional simulada silenciada, forzada a prender y forzada a apagar.
Ejecutar todas las combinaciones. El laboratorio no tiene clientes reales
de dispositivos. Comprobar que el tipo 1 y los secundarios con el mismo
texto preservan su decisión y efectos, salvo huella global, tiempos de
ejecución y máximo de tareas simultáneas. Exigir que todos los pedidos de
lectura cuenten con evidencia. Validar cada recibo y reproducir el informe
desde los artefactos sin repetir la inferencia. Una entrega por señal como
máximo. La prueba no mide reentrega, repetición entre salas ni estabilidad
en vivo.

Por tratamiento, mostrar ganancias y pérdidas individuales respecto de
Parakeet, el total exacto de solicitudes y las confirmaciones de acción.
Separar apagados locales sin sala, luz explícita del escritorio y grupo.
Informar también consultas, aclaraciones, exposición de controles y errores
en la dirección o el destino, aunque el total no cambie. No mezclar
sugerencias ni contar una orden nueve veces para estimar su tasa de éxito.
En los 202 secundarios informar p50, p95 y p99 de reconocimiento, máximo,
lecturas de 1.800 ms o más, tiempo de CPU cuando exista y falta de texto.

No continuar hacia producción si se pierde un solo acierto, hay riesgos
observados o nuevos controles expuestos, si cualquier lectura excede o
iguala 1.800 ms o aparecen errores nativos o señales de terminación
anómala. En cada banco con pedidos debe ganarse al menos un apagado de luz
sin sala en cada perfil. La selección se vuelve a evaluar ante datos
independientes. El modelo activo y las reglas de autorización permanecen
intactos.
