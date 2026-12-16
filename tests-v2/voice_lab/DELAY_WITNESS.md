# Atribución de sala con la fuente retrasada

## Protocolo previo, 16 de diciembre de 2026 UTC

**Estado** `proposed`. El estudio de [retardos](ARRAY_DELAY.md) se está
ejecutando en `81a73dedfe3017fbcf4d159dbd72b6a6f6b4aa43`. La prueba
anterior de [persistencia](ARRAY_VALIDATION.md) no superó el criterio
global de validación con superposición. La primaria no tenía aciertos
claros iniciales en esa condición. Este contraste adicional conserva el
umbral y la regla. No sustituye esa prueba ni habilita promoción.

- Congelar las mismas 6960 filas sintéticas del estudio de retardos por
  brazo. Repetir solo la pasada conjunta, activando el observador nativo
  de niveles `sustained-v1` y su serie `strength-v1`. Conservar los cuatro
  roles, ambos órdenes y los escenarios de control. Verificar antes y
  después las referencias y las huellas de la captura. Exclusivamente CPU.
- Exigir el informe original por huella externa. Comparar las trazas
  ONNX y cada fila pareada sin las mediciones agregadas. Cualquier cambio
  en la publicación, orden, contadores o señal invalida la comparación.
  Analizar también los controles y las filas sin publicación.
- Evaluar el veto de persistencia de `array_persistence_score.assess` sobre
  el intervalo realmente conservado, sin acceder al futuro. Una sala
  ausente o inutilizable impide certificar el origen. Solo se admite
  cambiar una elección clara a dudosa. No se altera la habitación,
  la grabación ni los permisos.
- Separar los dos escenarios de fuente (`clear`, `gain`), la diferencia
  temporal con el primer rival, la sincronía total y los controles.
  Informar antes y después el número de aciertos y errores claros,
  vetos, empates, ausencias, duplicados y diferencias entre las dos
  entregas de señales idénticas. No contar las rotaciones como nuevas
  voces. Declarar la fracción conservada nula si no había aciertos.
- Considerar refutada la estabilidad si algún grupo de origen por
  escenario y diferencia conserva menos del 98 % de sus aciertos
  claros iniciales o si queda una elección clara errónea. Los grupos
  sin denominador siguen sin demostrar estabilidad. Exigir cero
  elecciones claras en controles, cero publicaciones múltiples y cero
  diferencias de desenlace al invertir el orden. No ajustar a estos datos.

Es una medición de sensibilidad de un simulador de captura con tiempos
discretos. No evalúa la sincronía física entre dispositivos, no reproduce
ASR y no envía órdenes.
