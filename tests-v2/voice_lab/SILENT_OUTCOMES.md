# CP290 · Qué interpreta el lector con menos silencio de relleno

## Estudio posterior sobre el banco sintético

Diseño del 22 de diciembre de 2026 UTC, fijado durante las mediciones
de CP289 antes de examinar los resultados de las ventanas cortas.
Una disminución de coste no justifica cambiar la inferencia de voz.
Este estudio describe las consecuencias lingüísticas de CP289, sin
seleccionar una configuración por su rendimiento sobre estos ejemplos.

- Reconstruir la grilla de LP200 y los 22 PCM elegibles de RW286 a
  partir de las mismas entradas verificadas. Comprobar que las seis
  lecturas originales y las dieciocho cortas corresponden al banco,
  modelos, ejecutables y protocolo de adquisición. No volver a inferir.
- Comparar cada lectura de 3000 columnas con la de 500, 800 o 1500 del
  **mismo** recorte, modelo y sentido. Mantener separados VD54, BA1 y
  VD86, cada inicio de LP200 y cada posición original aunque repita
  muestras. No sumar los sentidos como observaciones independientes.
  Informar por inicio cuántos recortes se excluyeron por duración
  (fuera de 5120 a 64000 muestras) y mantenerlos fuera del contraste.
  Si no hay recortes en una celda, indicar la ausencia.
- Reusar el intérprete inerte verificado por LP200 y el contrato de
  observación de WT102. En cada panel de resultados, `current` es la
  ventana de 3000 columnas y `candidate` la abreviada. El inicio de
  LP200 que se mantuvo fijo se identifica en el nivel exterior.
  Registrar errores de palabra, denominadores, faltas del nombre,
  propuestas, controles y vetos con los contadores de LP200. Impedir
  que una caída del error total oculte una pérdida en un pedido.
- Rechazar una variante por empeorar en cualquier posición, perder un
  acierto o crear un riesgo según LP200. Informar por separado los
  vetos de coste, estabilidad y equivalencia de CP289. Ningún resultado
  de CP290 levanta un veto de CP289 ni valida ejecución de acciones,
  habitaciones, privacidad de un servicio en vivo o rendimiento real.
  Las matrices anteriores ya se usaron para diagnóstico. No constituyen
  validación independiente ni habilitan cambios en producción.
