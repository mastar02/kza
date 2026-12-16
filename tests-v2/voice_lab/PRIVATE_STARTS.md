# Resultado de una activación con nivel bajo

## PC2 · 16 de diciembre de 2026 UTC

Propuesto. Observación pasiva de SP1, sin veto en servicio. La prueba con
pulsos artificiales restituyó la captura original. Sobre las puntuaciones
sintéticas naturales no había cruces con esas condiciones. En cambio, el
registro de servicio en 2.5.32 mostró 135 de 148 disparos primarios a RMS
no mayor de 0,004 con cero cuadros marcados como voz en el prefijo.
No acredita los quince cuadros completos de SP1. Antes de intervenir,
medir con las mismas condiciones y con el desenlace que habría suprimido.

- Usar el permiso y la observación por posición de [PC1](PRIVATE_WAKE_COVERAGE.md).
  Mantener el precalentamiento, el historial sin cortes, los bloques de
  750 cuadros y el límite de seis horas. Sin audio adicional ni series,
  identificadores, texto, etiquetas por cuadro o estado persistente.
- Contar una apertura cuando efectivamente se inicia la captura primaria
  y se observaron al menos quince cuadros válidos consecutivos incluido
  el actual tras el calentamiento. Un cruce rechazado por otra condición
  no cuenta como apertura. El subconjunto de interés exige en **cada**
  cuadro VAD menor de 0,20, RMS normalizado como máximo 0,004 y ausencia
  de reproducción, captura, reserva, verificación provisional o seguimiento.
- Asignar como máximo un cierre por apertura. Separar sin habla, incompleto
  al límite y completo, antes de arbitraje y publicación. Impedir toda
  asociación a través de un corte, pausa, cambio de generación o período
  sin observación. El saldo incluye cierres aún pendientes y cierres que
  dejaron de ser observables. No imputarlos como ausencias de voz.
- El opt-in `pc2` debe conservar las diez cuentas de PC1 y añadir los ocho
  contadores agregados solo por el socket privado, con usuario y permiso
  vigentes. Con `pc1` el campo nuevo debe estar ausente. Los clientes sin
  opt-in y las proyecciones del panel no reciben ninguno.
- No habilitar SP1 como filtro si perdería una captura útil. Un final
  completo de nivel bajo merece investigación. Ningún desenlace acredita
  por sí solo que una persona llamara a Nexa. Medir la estabilidad de la
  captura y la conservación de PC1. Rechazar cualquier cambio de enrutado,
  consentimiento, permisos o adquisición de muestras producido por PC2.
