# Cobertura simultánea de los dos detectores en la escucha privada

## Protocolo PC1 · 16 de diciembre de 2026 UTC

Estado `proposed`. Base `73af5c4f56c6eea16dac5db52fd1d3505c279488`.
La [comparación de recortes](WAKE_SIGNAL.md) siempre reinicia en silencio
y empieza después de seleccionar un tramo. No puede medir qué pasa antes
de una activación perdida. La [prueba de historial compartido](SHARED_WAKE.md)
permite evaluar otra cabeza sin adelantar el reloj de captura. Se propone
contar los cruces de ambas sobre los mismos bloques de 80 ms. Ningún cruce
de la segunda cabeza puede activar una captura, completar un nombre,
extender un plazo, abrir una sesión ni intervenir en una orden.

### Alcance y vigencia

- Mantener la [decisión de privacidad](../../docs/runbooks/2026-12-13-confiabilidad-voz-y-casa.md#pedidos-y-conversaciones-con-voces-anónimas).
  Solo las salas registradas con suscripción de ambiente y concesión privada
  vigente del cerebro, posterior a la apertura efectiva de esa fuente y al
  inicio del consentimiento. Excluir reproducción, eco, tramas sin reloj,
  inválidas, discontinuas o con cambios de epoch. No ejecutar la segunda
  cabeza durante el calentamiento ni sin la autorización local comprobada.
- Usar en CPU el P12 ya empleado en la revisión privada, comprobado por
  tamaño y SHA-256 en memoria. La ausencia de pesos, un error de la sonda
  o una lectura no válida deben retirar únicamente el diagnóstico.
  No inicializarlo en las vistas retemporizadas. Ninguna copia adicional
  de muestras, vectores o hipótesis. No conservar una serie de máximos.
- Requerir 32 tramas consecutivas válidas **antes** de medir. Se usan
  480 muestras previas, ocho filas de mel por trama, un historial de 76
  filas y las últimas 16 representaciones para la cabeza más larga.
  La primera representación sin aportes anteriores se obtiene, a más
  tardar, en el bloque 11. Las 16 últimas están libres de esa historia
  desde el 26. Invalidar el diagnóstico ante geometría incompatible.
  Una pausa, cambio de ventana o reconexión retira los datos anteriores.
- Diagnóstico efímero en RAM. Solo totales para intervalos completos de
  750 cuadros comparados (60 s de señal elegible). Respuesta opcional
  explícita en el socket local de audio restringido a la cuenta de Nexa,
  con concesión vigente al leer. El GET ordinario, la proyección web, el
  historial y los registros no deben incluirlos. Sin nuevos usuarios,
  habilitaciones, rutas HTTP, identificadores, muestras ni marcas de
  tiempo. Descartar los totales al caducar el período de observación.

### Medidas, controles y límites

Contar cuadros con OWW ≥0,40, con P12 ≥0,90 y con ambos, en f32. Al
principio de un intervalo continuo, esperar doce cuadros sin cruce antes
de abrir un grupo. Cerrar después de doce cuadros consecutivos sin cruces.
Separar grupos de la primera cabeza, la segunda y ambas, aunque los picos
no caigan en el mismo cuadro. Un corte invalida un grupo pendiente. No
imputar un cero al período sin datos. Son coincidencias acústicas sobre
una exposición medida. No equivalen a intención, aceptación ni falsos
positivos o negativos reales. No comparar conteos con sesiones distintas
como si estuvieran emparejadas.

1. Antes de instalar, comprobar la lectura de la misma entrada por las
   dos cabezas, el costo del trabajo extra en CPU y la estabilidad exacta
   de la vía principal. Repetir la prueba sintética completa de historial
   compartido en Linux. En 348 WAV congelados, exigir igualdad bit a bit
   de la vía original y coincidencia de cruces con el clasificador de
   12 pasos independiente. Presupuesto p99 de la cabeza extra menor de
   1 ms por cuadro en la prueba de una sala. Sin GPU ni red.
2. Probar imposibilidad de actuar o modificar el flujo, arranque y
   retiro, cambio de consentimiento, vencimiento, fuente, pérdida, reloj,
   reproducción y saturación de contadores. Un fallo de observación jamás
   modifica los umbrales ni cancela la vía principal. Verificar que una
   consulta corriente y las proyecciones quedan libres del dato.
3. Si supera estos controles y la revisión cruzada, observar la instalación
   sin provocar acciones ni pedir nuevas frases. Medir exposición, cruces,
   estabilidad de cuatro salas, CPU, memoria, reinicios y cobertura. Revertir
   ante alteraciones de privacidad, errores de captura o regresión.
   No ascender P12 al camino de acciones por estos resultados.
