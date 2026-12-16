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

### Cómo leer los bordes de la medición

La revisión de los cortes se hizo antes de observar la instalación.
Para llevar la cuenta de grupos truncados hay tres campos adicionales.
El primero cuenta los que mostraron únicamente cruces de OWW, el segundo
los que mostraron únicamente P12 y el tercero los que mostraron ambos.
Un borde izquierdo con menos de doce cuadros quietos o una interrupción
antes de completar los doce finales excluye el grupo de los tres totales
completos. Si faltan los dos bordes se cuenta una vez. La parte ausente
queda desconocida. Los grupos abiertos al cerrar un bloque todavía no se
suman. El cierre podrá verse recién en el siguiente bloque completo.
La revocación, el nuevo período y la pérdida de la fuente descartan lo
pendiente junto con los totales de ese período.

La voz del usuario dentro de un primer pedido sí es medible. En el lazo
de captura, `speaking` indica reproducción activa o error al consultar la
salida. La coincidencia con la referencia o sus dos bloques residuales
también impide la medición. Se excluyen la ventana de continuación y sus
segmentos. Una respuesta de Nexa puede interrumpir la observación después
de un disparo. Por eso los grupos con bordes completos y los censurados se
informan por separado. La exposición y los cruces por trama se conservan
aun cuando sea imposible delimitar el grupo. Las exclusiones pueden estar
correlacionadas con la decisión primaria.

La ventana en memoria vence a las seis horas o antes si cambia la
generación, fuente física o concesión. Solo una renovación **continua**
puede conservar el acumulado. Un hueco de dos segundos exige una nueva
conexión aunque el PID del cerebro y su suscripción no hayan cambiado.
El reloj de la fuente nace con su registro. La renovación usa una
referencia débil independiente para la sonda y el GET. Ninguno de los dos
puede ocupar el lugar de un recorte rechazado ni bloquear la entrega.
La cabecera `x-nexa-probe-coverage: pc1` funciona únicamente en el socket
local con credenciales de par del mismo UID efectivo y con concesión viva.
Otros procesos de ese usuario de servicio comparten ese límite de acceso.

La carga requiere un recurso independiente `review-models/pc1.onnx` de
4.837 bytes con SHA-256
`9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184`.
Mantener solo `probe-12.onnx` no activa PC1. La ausencia del opt-in es
normal. Una instalación inválida detectada al inicio deja una advertencia
genérica sin rutas, salas ni datos. Una inferencia fallida retira esa
cabeza. Una vista vacía puede deberse a falta de concesión, cobertura
insuficiente, contención, incompatibilidad de geometría o fallo. Nunca se
interpreta como cero cruces.
